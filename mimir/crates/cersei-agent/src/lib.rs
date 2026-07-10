//! cersei-agent: The high-level Agent API with builder pattern, agentic loop,
//! realtime event streaming, and broadcast channels.

mod builder;

pub mod compact;
pub mod context_analyzer;
pub mod contract;
mod conversation;
mod cost;
pub mod effort;
pub mod events;
mod images;
mod output;
mod plan_guidance;
pub mod plan_worker;
mod run_input;
mod runner;
pub mod session_memory;
mod turn_limit;
pub mod turn_mode;

// Re-export runner utilities
pub use cersei_types::{
    AcceptedPlanContext, PlanArtifactRef, PromptCommandSubagentCompletion, PromptIntent,
    SubagentRunStatus, TaskIntent,
};
pub use effort::EffortLevel;
pub use output::{AgentOutput, ToolCallRecord};
pub use run_input::{
    LineRange, ParseLineRangeError, RunImage, RunInput, RunReference, RunReferenceKind, RunSkill,
    RunSubagentMention,
};
#[doc(inline)]
pub use turn_limit::TurnLimit;

use cersei_hooks::Hook;
use cersei_memory::{
    MimirMemory, SessionAppendItem, SessionAppendOutcome, SessionAppendParent, SessionLeafTarget,
    SessionPlanLifecycle, SessionPromptCommand, SessionStore,
};
use cersei_provider::Provider;
use cersei_tools::Tool;
use cersei_tools::permissions::PermissionPolicy;
use cersei_tools::status_update::StatusItem;
use cersei_types::{CerseiError, Message, ModeSelection, Usage};
use std::collections::HashMap;

use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::{broadcast, mpsc};
use tokio_util::sync::CancellationToken;

// Re-exports
pub use builder::AgentBuilder;
pub use cersei_types::{
    ContextCompactionReason, ContextCompactionStatus, ContextCompactionStrategy,
    ContextTokenBreakdown, SessionMode,
};
pub use conversation::persisted_usage_from_messages;
pub use events::{
    AgentStream, ContextCompactionOutcome, ContextCompactionStart, ContextEvent, LifecycleEvent,
    PlanEvent, RunEvent, SessionEvent, StreamEvent, ToolEvent, TreeEvent, TreeNavigationOutcome,
    TurnEvent, UsageEvent, WarningState,
};

pub type SessionEventHandler = Box<dyn Fn(&SessionEvent) + Send + Sync>;
pub type SessionEventFilter = Box<dyn Fn(&SessionEvent) -> bool + Send + Sync>;

/// Tree navigation request for a session transcript.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeNavigationRequest {
    pub selected_entry_id: String,
    pub from: Option<SessionLeafTarget>,
    pub summary: TreeSummaryMode,
}

/// How tree navigation should handle the branch being left.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TreeSummaryMode {
    None,
    Summarize { custom_instructions: Option<String> },
}

// ─── Agent ───────────────────────────────────────────────────────────────────

pub struct Agent {
    provider: Box<dyn Provider>,
    router: Option<turn_mode::router::ModeRouter>,
    tools: Vec<Box<dyn Tool>>,
    model: ModelSettings,
    prompts: PromptSettings,
    runtime: RuntimeSettings,
    integrations: AgentIntegrations,
    conversation: ConversationState,
}

impl Drop for Agent {
    fn drop(&mut self) {
        if let Some(session_id) = self.conversation.session_id.as_deref() {
            self.runtime
                .tool_runtime
                .clear_session_shell_state(session_id);

            self.runtime
                .tool_runtime
                .clear_session_runtime_observations(session_id);
        }
    }
}

struct ModelSettings {
    model: Option<String>,
    turn_limit: Option<TurnLimit>,
    max_tokens: u32,
    temperature: Option<f32>,
    thinking_budget: Option<u32>,
    reasoning_effort: Option<cersei_provider::registry::ReasoningEffort>,
    openai: cersei_provider::OpenAiProviderOptions,
}

#[derive(Default)]
struct PromptSettings {
    system_prompt: Option<String>,
    role_prompt: Option<String>,
}

struct RuntimeSettings {
    working_dir: PathBuf,
    tool_output_artifact_dir: Option<PathBuf>,
    permission_policy: Arc<dyn PermissionPolicy>,
    permission_scope_id: String,
    tool_runtime: cersei_tools::ToolRuntimeState,
    image_cache:
        parking_lot::Mutex<HashMap<crate::images::ImageCacheKey, crate::images::PreparedImage>>,
    auto_compact: bool,
    auto_compact_threshold: f64,
    cancel_token: tokio_util::sync::CancellationToken,
    active_run_cancel: Arc<parking_lot::Mutex<Option<tokio_util::sync::CancellationToken>>>,
    mode_selection: parking_lot::Mutex<Option<ModeSelection>>,
    build_brainstorm_enabled: bool,
    available_skills: Vec<contract::SkillSummary>,
    project_trusted: bool,

    cache_environment: Vec<(String, String)>,
}

struct AgentIntegrations {
    memory: Option<Arc<dyn SessionStore>>,

    mimir_memory: Option<MimirMemory>,
    hooks: Vec<Arc<dyn Hook>>,
    mcp_manager: Option<Arc<cersei_mcp::McpManager>>,
    event_handler: Option<SessionEventHandler>,
    broadcast_tx: Option<broadcast::Sender<SessionEvent>>,
    event_filter: Option<SessionEventFilter>,
}

struct ConversationState {
    session_id: Option<String>,
    messages: Arc<parking_lot::Mutex<Vec<Message>>>,
    cumulative_usage: Arc<parking_lot::Mutex<Usage>>,
}

impl Agent {
    fn first_appended_entry_id(outcome: SessionAppendOutcome) -> cersei_types::Result<String> {
        outcome
            .entry_ids
            .into_iter()
            .next()
            .ok_or_else(|| CerseiError::Config("Session append did not write an entry".to_string()))
    }

    #[must_use]
    pub fn builder() -> AgentBuilder {
        AgentBuilder::default()
    }

    fn session_id(&self) -> &str {
        self.conversation
            .session_id
            .as_deref()
            .expect("agent session id is assigned during build")
    }

    /// Return the current session access mode.
    #[must_use]
    pub fn mode(&self) -> SessionMode {
        if self.runtime.tool_runtime.is_plan_mode(self.session_id()) {
            SessionMode::Plan
        } else {
            SessionMode::Build
        }
    }

    /// Set the current session access mode.
    pub fn set_mode(&self, mode: SessionMode) {
        self.runtime
            .tool_runtime
            .set_plan_mode(self.session_id(), matches!(mode, SessionMode::Plan));
    }

    fn mode_selection(&self) -> Option<ModeSelection> {
        self.runtime.mode_selection.lock().clone()
    }

    fn remember_mode_selection(&self, selection: ModeSelection) {
        *self.runtime.mode_selection.lock() = Some(selection);
    }

    fn clear_mode_selection(&self) {
        *self.runtime.mode_selection.lock() = None;
    }

    fn build_brainstorm_enabled(&self) -> bool {
        self.runtime.build_brainstorm_enabled
    }

    /// Return the current `update_status` snapshot for this session.
    #[must_use]
    pub fn status_items(&self) -> Vec<StatusItem> {
        self.runtime
            .tool_runtime
            .get_status_update(self.session_id())
            .map(|snapshot| snapshot.items)
            .unwrap_or_default()
    }

    /// Record the saved plan artifact currently owned by this session.
    pub fn set_plan_file_artifact(&self, artifact: cersei_tools::PlanFileArtifact) {
        self.runtime
            .tool_runtime
            .set_plan_file(self.session_id(), artifact);
    }

    /// Return the saved plan artifact currently owned by this session.
    #[must_use]
    pub fn plan_file_artifact(&self) -> Option<cersei_tools::PlanFileArtifact> {
        self.runtime.tool_runtime.plan_file(self.session_id())
    }

    /// Clear the saved plan artifact currently owned by this session.
    pub fn clear_plan_file_artifact(&self) {
        self.runtime.tool_runtime.clear_plan_file(self.session_id());
    }

    /// Restore `update_status` state from persisted session messages.
    pub fn restore_status_state(&self, messages: &[Message]) {
        if let Some(snapshot) = cersei_tools::status_update::latest_status_from_messages(messages) {
            self.runtime
                .tool_runtime
                .set_status_update(self.session_id(), snapshot);
        } else {
            self.runtime
                .tool_runtime
                .clear_status_update(self.session_id());
        }
    }

    /// Answer the pending `ask_user` request for this session.
    ///
    /// Returns `false` when no user question is currently pending.
    pub fn answer_user_question(&self, response: impl Into<String>) -> bool {
        self.runtime
            .tool_runtime
            .answer_ask_user(self.session_id(), response)
    }

    /// Toggle plan mode for this agent session.
    #[must_use]
    pub fn toggle_plan_mode(&self) -> SessionMode {
        let mode = match self.mode() {
            SessionMode::Build => SessionMode::Plan,
            SessionMode::Plan => SessionMode::Build,
        };
        self.set_mode(mode);
        mode
    }

    /// Run a prompt through the agentic loop.
    ///
    /// # Errors
    ///
    /// Returns an error when provider completion, tool execution, memory, MCP,
    /// or hook processing fails.
    pub async fn run(&self, input: RunInput) -> cersei_types::Result<AgentOutput> {
        runner::run_agent(self, input).await
    }

    /// Run with streaming — returns a stream of `SessionEvent`s.
    /// Takes `Arc<Self>` so the agent can safely outlive the caller in the spawned task.
    #[must_use]
    pub fn run_stream(self: &Arc<Self>, input: RunInput) -> AgentStream {
        let (event_tx, event_rx) = mpsc::channel(512);
        let (control_tx, control_rx) = mpsc::channel(64);
        let (steering_tx, steering_rx) = mpsc::unbounded_channel();
        let graceful_cancel = CancellationToken::new();

        let agent = Arc::clone(self);
        let runner_cancel = graceful_cancel.clone();

        tokio::spawn(async move {
            let result = runner::run_agent_streaming(
                &agent,
                input,
                event_tx.clone(),
                control_rx,
                steering_rx,
                runner_cancel,
            )
            .await;
            let event = match result {
                Ok(output) => SessionEvent::Run(events::RunEvent::Complete(Box::new(output))),
                Err(e) => SessionEvent::Run(events::RunEvent::Error(e.to_string())),
            };
            let _ = event_tx.send(event).await;
        });

        AgentStream::new(event_rx, control_tx, Some(steering_tx), graceful_cancel)
    }

    /// Compact the current context without starting a model turn.
    #[must_use]
    pub fn compact_stream(self: &Arc<Self>) -> AgentStream {
        self.compact_stream_with_instructions(None)
    }

    /// Compact the current context with request-local summary instructions.
    #[must_use]
    pub fn compact_stream_with_instructions(
        self: &Arc<Self>,
        custom_instructions: Option<String>,
    ) -> AgentStream {
        let (event_tx, event_rx) = mpsc::channel(512);
        let (control_tx, control_rx) = mpsc::channel(64);
        let graceful_cancel = CancellationToken::new();

        let agent = Arc::clone(self);
        let runner_cancel = graceful_cancel.clone();

        tokio::spawn(async move {
            let result = runner::compact_context_streaming(
                &agent,
                event_tx.clone(),
                control_rx,
                runner_cancel,
                custom_instructions,
            )
            .await;
            let event = match result {
                Ok(output) => SessionEvent::Run(events::RunEvent::Complete(Box::new(output))),
                Err(e) => SessionEvent::Run(events::RunEvent::Error(e.to_string())),
            };
            let _ = event_tx.send(event).await;
        });

        AgentStream::new(event_rx, control_tx, None, graceful_cancel)
    }

    /// Navigate the active session tree.
    #[must_use]
    pub fn navigate_tree_stream(self: &Arc<Self>, request: TreeNavigationRequest) -> AgentStream {
        let (event_tx, event_rx) = mpsc::channel(512);
        let (control_tx, control_rx) = mpsc::channel(64);
        let graceful_cancel = CancellationToken::new();

        let agent = Arc::clone(self);
        let runner_cancel = graceful_cancel.clone();

        tokio::spawn(async move {
            let result = runner::navigate_tree_streaming(
                &agent,
                event_tx.clone(),
                control_rx,
                runner_cancel,
                request,
            )
            .await;
            let event = match result {
                Ok(outcome) => SessionEvent::Tree(events::TreeEvent::NavigationFinished(outcome)),
                Err(e) => SessionEvent::Tree(events::TreeEvent::NavigationFinished(
                    events::TreeNavigationOutcome::Failed(e.to_string()),
                )),
            };
            let _ = event_tx.send(event).await;
        });

        AgentStream::new(event_rx, control_tx, None, graceful_cancel)
    }

    /// Access the conversation history.
    #[must_use]
    pub fn messages(&self) -> Vec<Message> {
        self.conversation.messages.lock().clone()
    }

    /// Replace conversation history from a persisted session projection.
    pub fn restore_session_messages(&self, messages: &[Message]) {
        *self.conversation.messages.lock() = messages.to_vec();
        *self.conversation.cumulative_usage.lock() =
            conversation::persisted_usage_from_messages(messages);
        self.restore_status_state(messages);
    }

    /// Return the current persisted session tree target.
    ///
    /// # Errors
    ///
    /// Returns an error when this agent was built without ordered session memory.
    pub async fn active_session_leaf_target(&self) -> cersei_types::Result<SessionLeafTarget> {
        let (Some(memory), Some(session_id)) =
            (&self.integrations.memory, &self.conversation.session_id)
        else {
            return Err(CerseiError::Config(
                "Active session leaf requires ordered session memory".to_string(),
            ));
        };
        memory.active_leaf_target(session_id).await
    }

    /// Append a prompt command lifecycle entry to the current session.
    ///
    /// # Errors
    ///
    /// Returns an error when this agent has no ordered session memory or
    /// persistence fails.
    pub async fn append_prompt_command(
        &self,
        command: SessionPromptCommand,
    ) -> cersei_types::Result<String> {
        let (Some(memory), Some(session_id)) =
            (&self.integrations.memory, &self.conversation.session_id)
        else {
            return Err(CerseiError::Config(
                "Prompt lifecycle requires ordered session memory".to_string(),
            ));
        };
        Self::first_appended_entry_id(
            memory
                .append_entries(
                    session_id,
                    SessionAppendParent::Active,
                    &[SessionAppendItem::PromptCommand(command)],
                )
                .await
                .map_err(CerseiError::from)?,
        )
    }

    /// Append a plan lifecycle entry to the current session.
    ///
    /// # Errors
    ///
    /// Returns an error when this agent has no ordered session memory or
    /// persistence fails.
    pub async fn append_plan_lifecycle(
        &self,
        lifecycle: SessionPlanLifecycle,
    ) -> cersei_types::Result<String> {
        let (Some(memory), Some(session_id)) =
            (&self.integrations.memory, &self.conversation.session_id)
        else {
            return Err(CerseiError::Config(
                "Plan lifecycle requires ordered session memory".to_string(),
            ));
        };
        Self::first_appended_entry_id(
            memory
                .append_entries(
                    session_id,
                    SessionAppendParent::Active,
                    &[SessionAppendItem::PlanLifecycle(lifecycle)],
                )
                .await
                .map_err(CerseiError::from)?,
        )
    }

    /// Append a caller-supplied message to the active conversation.
    ///
    /// # Errors
    ///
    /// Returns an error when the agent is running or persistence fails.
    pub async fn append_message(&self, message: Message) -> cersei_types::Result<()> {
        if self.runtime.active_run_cancel.lock().is_some() {
            return Err(CerseiError::AlreadyRunning);
        }

        let should_load_history = self.conversation.messages.lock().is_empty();
        if should_load_history
            && let (Some(memory), Some(session_id)) =
                (&self.integrations.memory, &self.conversation.session_id)
        {
            let history = memory.load(session_id).await?;
            if !history.is_empty() {
                self.restore_status_state(&history);
                *self.conversation.cumulative_usage.lock() =
                    conversation::persisted_usage_from_messages(&history);
                self.conversation.messages.lock().extend(history);
            }
        }

        if let (Some(memory), Some(session_id)) =
            (&self.integrations.memory, &self.conversation.session_id)
        {
            let append_result = memory
                .append_entries(
                    session_id,
                    SessionAppendParent::Active,
                    &[SessionAppendItem::Message(message.clone())],
                )
                .await;
            match append_result {
                Ok(_) => {
                    self.conversation.messages.lock().push(message);
                }
                Err(error) => {
                    if error.appended_entries > 0 {
                        self.conversation.messages.lock().push(message);
                    }
                    return Err(cersei_types::CerseiError::from(error));
                }
            }
        } else {
            self.conversation.messages.lock().push(message);
        }

        Ok(())
    }

    /// Execute one tool as an explicit user action.
    ///
    /// # Errors
    ///
    /// Returns an error when another agent run is active.
    pub async fn execute_tool_once(
        &self,
        tool_name: impl Into<String>,
        input: serde_json::Value,
    ) -> cersei_types::Result<ToolCallRecord> {
        if self.runtime.active_run_cancel.lock().is_some() {
            return Err(CerseiError::AlreadyRunning);
        }

        runner::execute_tool_once(self, tool_name.into(), input).await
    }

    /// Get cumulative usage/cost.
    #[must_use]
    pub fn usage(&self) -> Usage {
        self.conversation.cumulative_usage.lock().clone()
    }

    /// Cancel a running agent.
    pub fn cancel(&self) {
        if let Some(token) = self.runtime.active_run_cancel.lock().as_ref() {
            token.cancel();
        }
    }

    /// Get the configured tool-output artifact directory.
    #[must_use]
    pub fn tool_output_artifact_dir(&self) -> Option<&std::path::Path> {
        self.runtime.tool_output_artifact_dir.as_deref()
    }

    /// Subscribe to the broadcast channel (requires `enable_broadcast` on builder).
    #[must_use]
    pub fn subscribe(&self) -> Option<broadcast::Receiver<SessionEvent>> {
        self.integrations
            .broadcast_tx
            .as_ref()
            .map(broadcast::Sender::subscribe)
    }

    /// Emit an event to all listeners.
    pub(crate) fn emit(&self, event: &SessionEvent) {
        // Apply filter
        if let Some(filter) = &self.integrations.event_filter
            && !filter(event)
        {
            return;
        }

        // Callback handler
        if let Some(handler) = &self.integrations.event_handler {
            handler(event);
        }

        // Broadcast channel
        if let Some(tx) = &self.integrations.broadcast_tx {
            let _ = tx.send(event.clone());
        }
    }
}

#[cfg(test)]
mod tests;
