// Mimir adapted part of the plan handoff text under Apache-2.0. See crates/mimir-cli/NOTICE.

//! cersei-agent: The high-level Agent API with builder pattern, agentic loop,
//! realtime event streaming, broadcast channels, and reporters.

pub mod auto_dream;
pub mod compact;
pub mod context_analyzer;
mod conversation;
pub mod coordinator;
pub mod effort;
pub mod events;
pub mod plan_mode;
pub mod reporters;
mod runner;
pub mod session_memory;
pub mod system_prompt;

// Re-export runner utilities
pub use runner::apply_tool_result_budget;

use async_trait::async_trait;
use cersei_hooks::Hook;
use cersei_mcp::McpServerConfig;
use cersei_memory::Memory;
use cersei_provider::Provider;
use cersei_tools::permissions::{AllowAll, PermissionGrantStore, PermissionPolicy};
use cersei_tools::todo_write::TodoItem;
use cersei_tools::{CostTracker, Tool, ToolContext, ToolResult};
use cersei_types::*;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{broadcast, mpsc};

// Re-exports
pub use events::{
    AgentStream, ContextCompactionResult, ContextCompactionStart, ContextCompactionStrategy,
    SessionEvent, WarningState,
};
pub use reporters::Reporter;

// ─── Agent output ────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct AgentOutput {
    pub message: Message,
    pub usage: Usage,
    pub stop_reason: StopReason,
    pub turns: u32,
    pub tool_calls: Vec<ToolCallRecord>,
}

/// Input for one agent run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunInput {
    visible_text: String,
    transient_guidance: Vec<String>,
}

/// Context for an accepted plan implementation run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcceptedPlanContext {
    /// Implement the accepted plan in the current conversation.
    CurrentSession,
    /// Implement the accepted plan after the caller has reset conversation context.
    FreshSession,
}

const IMPLEMENT_ACCEPTED_PLAN_PROMPT: &str = "Implement accepted plan";
const CURRENT_SESSION_ACCEPTED_PLAN_PREFIX: &str =
    "[system] The user accepted the saved plan. Implement it now.";
const FRESH_SESSION_ACCEPTED_PLAN_PREFIX: &str = concat!(
    "A previous agent produced the plan below to accomplish the user's task. ",
    "Implement the plan in a fresh context. Treat the plan as the source of ",
    "user intent, re-read files as needed, and carry the work through ",
    "implementation and verification."
);
const PLAN_REFINEMENT_PREFIX: &str = concat!(
    "[system] The visible user turn is feedback on the current saved plan. ",
    "Revise the plan in place: preserve valid decisions, apply the feedback, ",
    "and call SubmitPlan with one complete replacement plan."
);

impl RunInput {
    /// Creates run input from user-visible text.
    #[must_use]
    pub fn new(visible_text: impl Into<String>) -> Self {
        Self {
            visible_text: visible_text.into(),
            transient_guidance: Vec::new(),
        }
    }

    /// Adds request-local model guidance without storing it in history.
    #[must_use]
    pub fn with_transient_guidance(mut self, guidance: impl Into<String>) -> Self {
        let guidance = guidance.into();
        if !guidance.trim().is_empty() {
            self.transient_guidance.push(guidance);
        }
        self
    }

    /// Creates run input for implementing an accepted plan.
    #[must_use]
    pub fn accepted_plan(plan_markdown: impl Into<String>, context: AcceptedPlanContext) -> Self {
        let prefix = match context {
            AcceptedPlanContext::CurrentSession => CURRENT_SESSION_ACCEPTED_PLAN_PREFIX,
            AcceptedPlanContext::FreshSession => FRESH_SESSION_ACCEPTED_PLAN_PREFIX,
        };
        let plan_markdown = plan_markdown.into();
        Self::new(IMPLEMENT_ACCEPTED_PLAN_PROMPT)
            .with_transient_guidance(format!("{prefix}\n\nAccepted plan:\n{plan_markdown}"))
    }

    /// Creates run input for refining the current saved plan from user-visible feedback.
    #[must_use]
    pub fn plan_refinement(
        visible_text: impl Into<String>,
        current_plan_markdown: impl Into<String>,
    ) -> Self {
        let current_plan_markdown = current_plan_markdown.into();
        Self::new(visible_text).with_transient_guidance(format!(
            "{PLAN_REFINEMENT_PREFIX}\n\nCurrent saved plan:\n{current_plan_markdown}"
        ))
    }

    /// Returns the user-visible text persisted as the user turn.
    #[must_use]
    pub fn visible_text(&self) -> &str {
        &self.visible_text
    }

    /// Returns request-local model guidance.
    #[must_use]
    pub fn transient_guidance(&self) -> &[String] {
        &self.transient_guidance
    }
}

impl AgentOutput {
    #[must_use]
    pub fn text(&self) -> &str {
        self.message.get_text().unwrap_or("")
    }
}

#[derive(Debug, Clone)]
pub struct ToolCallRecord {
    pub name: String,
    pub id: String,
    pub input: serde_json::Value,
    pub result: String,
    pub is_error: bool,
    pub details: serde_json::Value,
    pub presentation: cersei_tools::ToolPresentation,
    pub duration: Duration,
}

/// Agent session access mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SessionMode {
    /// Build operation with the configured permission policy.
    #[default]
    Build,
    /// Read-only planning mode.
    Plan,
}

pub type SessionEventHandler = Box<dyn Fn(&SessionEvent) + Send + Sync>;
pub type SessionEventFilter = Box<dyn Fn(&SessionEvent) -> bool + Send + Sync>;

// ─── Agent ───────────────────────────────────────────────────────────────────

pub struct Agent {
    provider: Box<dyn Provider>,
    tools: Vec<Box<dyn Tool>>,
    model: ModelSettings,
    prompts: PromptSettings,
    runtime: RuntimeSettings,
    integrations: AgentIntegrations,
    conversation: ConversationState,
}

struct ModelSettings {
    model: Option<String>,
    max_turns: Option<u32>,
    max_tokens: u32,
    temperature: Option<f32>,
    thinking_budget: Option<u32>,
}

#[derive(Default)]
struct PromptSettings {
    system_prompt: Option<String>,
    append_system_prompt: Option<String>,
}

struct RuntimeSettings {
    working_dir: PathBuf,
    permission_policy: Arc<dyn PermissionPolicy>,
    permission_grants: PermissionGrantStore,
    permission_scope_id: String,
    task_store: cersei_tools::tasks::TaskStore,
    tool_runtime: cersei_tools::ToolRuntimeState,
    cost_tracker: Arc<CostTracker>,
    auto_compact: bool,
    compact_threshold: f64,
    tool_result_budget: usize,
    /// Cadence in turns for `HookEvent::TurnsElapsed`.
    turns_elapsed_cadence: u32,
    benchmark_mode: bool,
    cancel_token: tokio_util::sync::CancellationToken,
    active_run_cancel: Arc<parking_lot::Mutex<Option<tokio_util::sync::CancellationToken>>>,
}

struct AgentIntegrations {
    memory: Option<Arc<dyn Memory>>,
    hooks: Vec<Arc<dyn Hook>>,
    mcp_manager: Option<Arc<cersei_mcp::McpManager>>,
    event_handler: Option<SessionEventHandler>,
    broadcast_tx: Option<broadcast::Sender<SessionEvent>>,
    reporters: Vec<Arc<dyn Reporter>>,
    event_filter: Option<SessionEventFilter>,
}

struct ConversationState {
    session_id: Option<String>,
    messages: Arc<parking_lot::Mutex<Vec<Message>>>,
    cumulative_usage: Arc<parking_lot::Mutex<Usage>>,
}

impl Agent {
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

    /// Return the current `TodoWrite` snapshot for this session.
    #[must_use]
    pub fn todos(&self) -> Vec<TodoItem> {
        self.runtime.tool_runtime.get_todos(self.session_id())
    }

    /// Restore `TodoWrite` state from persisted session messages.
    pub fn restore_todo_state(&self, messages: &[Message]) {
        let todos = cersei_tools::todo_write::latest_todos_from_messages(messages);
        if todos.is_empty() {
            self.runtime.tool_runtime.clear_todos(self.session_id());
        } else {
            self.runtime
                .tool_runtime
                .set_todos(self.session_id(), todos);
        }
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

        let agent = Arc::clone(self);

        tokio::spawn(async move {
            let result =
                runner::run_agent_streaming(&agent, input, event_tx.clone(), control_rx).await;
            match result {
                Ok(output) => {
                    let _ = event_tx.send(SessionEvent::Complete(output)).await;
                }
                Err(e) => {
                    let _ = event_tx.send(SessionEvent::Error(e.to_string())).await;
                }
            }
        });

        AgentStream::new(event_rx, control_tx)
    }

    /// Multi-turn: send a follow-up message in the same conversation.
    ///
    /// # Errors
    ///
    /// Returns an error when provider completion, tool execution, memory, MCP,
    /// or hook processing fails.
    pub async fn reply(&self, input: RunInput) -> cersei_types::Result<AgentOutput> {
        runner::run_agent(self, input).await
    }

    /// Access the conversation history.
    #[must_use]
    pub fn messages(&self) -> Vec<Message> {
        self.conversation.messages.lock().clone()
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
        if should_load_history {
            if let (Some(memory), Some(session_id)) =
                (&self.integrations.memory, &self.conversation.session_id)
            {
                let history = memory.load(session_id).await?;
                if !history.is_empty() {
                    let mut history = history;
                    conversation::normalize_consecutive_assistant_messages(&mut history);
                    self.restore_todo_state(&history);
                    self.conversation.messages.lock().extend(history);
                }
            }
        }

        let messages = {
            let mut messages = self.conversation.messages.lock();
            conversation::push_message(&mut messages, message);
            messages.clone()
        };

        if let (Some(memory), Some(session_id)) =
            (&self.integrations.memory, &self.conversation.session_id)
        {
            memory.store(session_id, &messages).await?;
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

        Ok(runner::execute_tool_once(self, tool_name.into(), input).await)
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
        if let Some(filter) = &self.integrations.event_filter {
            if !filter(event) {
                return;
            }
        }

        // Callback handler
        if let Some(handler) = &self.integrations.event_handler {
            handler(event);
        }

        // Broadcast channel
        if let Some(tx) = &self.integrations.broadcast_tx {
            let _ = tx.send(event.clone());
        }

        // Reporters
        for reporter in &self.integrations.reporters {
            let reporter = Arc::clone(reporter);
            let event = event.clone();
            tokio::spawn(async move {
                reporter.on_event(&event).await;
            });
        }
    }
}

// ─── Agent builder ───────────────────────────────────────────────────────────

pub struct AgentBuilder {
    provider: Option<Box<dyn Provider>>,
    tools: Vec<Box<dyn Tool>>,
    model: ModelSettings,
    prompts: PromptSettings,
    runtime: BuilderRuntimeSettings,
    integrations: BuilderIntegrations,
    conversation: BuilderConversationState,
}

struct BuilderRuntimeSettings {
    working_dir: Option<PathBuf>,
    permission_policy: Option<Arc<dyn PermissionPolicy>>,
    permission_grants: PermissionGrantStore,
    permission_scope_id: Option<String>,
    task_store: cersei_tools::tasks::TaskStore,
    tool_runtime: cersei_tools::ToolRuntimeState,
    cancel_token: Option<tokio_util::sync::CancellationToken>,
    auto_compact: bool,
    compact_threshold: f64,
    tool_result_budget: usize,
    turns_elapsed_cadence: u32,
    benchmark_mode: bool,
}

struct BuilderIntegrations {
    memory: Option<Arc<dyn Memory>>,
    hooks: Vec<Arc<dyn Hook>>,
    mcp_manager: Option<Arc<cersei_mcp::McpManager>>,
    mcp_servers: Vec<McpServerConfig>,
    event_handler: Option<SessionEventHandler>,
    broadcast_capacity: Option<usize>,
    reporters: Vec<Arc<dyn Reporter>>,
    event_filter: Option<SessionEventFilter>,
}

#[derive(Default)]
struct BuilderConversationState {
    session_id: Option<String>,
    initial_messages: Option<Vec<Message>>,
}

impl Default for AgentBuilder {
    fn default() -> Self {
        Self {
            provider: None,
            tools: Vec::new(),
            model: ModelSettings {
                model: None,
                max_turns: None,
                max_tokens: 16384,
                temperature: None,
                thinking_budget: None,
            },
            prompts: PromptSettings::default(),
            runtime: BuilderRuntimeSettings {
                working_dir: None,
                permission_policy: None,
                permission_grants: PermissionGrantStore::new(),
                permission_scope_id: None,
                task_store: cersei_tools::tasks::TaskStore::new(),
                tool_runtime: cersei_tools::ToolRuntimeState::new(),
                cancel_token: None,
                auto_compact: true,
                compact_threshold: 0.9,
                tool_result_budget: 50_000,
                turns_elapsed_cadence: 10,
                benchmark_mode: false,
            },
            integrations: BuilderIntegrations {
                memory: None,
                hooks: Vec::new(),
                mcp_manager: None,
                mcp_servers: Vec::new(),
                event_handler: None,
                broadcast_capacity: None,
                reporters: Vec::new(),
                event_filter: None,
            },
            conversation: BuilderConversationState::default(),
        }
    }
}

impl AgentBuilder {
    #[must_use]
    pub fn provider(mut self, p: impl Provider + 'static) -> Self {
        self.provider = Some(Box::new(p));
        self
    }

    /// Accept a pre-boxed provider. Useful when the caller already has a
    /// `Box<dyn Provider>` (e.g., the delegation primitive, which builds
    /// child providers via a factory closure).
    #[must_use]
    pub fn provider_boxed(mut self, p: Box<dyn Provider>) -> Self {
        self.provider = Some(p);
        self
    }

    #[must_use]
    pub fn tool(mut self, t: impl Tool + 'static) -> Self {
        self.tools.push(Box::new(t));
        self
    }

    #[must_use]
    pub fn tools(mut self, ts: Vec<Box<dyn Tool>>) -> Self {
        self.tools.extend(ts);
        self
    }

    #[must_use]
    pub fn system_prompt(mut self, s: impl Into<String>) -> Self {
        self.prompts.system_prompt = Some(s.into());
        self
    }

    #[must_use]
    pub fn append_system_prompt(mut self, s: impl Into<String>) -> Self {
        self.prompts.append_system_prompt = Some(s.into());
        self
    }

    #[must_use]
    pub fn model(mut self, m: impl Into<String>) -> Self {
        self.model.model = Some(m.into());
        self
    }

    #[must_use]
    pub fn max_turns(mut self, n: u32) -> Self {
        self.model.max_turns = Some(n);
        self
    }

    #[must_use]
    pub fn max_tokens(mut self, n: u32) -> Self {
        self.model.max_tokens = n;
        self
    }

    #[must_use]
    pub fn temperature(mut self, t: f32) -> Self {
        self.model.temperature = Some(t);
        self
    }

    #[must_use]
    pub fn thinking_budget(mut self, tokens: u32) -> Self {
        self.model.thinking_budget = Some(tokens);
        self
    }

    #[must_use]
    pub fn working_dir(mut self, p: impl Into<PathBuf>) -> Self {
        self.runtime.working_dir = Some(p.into());
        self
    }

    #[must_use]
    pub fn permission_policy(mut self, p: impl PermissionPolicy + 'static) -> Self {
        self.runtime.permission_policy = Some(Arc::new(p));
        self
    }

    #[must_use]
    pub fn permission_policy_arc(mut self, p: Arc<dyn PermissionPolicy>) -> Self {
        self.runtime.permission_policy = Some(p);
        self
    }

    #[must_use]
    pub fn inherited_task_store(mut self, store: cersei_tools::tasks::TaskStore) -> Self {
        self.runtime.task_store = store;
        self
    }

    #[must_use]
    pub fn inherited_tool_runtime(mut self, state: cersei_tools::ToolRuntimeState) -> Self {
        self.runtime.tool_runtime = state;
        self
    }

    #[must_use]
    pub fn inherited_permission_grants(mut self, grants: PermissionGrantStore) -> Self {
        self.runtime.permission_grants = grants;
        self
    }

    #[must_use]
    pub fn permission_scope_id(mut self, id: impl Into<String>) -> Self {
        self.runtime.permission_scope_id = Some(id.into());
        self
    }

    #[must_use]
    pub fn memory(mut self, m: impl Memory + 'static) -> Self {
        self.integrations.memory = Some(Arc::new(m));
        self
    }

    #[must_use]
    pub fn session_id(mut self, id: impl Into<String>) -> Self {
        self.conversation.session_id = Some(id.into());
        self
    }

    #[must_use]
    pub fn hook(mut self, h: impl Hook + 'static) -> Self {
        self.integrations.hooks.push(Arc::new(h));
        self
    }

    #[must_use]
    pub fn mcp_server(mut self, config: McpServerConfig) -> Self {
        self.integrations.mcp_servers.push(config);
        self
    }

    /// Attach an MCP manager without exposing raw MCP tools.
    #[must_use]
    pub fn mcp_manager(mut self, manager: Arc<cersei_mcp::McpManager>) -> Self {
        self.integrations.mcp_manager = Some(manager);
        self
    }

    #[must_use]
    pub fn on_event(mut self, f: impl Fn(&SessionEvent) + Send + Sync + 'static) -> Self {
        self.integrations.event_handler = Some(Box::new(f));
        self
    }

    #[must_use]
    pub fn enable_broadcast(mut self, capacity: usize) -> Self {
        self.integrations.broadcast_capacity = Some(capacity);
        self
    }

    #[must_use]
    pub fn reporter(mut self, r: impl Reporter + 'static) -> Self {
        self.integrations.reporters.push(Arc::new(r));
        self
    }

    #[must_use]
    pub fn event_filter(
        mut self,
        f: impl Fn(&SessionEvent) -> bool + Send + Sync + 'static,
    ) -> Self {
        self.integrations.event_filter = Some(Box::new(f));
        self
    }

    #[must_use]
    pub fn cancel_token(mut self, token: tokio_util::sync::CancellationToken) -> Self {
        self.runtime.cancel_token = Some(token);
        self
    }

    #[must_use]
    pub fn auto_compact(mut self, enabled: bool) -> Self {
        self.runtime.auto_compact = enabled;
        self
    }

    #[must_use]
    pub fn compact_threshold(mut self, threshold: f64) -> Self {
        self.runtime.compact_threshold = threshold;
        self
    }

    #[must_use]
    pub fn tool_result_budget(mut self, chars: usize) -> Self {
        self.runtime.tool_result_budget = chars;
        self
    }

    /// How often `HookEvent::TurnsElapsed` fires (default 10). Set to 0 to
    /// disable. Used by skill-nudge hooks for agent-curated skill review.
    #[must_use]
    pub fn turns_elapsed_cadence(mut self, n: u32) -> Self {
        self.runtime.turns_elapsed_cadence = n;
        self
    }

    /// Pre-populate conversation history (for provider switching mid-session).
    #[must_use]
    pub fn with_messages(mut self, msgs: Vec<Message>) -> Self {
        self.conversation.initial_messages = Some(msgs);
        self
    }

    /// Enable benchmark mode (self-verification loop for terminal-bench).
    #[must_use]
    pub fn benchmark_mode(mut self, enabled: bool) -> Self {
        self.runtime.benchmark_mode = enabled;
        self
    }

    /// Builds an agent from this configuration.
    ///
    /// # Errors
    ///
    /// Returns an error when no provider is configured or when MCP connection
    /// setup fails.
    pub async fn build(mut self) -> cersei_types::Result<Agent> {
        let mcp_manager = if self.integrations.mcp_servers.is_empty() {
            self.integrations.mcp_manager.take()
        } else {
            if self.integrations.mcp_manager.is_some() {
                return Err(CerseiError::Config(
                    "configure either MCP servers or an MCP manager, not both".to_string(),
                ));
            }
            let manager =
                Arc::new(cersei_mcp::McpManager::connect(&self.integrations.mcp_servers).await?);
            for definition in manager.tool_definitions().await {
                self.tools.push(Box::new(McpToolAdapter::new(
                    definition,
                    Arc::clone(&manager),
                )));
            }
            Some(manager)
        };

        self.build_with_mcp(mcp_manager)
    }

    /// Builds an agent without asynchronous integrations.
    ///
    /// # Errors
    ///
    /// Returns an error when no provider is configured or when MCP servers are
    /// configured for this synchronous path.
    pub fn build_sync(mut self) -> cersei_types::Result<Agent> {
        if !self.integrations.mcp_servers.is_empty() {
            return Err(CerseiError::Config(
                "MCP servers require AgentBuilder::build().await".to_string(),
            ));
        }

        let mcp_manager = self.integrations.mcp_manager.take();
        self.build_with_mcp(mcp_manager)
    }

    fn build_with_mcp(
        self,
        mcp_manager: Option<Arc<cersei_mcp::McpManager>>,
    ) -> cersei_types::Result<Agent> {
        let provider = self
            .provider
            .ok_or_else(|| CerseiError::Config("Provider is required".into()))?;

        let working_dir = self
            .runtime
            .working_dir
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

        let broadcast_tx = self.integrations.broadcast_capacity.map(|cap| {
            let (tx, _) = broadcast::channel(cap);
            tx
        });

        let session_id = self
            .conversation
            .session_id
            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
        let permission_scope_id = self
            .runtime
            .permission_scope_id
            .unwrap_or_else(|| session_id.clone());

        Ok(Agent {
            provider,
            tools: self.tools,
            model: self.model,
            prompts: self.prompts,
            runtime: RuntimeSettings {
                working_dir,
                permission_policy: self
                    .runtime
                    .permission_policy
                    .unwrap_or_else(|| Arc::new(AllowAll)),
                permission_grants: self.runtime.permission_grants,
                permission_scope_id,
                task_store: self.runtime.task_store,
                tool_runtime: self.runtime.tool_runtime,
                cost_tracker: Arc::new(CostTracker::new()),
                auto_compact: self.runtime.auto_compact,
                compact_threshold: self.runtime.compact_threshold,
                tool_result_budget: self.runtime.tool_result_budget,
                turns_elapsed_cadence: if self.runtime.turns_elapsed_cadence == 0 {
                    u32::MAX
                } else {
                    self.runtime.turns_elapsed_cadence
                },
                benchmark_mode: self.runtime.benchmark_mode,
                cancel_token: self.runtime.cancel_token.unwrap_or_default(),
                active_run_cancel: Arc::new(parking_lot::Mutex::new(None)),
            },
            integrations: AgentIntegrations {
                memory: self.integrations.memory,
                hooks: self.integrations.hooks,
                mcp_manager,
                event_handler: self.integrations.event_handler,
                broadcast_tx,
                reporters: self.integrations.reporters,
                event_filter: self.integrations.event_filter,
            },
            conversation: ConversationState {
                session_id: Some(session_id),
                messages: Arc::new(parking_lot::Mutex::new(
                    self.conversation.initial_messages.unwrap_or_default(),
                )),
                cumulative_usage: Arc::new(parking_lot::Mutex::new(Usage::default())),
            },
        })
    }

    /// Build + run in one shot.
    ///
    /// # Errors
    ///
    /// Returns any build or run error produced by the configured agent.
    pub async fn run_with(self, input: RunInput) -> cersei_types::Result<AgentOutput> {
        self.build().await?.run(input).await
    }
}

struct McpToolAdapter {
    definition: ToolDefinition,
    manager: Arc<cersei_mcp::McpManager>,
}

impl McpToolAdapter {
    fn new(definition: ToolDefinition, manager: Arc<cersei_mcp::McpManager>) -> Self {
        Self {
            definition,
            manager,
        }
    }
}

#[async_trait]
impl Tool for McpToolAdapter {
    fn name(&self) -> &str {
        &self.definition.name
    }

    fn description(&self) -> &str {
        &self.definition.description
    }

    fn input_schema(&self) -> serde_json::Value {
        self.definition.input_schema.clone()
    }

    fn permission_level(&self) -> cersei_tools::PermissionLevel {
        cersei_tools::PermissionLevel::Dangerous
    }

    fn category(&self) -> cersei_tools::ToolCategory {
        cersei_tools::ToolCategory::Mcp
    }

    async fn execute(&self, input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
        match self.manager.call_tool(self.name(), Some(input)).await {
            Ok(output) => ToolResult::success(output).with_metadata(serde_json::json!({
                "source": "mcp",
                "tool": self.name(),
            })),
            Err(error) => ToolResult::error(format!("MCP tool failed: {error}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};

    struct NoopProvider;

    #[async_trait]
    impl Provider for NoopProvider {
        fn name(&self) -> &'static str {
            "noop"
        }

        fn context_window(&self, _: &str) -> u64 {
            4096
        }

        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn complete(&self, _: CompletionRequest) -> cersei_types::Result<CompletionStream> {
            Err(CerseiError::Provider("noop provider should not run".into()))
        }
    }

    #[test]
    fn session_mode_facade_is_session_scoped() {
        let runtime = cersei_tools::ToolRuntimeState::new();
        let first = Agent::builder()
            .provider(NoopProvider)
            .session_id("first")
            .inherited_tool_runtime(runtime.clone())
            .build_sync()
            .expect("first agent should build");
        let second = Agent::builder()
            .provider(NoopProvider)
            .session_id("second")
            .inherited_tool_runtime(runtime)
            .build_sync()
            .expect("second agent should build");

        assert_eq!(first.mode(), SessionMode::Build);
        assert_eq!(first.toggle_plan_mode(), SessionMode::Plan);
        assert_eq!(first.mode(), SessionMode::Plan);
        assert_eq!(second.mode(), SessionMode::Build);

        first.set_mode(SessionMode::Build);
        assert_eq!(first.mode(), SessionMode::Build);
    }

    #[tokio::test]
    async fn attached_mcp_manager_does_not_add_raw_mcp_tools() {
        let manager = Arc::new(
            cersei_mcp::McpManager::connect(&[])
                .await
                .expect("empty MCP manager should connect"),
        );

        let agent = Agent::builder()
            .provider(NoopProvider)
            .mcp_manager(Arc::clone(&manager))
            .build()
            .await
            .expect("agent should build with attached MCP manager");

        assert!(agent.integrations.mcp_manager.is_some());
        assert!(agent.tools.is_empty());
    }

    #[tokio::test]
    async fn attached_mcp_manager_rejects_mcp_servers() {
        let manager = Arc::new(
            cersei_mcp::McpManager::connect(&[])
                .await
                .expect("empty MCP manager should connect"),
        );

        let result = Agent::builder()
            .provider(NoopProvider)
            .mcp_manager(manager)
            .mcp_server(McpServerConfig::stdio("raw", "missing-command", &[]))
            .build()
            .await;
        let Err(error) = result else {
            panic!("builder should reject both MCP paths");
        };

        assert!(
            error
                .to_string()
                .contains("either MCP servers or an MCP manager")
        );
    }

    #[test]
    fn accepted_plan_input_keeps_plan_in_transient_guidance() {
        let input = RunInput::accepted_plan(
            "# Requirements\nShip the state machine",
            AcceptedPlanContext::CurrentSession,
        );

        assert_eq!(input.visible_text(), "Implement accepted plan");
        assert_eq!(input.transient_guidance().len(), 1);
        assert!(input.transient_guidance()[0].contains("The user accepted the saved plan"));
        assert!(input.transient_guidance()[0].contains("# Requirements\nShip the state machine"));
    }

    #[test]
    fn accepted_plan_input_can_describe_fresh_context() {
        let input = RunInput::accepted_plan("Plan body", AcceptedPlanContext::FreshSession);

        assert_eq!(input.visible_text(), "Implement accepted plan");
        assert!(input.transient_guidance()[0].contains("Implement the plan in a fresh context"));
    }

    #[test]
    fn plan_refinement_input_keeps_feedback_visible_and_plan_transient() {
        let input = RunInput::plan_refinement("tighten the tests", "# Testing\nRun cargo test");

        assert_eq!(input.visible_text(), "tighten the tests");
        assert_eq!(input.transient_guidance().len(), 1);
        assert!(input.transient_guidance()[0].contains("feedback on the current saved plan"));
        assert!(input.transient_guidance()[0].contains("# Testing\nRun cargo test"));
    }
}
