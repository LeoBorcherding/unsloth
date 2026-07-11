use super::*;
use crate::plan::PlanDocument;
use crate::session::{ActiveStreamKind, QueuedFollowUp};

use crate::state::PlanActionChooser;
use cersei_agent::events::{PlanEvent, RunEvent, SessionEvent, StreamEvent, ToolEvent};
use cersei_memory::SessionStore;
use cersei_tools::{ToolDisplayKind, ToolOutputProfile, ToolPresentation};
use cersei_types::{
    ImageSource, Message, PlanDeliveryStage, PlanProposal, PlanTab, StopReason, Usage,
};
use ratatui::termina::{
    Event as TerminalEvent, WindowSize,
    event::{
        KeyCode, KeyEvent, KeyEventKind, Modifiers as KeyModifiers, MouseButton, MouseEvent,
        MouseEventKind,
    },
};
use ratatui_textarea::DataCursor;
use serde_json::json;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

fn seed_openrouter_catalog(store: &crate::config::ConfigStore, model: &str) {
    let cache_path = store.models_dev_cache_path();
    std::fs::create_dir_all(
        cache_path
            .parent()
            .expect("models.dev cache should have parent"),
    )
    .expect("cache dir should be created");
    std::fs::write(
        cache_path,
        format!(
            r#"{{"openrouter":{{"id":"openrouter","name":"OpenRouter","env":["OPENROUTER_API_KEY"],"api":"https://openrouter.ai/api/v1","models":{{"{model}":{{"name":"OpenRouter Test","reasoning":false,"tool_call":true,"modalities":{{"input":["text"],"output":["text"]}},"limit":{{"context":128000,"output":8192}}}}}}}}}}"#
        ),
    )
    .expect("openrouter catalog should be written");
}

fn test_image_source(data: &str) -> ImageSource {
    ImageSource::base64("image/png", data, None)
}

fn instruction_file(
    path: PathBuf,
    scope: InstructionScope,
) -> cersei_memory::instructions::InstructionFileInfo {
    cersei_memory::instructions::InstructionFileInfo {
        path,
        scope,
        content: "rules".to_string(),
        mtime: 0,
    }
}

#[test]
fn startup_context_label_is_short_for_single_project_agents_md() {
    let cwd = PathBuf::from("workspace").join("project");
    let instructions = vec![instruction_file(
        cwd.join("AGENTS.md"),
        InstructionScope::Project,
    )];

    let labels = context_labels_for_instructions(&instructions, &cwd);

    assert_eq!(labels, vec!["AGENTS.md".to_string()]);
}

#[test]
fn startup_context_labels_use_paths_when_multiple_agents_files_exist() {
    let cwd = PathBuf::from("workspace").join("project");
    let instructions = vec![
        instruction_file(
            PathBuf::from("home").join(".mimir").join("AGENTS.md"),
            InstructionScope::User,
        ),
        instruction_file(cwd.join("AGENTS.md"), InstructionScope::Project),
        instruction_file(
            cwd.join(".mimir").join("AGENTS.md"),
            InstructionScope::Local,
        ),
    ];

    let labels = context_labels_for_instructions(&instructions, &cwd);

    assert_eq!(
        labels,
        vec![
            PathBuf::from("home")
                .join(".mimir")
                .join("AGENTS.md")
                .display()
                .to_string(),
            "AGENTS.md".to_string(),
            PathBuf::from(".mimir")
                .join("AGENTS.md")
                .display()
                .to_string(),
        ]
    );
}

#[test]
fn startup_context_label_uses_home_relative_path() {
    let cwd = PathBuf::from("workspace").join("project");
    let home = PathBuf::from("home");
    let path = home.join(".mimir").join("AGENTS.md");
    let expected = format!(
        "~{}{}",
        std::path::MAIN_SEPARATOR,
        PathBuf::from(".mimir").join("AGENTS.md").display()
    );

    let label = context_path_label(&path, &cwd, Some(&home));

    assert_eq!(label, expected);
}

struct NoopProvider;
#[derive(Debug, Default)]
struct RecordedCompletionRequest {
    system: String,
    tool_names: Vec<String>,
    submit_schema: Option<serde_json::Value>,
    messages: Vec<Message>,
}

struct RecordingProvider {
    request: Arc<std::sync::Mutex<Option<RecordedCompletionRequest>>>,
}

#[async_trait::async_trait]
impl cersei_provider::Provider for NoopProvider {
    fn name(&self) -> &'static str {
        "noop"
    }

    fn context_window(&self, _: &str) -> u64 {
        4096
    }

    fn capabilities(&self, _: &str) -> cersei_provider::ProviderCapabilities {
        cersei_provider::ProviderCapabilities::default()
    }

    async fn complete(
        &self,
        _: cersei_provider::CompletionRequest,
    ) -> cersei_types::Result<cersei_provider::CompletionStream> {
        Err(cersei_types::CerseiError::Provider(
            "noop provider should not run".to_string(),
        ))
    }
}

#[derive(Clone)]
struct DeterministicProvider;

#[async_trait::async_trait]
impl cersei_provider::Provider for DeterministicProvider {
    fn name(&self) -> &'static str {
        "deterministic"
    }
    fn context_window(&self, _: &str) -> u64 {
        128_000
    }
    fn capabilities(&self, _: &str) -> cersei_provider::ProviderCapabilities {
        cersei_provider::ProviderCapabilities::default()
    }
    async fn complete(
        &self,
        _: cersei_provider::CompletionRequest,
    ) -> cersei_types::Result<cersei_provider::CompletionStream> {
        let (tx, rx) = tokio::sync::mpsc::channel(8);
        tokio::spawn(async move {
            let events = [
                cersei_types::StreamEvent::MessageStart {
                    id: "message-1".to_string(),
                    model: "deterministic".to_string(),
                },
                cersei_types::StreamEvent::ContentBlockStart {
                    index: 0,
                    block_type: "text".to_string(),
                    id: None,
                    name: None,
                    provider_data: serde_json::Value::Null,
                },
                cersei_types::StreamEvent::TextDelta {
                    index: 0,
                    text: "done".to_string(),
                },
                cersei_types::StreamEvent::ContentBlockStop { index: 0 },
                cersei_types::StreamEvent::MessageDelta {
                    stop_reason: Some(StopReason::EndTurn),
                    usage: Some(Usage {
                        input_tokens: 10,
                        output_tokens: 1,
                        ..Default::default()
                    }),
                },
                cersei_types::StreamEvent::MessageStop,
            ];
            for event in events {
                let _ = tx.send(event).await;
            }
        });
        Ok(cersei_provider::CompletionStream::new(rx))
    }
}

#[async_trait::async_trait]
impl cersei_provider::Provider for RecordingProvider {
    fn name(&self) -> &'static str {
        "recording"
    }

    fn context_window(&self, _: &str) -> u64 {
        128_000
    }

    fn capabilities(&self, _: &str) -> cersei_provider::ProviderCapabilities {
        cersei_provider::ProviderCapabilities::default()
    }

    async fn complete(
        &self,
        request: cersei_provider::CompletionRequest,
    ) -> cersei_types::Result<cersei_provider::CompletionStream> {
        let recorded = RecordedCompletionRequest {
            system: request.system.unwrap_or_default(),
            tool_names: request.tools.iter().map(|tool| tool.name.clone()).collect(),
            submit_schema: request
                .tools
                .iter()
                .find(|tool| tool.name == cersei_tools::tool_names::SUBMIT)
                .map(|tool| tool.input_schema.clone()),
            messages: request.messages,
        };
        *self
            .request
            .lock()
            .expect("recorded request mutex should not be poisoned") = Some(recorded);
        Err(cersei_types::CerseiError::Provider(
            "recording provider stops after capturing request".to_string(),
        ))
    }
}

struct PendingProvider;

#[async_trait::async_trait]
impl cersei_provider::Provider for PendingProvider {
    fn name(&self) -> &'static str {
        "pending"
    }

    fn context_window(&self, _: &str) -> u64 {
        4096
    }

    fn capabilities(&self, _: &str) -> cersei_provider::ProviderCapabilities {
        cersei_provider::ProviderCapabilities::default()
    }

    async fn complete(
        &self,
        _: cersei_provider::CompletionRequest,
    ) -> cersei_types::Result<cersei_provider::CompletionStream> {
        std::future::pending().await
    }
}

fn cancelled_output() -> Box<cersei_agent::AgentOutput> {
    Box::new(cersei_agent::AgentOutput {
        message: Message::assistant(""),
        usage: Usage::default(),
        stop_reason: StopReason::Cancelled,
        turns: 1,
        tool_calls: Vec::new(),
    })
}

fn submitted_plan(name: &str) -> PlanProposal {
    PlanProposal {
        name: name.to_string(),
        tabs: vec![
            PlanTab {
                title: "Requirements".to_string(),
                body: "Ship the structured plan.".to_string(),
            },
            PlanTab {
                title: "Technical Design".to_string(),
                body: "Wire submitted plan proposals through crates/mimir-cli/src/app/mod.rs."
                    .to_string(),
            },
            PlanTab {
                title: "Testing".to_string(),
                body: "Cover live save and resume.".to_string(),
            },
        ],
        delivery_steps: vec![
            PlanDeliveryStage {
                title: "Tool metadata".to_string(),
                body: "Persist the submitted plan in typed tool metadata.".to_string(),
            },
            PlanDeliveryStage {
                title: "Mimir save".to_string(),
                body: "Render and save the plan from Plan(Submitted) events.".to_string(),
            },
        ],
    }
}

fn in_progress_status(step: &str) -> cersei_tools::status_update::StatusItem {
    cersei_tools::status_update::StatusItem {
        step: step.to_string(),
        status: cersei_tools::status_update::StatusItemStatus::InProgress,
    }
}

fn prompt_submission(text: &str) -> crate::state::SubmittedPrompt {
    crate::state::SubmittedPrompt::new(text.to_string(), Vec::new(), Vec::new())
}

fn text_only_connection() -> crate::llm::connection::Connection {
    let provider = cersei_provider::registry::ProviderSpec {
        id: "text-only".to_string(),
        name: "Text Only".to_string(),
        base_url: "http://localhost".to_string(),
        api_format: cersei_provider::registry::ApiFormat::OpenAiChatCompletions,
        credential_kind: cersei_provider::registry::CredentialKind::ApiKey,
        auth: cersei_provider::registry::AuthRequirement::None,
        env_keys: Vec::new(),
        headers: Vec::new(),
        cache_hints: cersei_provider::ProviderCacheHintPolicy::disabled(),
        cache_hints_configured: false,
        default_model: "text-only-model".to_string(),
        models: vec![cersei_provider::registry::ModelSpec::new("text-only-model")],
    };
    crate::llm::connection::ConnectionDraft::new(
        provider,
        cersei_provider::registry::AuthStore::no_credentials(),
    )
    .with_model("text-only-model")
    .expect("text-only test connection should resolve")
}

fn reasoning_connection(
    thinking_level_map: Option<cersei_provider::registry::ThinkingLevelMap>,
) -> crate::llm::connection::Connection {
    let mut model = cersei_provider::registry::ModelSpec::new("reasoning-model");
    model.capabilities.thinking = true;
    model.thinking_level_map = thinking_level_map;
    let provider = cersei_provider::registry::ProviderSpec {
        id: "reasoning".to_string(),
        name: "Reasoning".to_string(),
        base_url: "http://localhost".to_string(),
        api_format: cersei_provider::registry::ApiFormat::OpenAiChatCompletions,
        credential_kind: cersei_provider::registry::CredentialKind::ApiKey,
        auth: cersei_provider::registry::AuthRequirement::None,
        env_keys: Vec::new(),
        headers: Vec::new(),
        cache_hints: cersei_provider::ProviderCacheHintPolicy::disabled(),
        cache_hints_configured: false,
        default_model: "reasoning-model".to_string(),
        models: vec![model],
    };
    crate::llm::connection::ConnectionDraft::new(
        provider,
        cersei_provider::registry::AuthStore::no_credentials(),
    )
    .with_model("reasoning-model")
    .expect("reasoning test connection should resolve")
}

fn empty_agent_output() -> cersei_agent::AgentOutput {
    cersei_agent::AgentOutput {
        message: Message::assistant(""),
        usage: Usage::default(),
        stop_reason: StopReason::EndTurn,
        turns: 0,
        tool_calls: Vec::new(),
    }
}

async fn open_sessions_and_wait(app: &mut App) {
    app.open_sessions();
    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("sessions event should arrive")
        .expect("event channel should stay open");
    app.handle_event(event).await.unwrap();
}

fn attach_noop_agent(app: &mut App) {
    attach_noop_agent_with_memory(app, cersei_memory::InMemorySessionStore::new());
}

fn attach_noop_agent_with_memory(
    app: &mut App,
    memory: impl cersei_memory::SessionStore + 'static,
) {
    let agent = cersei_agent::Agent::builder()
        .provider(NoopProvider)
        .shared_memory(Arc::new(memory))
        .session_id(app.session_config.id.clone())
        .working_dir(app.session_config.cwd.clone())
        .build()
        .expect("noop agent should build");
    app.session.attach_agent(Arc::new(agent));
    app.sync_agent_mode();
}

fn attach_deterministic_agent(app: &mut App, memory: cersei_memory::JsonlSessionStore) {
    let agent = cersei_agent::Agent::builder()
        .provider(DeterministicProvider)
        .shared_memory(Arc::new(memory))
        .session_id(app.session_config.id.clone())
        .working_dir(app.session_config.cwd.clone())
        .model("deterministic")
        .build()
        .expect("deterministic agent should build");
    app.session.attach_agent(Arc::new(agent));
    app.sync_agent_mode();
}

fn attach_recording_agent(
    app: &mut App,
    request: Arc<std::sync::Mutex<Option<RecordedCompletionRequest>>>,
) {
    let tools = crate::agent::tools::mimir_toolset(
        &app.session_config,
        false,
        app.mimir_memory.clone(),
        false,
        None,
        None,
    )
    .tools;
    let agent = cersei_agent::Agent::builder()
        .provider(RecordingProvider { request })
        .tools(tools)
        .session_id(app.session_config.id.clone())
        .working_dir(app.session_config.cwd.clone())
        .build()
        .expect("recording agent should build");
    app.session.attach_agent(Arc::new(agent));
    app.sync_agent_mode();
}

fn attach_pending_agent_with_memory(
    app: &mut App,
    memory: impl cersei_memory::SessionStore + 'static,
) {
    let agent = cersei_agent::Agent::builder()
        .provider(PendingProvider)
        .shared_memory(Arc::new(memory))
        .session_id(app.session_config.id.clone())
        .working_dir(app.session_config.cwd.clone())
        .build()
        .expect("pending agent should build");
    app.session.attach_agent(Arc::new(agent));
    app.sync_agent_mode();
}

fn completed_subagent_snapshot(
    id: &str,
    description: &str,
) -> crate::subagents::runs::SubagentSnapshot {
    crate::subagents::runs::SubagentSnapshot {
        id: id.to_string(),
        nickname: "Atlas".to_string(),
        agent: "explore".to_string(),
        model: String::new(),
        description: description.to_string(),
        status: crate::subagents::runs::SubagentStatus::Completed,
        background: true,
        parent_tool_call_id: None,
        turns: 3,
        max_turns: 30,
        tool_uses: 2,
        tokens: 1_024,
        context_percent: 12.0,
        compactions: 0,
        elapsed: Duration::from_secs(2),
        activity: "completed".to_string(),
    }
}

struct LifecycleStatusFailMemory {
    inner: cersei_memory::InMemorySessionStore,
    fail_status: Option<cersei_memory::PlanLifecycleStatus>,
    fail_compression_cancel: bool,
}

impl LifecycleStatusFailMemory {
    fn new(fail_status: cersei_memory::PlanLifecycleStatus) -> Self {
        Self {
            inner: cersei_memory::InMemorySessionStore::new(),
            fail_status: Some(fail_status),
            fail_compression_cancel: false,
        }
    }

    fn compression_cancel_failure() -> Self {
        Self {
            inner: cersei_memory::InMemorySessionStore::new(),
            fail_status: None,
            fail_compression_cancel: true,
        }
    }
}

#[async_trait::async_trait]
impl cersei_memory::SessionStore for LifecycleStatusFailMemory {
    async fn checkpoint(
        &self,
        session_id: &str,
        messages: &[Message],
        file_contexts: &[cersei_memory::SessionFileContextRecord],
    ) -> cersei_memory::SessionCheckpointResult {
        cersei_memory::SessionStore::checkpoint(&self.inner, session_id, messages, file_contexts)
            .await
    }

    async fn load(&self, session_id: &str) -> cersei_types::Result<Vec<Message>> {
        cersei_memory::SessionStore::load(&self.inner, session_id).await
    }

    async fn session_entries(
        &self,
        session_id: &str,
    ) -> cersei_types::Result<Vec<cersei_memory::SessionEntry>> {
        cersei_memory::SessionStore::session_entries(&self.inner, session_id).await
    }

    async fn delete_session(&self, session_id: &str) -> cersei_types::Result<()> {
        cersei_memory::SessionStore::delete_session(&self.inner, session_id).await
    }

    async fn append_entries(
        &self,
        session_id: &str,
        parent: cersei_memory::SessionAppendParent,
        entries: &[cersei_memory::SessionAppendItem],
    ) -> cersei_memory::SessionAppendResult {
        if entries.iter().any(|entry| {
            matches!(
                entry,
                cersei_memory::SessionAppendItem::PlanLifecycle(lifecycle)
                    if Some(lifecycle.status) == self.fail_status
            )
        }) {
            return Err(cersei_memory::SessionAppendError {
                appended_entries: 0,
                entry_ids: Vec::new(),
                source: cersei_types::CerseiError::Config(
                    "forced plan lifecycle failure".to_string(),
                ),
            });
        }
        cersei_memory::SessionStore::append_entries(&self.inner, session_id, parent, entries).await
    }
    async fn append_entries_if_revision(
        &self,
        session_id: &str,
        expected: &cersei_memory::SessionRevision,
        entries: &[cersei_memory::SessionAppendItem],
    ) -> std::result::Result<
        cersei_memory::SessionRevisionAppendOutcome,
        cersei_memory::SessionAppendError,
    > {
        cersei_memory::SessionStore::append_entries_if_revision(
            &self.inner,
            session_id,
            expected,
            entries,
        )
        .await
    }

    async fn terminalize_compression_intent(
        &self,
        session_id: &str,
        terminal: &cersei_memory::SessionCompressionIntent,
    ) -> std::result::Result<
        cersei_memory::SessionCompressionIntentTransitionOutcome,
        cersei_memory::SessionAppendError,
    > {
        if self.fail_compression_cancel
            && terminal.status == cersei_memory::CompressionIntentStatus::Cancelled
        {
            return Err(cersei_memory::SessionAppendError {
                appended_entries: 0,
                entry_ids: Vec::new(),
                source: cersei_types::CerseiError::Config(
                    "forced compression cancellation failure".to_string(),
                ),
            });
        }
        cersei_memory::SessionStore::terminalize_compression_intent(
            &self.inner,
            session_id,
            terminal,
        )
        .await
    }

    async fn session_revision(
        &self,
        session_id: &str,
    ) -> cersei_types::Result<cersei_memory::SessionRevision> {
        cersei_memory::SessionStore::session_revision(&self.inner, session_id).await
    }

    async fn active_leaf_target(
        &self,
        session_id: &str,
    ) -> cersei_types::Result<cersei_memory::SessionLeafTarget> {
        cersei_memory::SessionStore::active_leaf_target(&self.inner, session_id).await
    }

    async fn set_active_leaf_target(
        &self,
        session_id: &str,
        target: cersei_memory::SessionLeafTarget,
    ) -> cersei_types::Result<()> {
        cersei_memory::SessionStore::set_active_leaf_target(&self.inner, session_id, target).await
    }

    async fn tree_snapshot(
        &self,
        session_id: &str,
        active_leaf: cersei_memory::SessionLeafTarget,
    ) -> cersei_types::Result<Arc<cersei_memory::SessionTreeSnapshot>> {
        cersei_memory::SessionStore::tree_snapshot(&self.inner, session_id, active_leaf).await
    }

    async fn project_session(
        &self,
        session_id: &str,
        active_leaf: cersei_memory::SessionLeafTarget,
    ) -> cersei_types::Result<Arc<cersei_memory::SessionProjectionSnapshot>> {
        cersei_memory::SessionStore::project_session(&self.inner, session_id, active_leaf).await
    }

    async fn move_active_leaf(
        &self,
        session_id: &str,
        new_leaf: cersei_memory::SessionLeafTarget,
        summary: Option<cersei_memory::SessionBranchSummary>,
    ) -> cersei_types::Result<cersei_memory::SessionMoveOutcome> {
        cersei_memory::SessionStore::move_active_leaf(&self.inner, session_id, new_leaf, summary)
            .await
    }

    async fn resolve_session_selection(
        &self,
        session_id: &str,
        selected_entry_id: &str,
    ) -> cersei_types::Result<cersei_memory::SessionSelection> {
        cersei_memory::SessionStore::resolve_session_selection(
            &self.inner,
            session_id,
            selected_entry_id,
        )
        .await
    }

    async fn abandoned_branch_messages(
        &self,
        session_id: &str,
        from_leaf_id: &str,
        to_target: cersei_memory::SessionLeafTarget,
    ) -> cersei_types::Result<Vec<Message>> {
        cersei_memory::SessionStore::abandoned_branch_messages(
            &self.inner,
            session_id,
            from_leaf_id,
            to_target,
        )
        .await
    }

    async fn sessions(&self) -> cersei_types::Result<cersei_memory::SessionListing> {
        cersei_memory::SessionStore::sessions(&self.inner).await
    }
}

fn assert_registered_plan_artifact(app: &App, document: &PlanDocument, name: &str) {
    let artifact = app
        .session
        .plan_artifact()
        .expect("plan artifact should register on the agent runtime");
    assert_eq!(artifact.path(), document.path.as_path());
    assert_eq!(artifact.name(), Some(name));
}
fn set_plan_lifecycle(app: &mut App, status: cersei_memory::PlanLifecycleStatus) {
    let document = app
        .state
        .plan
        .document()
        .expect("plan document should exist before setting lifecycle");
    app.state
        .plan
        .set_lifecycle(cersei_memory::SessionPlanLifecycle {
            artifact: cersei_agent::PlanArtifactRef::new(
                document.slug.clone(),
                document.path.clone(),
                document.slug.clone(),
                document.display_name(),
            ),
            status,
            source_tool_id: None,
        });
}

fn transcript_with_plan_lifecycle(
    document: &PlanDocument,
    status: cersei_memory::PlanLifecycleStatus,
) -> cersei_memory::SessionTranscript {
    cersei_memory::SessionTranscript {
        header: None,
        entries: vec![
            cersei_memory::SessionEntry::new_message(
                "root".to_string(),
                None,
                "2026-06-24T12:00:00.000Z".to_string(),
                Message::user("root"),
            ),
            cersei_memory::SessionEntry::new_plan_lifecycle(
                "plan".to_string(),
                Some("root".to_string()),
                "2026-06-24T12:00:01.000Z".to_string(),
                cersei_memory::SessionPlanLifecycle {
                    artifact: cersei_agent::PlanArtifactRef::new(
                        document.slug.clone(),
                        document.path.clone(),
                        document.slug.clone(),
                        document.display_name(),
                    ),
                    status,
                    source_tool_id: None,
                },
            ),
        ],
        path: None,
    }
}

fn restore_plan_for_document(
    app: &mut App,
    document: &PlanDocument,
    status: cersei_memory::PlanLifecycleStatus,
) -> color_eyre::Result<()> {
    let transcript = transcript_with_plan_lifecycle(document, status);
    let lifecycle = transcript
        .active_plan_lifecycle(&cersei_memory::SessionLeafTarget::Entry("plan".to_string()))?;
    app.restore_plan_for_session(lifecycle);
    Ok(())
}

fn restore_without_plan_lifecycle(app: &mut App) {
    app.restore_plan_for_session(None);
}

fn open_plan_review(app: &mut App) {
    app.set_input_mode(crate::state::InputMode::Plan);
    app.state.plan.start_session("session-a");
    app.state.plan.review_submitted_plan(PlanDocument::new(
        "session-a".to_string(),
        "ship-feature".to_string(),
        "plan.md".into(),
        None,
        "# Requirements\nNeed it\n# Testing\nRun tests".to_string(),
    ));
    app.refresh_plan_status();
}

#[tokio::test]
async fn git_branch_event_updates_footer_state_only_on_change() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.state.mark_clean();
    app.handle_app_event(AppEvent::GitBranchResolved {
        branch: Some("main".to_string()),
    })
    .await
    .unwrap();
    assert_eq!(app.footer_git_branch(), Some("main"));
    assert!(app.state.view.dirty);

    app.state.mark_clean();
    app.handle_app_event(AppEvent::GitBranchResolved {
        branch: Some("main".to_string()),
    })
    .await
    .unwrap();
    assert!(!app.state.view.dirty);

    app.handle_app_event(AppEvent::GitBranchResolved { branch: None })
        .await
        .unwrap();
    assert_eq!(app.footer_git_branch(), None);
    assert!(app.state.view.dirty);
}

#[tokio::test]
async fn ctrl_c_while_streaming_queues_cancel() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.begin_stream();

    app.handle_key_events(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    match app.events.next().await.unwrap() {
        Event::App(AppEvent::Cancel) => {}
        event => panic!("expected cancel app event, got {event:?}"),
    }
}

#[tokio::test]
async fn ctrl_c_with_prompt_text_clears_before_cancel_or_quit() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.begin_stream();
    app.state.insert_str("draft follow-up");

    app.handle_key_events(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    assert!(app.state.input_is_empty());
    assert!(!app.quit_armed);
    assert!(
        tokio::time::timeout(Duration::from_millis(10), app.events.next())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn escape_while_non_agent_streaming_queues_cancel() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.begin_stream();

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();

    match app.events.next().await.unwrap() {
        Event::App(AppEvent::Cancel) => {}
        event => panic!("expected cancel app event, got {event:?}"),
    }
}

#[tokio::test]
async fn rapid_double_escape_rewinds_after_cancel_barrier() {
    let memory = cersei_memory::InMemorySessionStore::new();
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_pending_agent_with_memory(&mut app, memory.clone());
    let session_id = app.session_config.id.clone();

    app.submit_prompt(prompt_submission("cancel me"));
    wait_for_active_session_entry(&app).await;

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(app.state.view.status, "Cancelling");

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(app.state.view.status, "Rewinding stream");
    assert!(app.session.is_streaming());
    assert!(
        tokio::time::timeout(Duration::from_millis(10), app.events.next())
            .await
            .is_err()
    );

    drain_until_tree_navigation_starts(&mut app).await;
    drain_until_idle(&mut app).await;

    assert_eq!(app.state.prompt.text(), "cancel me");
    assert_eq!(app.state.view.status, "Stream rewound");
    assert!(!app.state.view.is_streaming);
    assert_eq!(
        cersei_memory::SessionStore::active_leaf_target(&memory, &session_id)
            .await
            .unwrap(),
        cersei_memory::SessionLeafTarget::Root
    );
}

#[tokio::test]
async fn double_escape_rewinds_stream_to_submitted_prompt() {
    let memory = cersei_memory::InMemorySessionStore::new();
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_pending_agent_with_memory(&mut app, memory.clone());
    let session_id = app.session_config.id.clone();

    app.submit_prompt(prompt_submission("rewrite this"));
    wait_for_active_session_entry(&app).await;
    app.state.apply_stream_event(&StreamEvent::TextDelta {
        index: 0,
        text: "partial".to_string(),
    });

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();

    drain_until_tree_navigation_starts(&mut app).await;
    drain_until_idle(&mut app).await;

    assert_eq!(app.state.prompt.text(), "rewrite this");
    assert_eq!(app.state.view.status, "Stream rewound");
    assert!(!app.state.view.is_streaming);
    assert!(app.state.transcript.turns.is_empty());
    assert_eq!(
        cersei_memory::SessionStore::active_leaf_target(&memory, &session_id)
            .await
            .unwrap(),
        cersei_memory::SessionLeafTarget::Root
    );
}

#[tokio::test]
async fn escape_after_cancel_completes_still_rewinds_stream() {
    let memory = cersei_memory::InMemorySessionStore::new();
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_pending_agent_with_memory(&mut app, memory.clone());
    let session_id = app.session_config.id.clone();

    app.submit_prompt(prompt_submission("rewrite this"));
    wait_for_active_session_entry(&app).await;
    app.state.apply_stream_event(&StreamEvent::TextDelta {
        index: 0,
        text: "partial".to_string(),
    });

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();
    drain_until_stream_cancelled(&mut app).await;
    assert_eq!(app.state.view.status, "Operation aborted");
    assert!(!app.session.is_streaming());

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(
        app.session.active_stream_kind(),
        Some(ActiveStreamKind::TreeNavigation)
    );
    drain_until_idle(&mut app).await;

    assert_eq!(app.state.prompt.text(), "rewrite this");
    assert_eq!(
        cersei_memory::SessionStore::active_leaf_target(&memory, &session_id)
            .await
            .unwrap(),
        cersei_memory::SessionLeafTarget::Root
    );
}

#[tokio::test]
async fn escape_during_transcript_expansion_routes_to_stream_control() {
    let memory = cersei_memory::InMemorySessionStore::new();
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_pending_agent_with_memory(&mut app, memory);

    app.submit_prompt(prompt_submission("keep control"));
    wait_for_active_session_entry(&app).await;
    app.handle_key_events(KeyEvent::new(KeyCode::Char('t'), KeyModifiers::CONTROL))
        .await
        .unwrap();
    assert!(app.state.transcript_expansion_is_open());

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(app.state.transcript_expansion_is_open());
    assert_eq!(app.state.view.status, "Cancelling");
    assert!(
        tokio::time::timeout(Duration::from_millis(10), app.events.next())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn escape_during_overlay_routes_to_stream_control() {
    let memory = cersei_memory::InMemorySessionStore::new();
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_pending_agent_with_memory(&mut app, memory);

    app.submit_prompt(prompt_submission("keep overlay"));
    wait_for_active_session_entry(&app).await;
    app.open_command_menu();
    assert!(app.state.view.overlay.is_open());

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(app.state.view.overlay.is_open());
    assert_eq!(app.state.view.status, "Cancelling");
    assert!(
        tokio::time::timeout(Duration::from_millis(10), app.events.next())
            .await
            .is_err()
    );
}

async fn handle_next_session_event(app: &mut App, reason: &str) {
    let stream_kind = app.session.active_stream_kind();
    let event = tokio::time::timeout(Duration::from_secs(1), app.session.next_event())
        .await
        .expect(reason)
        .expect(reason);
    app.handle_agent_event_for_stream(stream_kind, Some(event))
        .await;
}

async fn drain_until_tree_navigation_starts(app: &mut App) {
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while app.session.active_stream_kind() != Some(ActiveStreamKind::TreeNavigation) {
        assert!(
            std::time::Instant::now() < deadline,
            "tree rewind should start after cancel barrier"
        );
        handle_next_session_event(app, "cancelled stream should emit events").await;
    }
}

async fn drain_until_idle(app: &mut App) {
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while app.session.is_streaming() || app.state.view.is_streaming {
        assert!(
            std::time::Instant::now() < deadline,
            "session stream should finish"
        );
        handle_next_session_event(app, "session stream should emit events").await;
    }
}

async fn drain_until_stream_cancelled(app: &mut App) {
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while app.session.is_streaming() {
        assert!(
            std::time::Instant::now() < deadline,
            "cancelled stream should finish"
        );
        handle_next_session_event(app, "cancelled stream should emit events").await;
    }
}

async fn wait_for_active_session_entry(app: &App) {
    let deadline = std::time::Instant::now() + Duration::from_secs(1);
    loop {
        assert!(
            std::time::Instant::now() < deadline,
            "session active leaf should update"
        );
        if matches!(
            app.session.active_leaf_target().await.unwrap(),
            cersei_memory::SessionLeafTarget::Entry(_)
        ) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test]
async fn slash_while_streaming_inserts_literal_text() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.begin_stream();

    app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.prompt.text(), "/");
    assert!(
        tokio::time::timeout(Duration::from_millis(10), app.events.next())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn resize_event_requests_redraw() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.mark_clean();

    app.handle_event(Event::Terminal(TerminalEvent::WindowResized(WindowSize {
        cols: 120,
        rows: 40,
        pixel_width: None,
        pixel_height: None,
    })))
    .await
    .unwrap();

    assert!(app.state.view.dirty);
}

#[tokio::test]
async fn ctrl_c_empty_prompt_requires_second_press_to_quit() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    assert!(app.quit_armed);
    assert_eq!(app.state.view.status, QUIT_CONFIRM_STATUS);
    assert!(
        tokio::time::timeout(Duration::from_millis(10), app.events.next())
            .await
            .is_err()
    );

    app.handle_key_events(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    match app.events.next().await.unwrap() {
        Event::App(AppEvent::Quit) => {}
        event => panic!("expected quit app event, got {event:?}"),
    }
}

#[tokio::test]
async fn ctrl_c_twice_quits_even_when_overlay_is_open() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.open_command_menu();
    assert!(app.state.view.overlay.is_open());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    assert!(app.state.view.overlay.is_open());
    assert!(app.quit_armed);
    assert_eq!(app.state.view.status, QUIT_CONFIRM_STATUS);
    assert!(
        tokio::time::timeout(Duration::from_millis(10), app.events.next())
            .await
            .is_err()
    );

    app.handle_key_events(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    match app.events.next().await.unwrap() {
        Event::App(AppEvent::Quit) => {}
        event => panic!("expected quit app event, got {event:?}"),
    }
}

#[tokio::test]
async fn slash_quit_exits_after_shutdown_event() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.submit_prompt(prompt_submission("/quit"));
    match app.events.next().await.unwrap() {
        Event::App(AppEvent::Quit) => {}
        event => panic!("expected quit app event, got {event:?}"),
    }
    app.handle_app_event(AppEvent::Quit).await.unwrap();

    assert!(app.state.view.should_quit);
}

#[tokio::test]
async fn slash_effort_cycles_thinking_effort_with_transcript_feedback() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let mut session_config = SessionConfig::with_id(tempdir.path(), "session-a");
    session_config.thinking_effort = crate::session::ThinkingEffort::High;
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);

    app.submit_prompt(prompt_submission("/effort"));

    assert_eq!(
        app.session_config.thinking_effort,
        crate::session::ThinkingEffort::XHigh
    );
    assert_eq!(app.state.view.status, "Thinking effort switched to xhigh");
    assert!(app.state.transcript.turns.iter().any(|turn| {
        turn.text_content()
            .contains("Thinking effort switched to xhigh")
    }));
    assert!(matches!(app.state.view.overlay, Overlay::None));
}

#[tokio::test]
async fn slash_effort_sets_explicit_thinking_effort() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig::with_id(tempdir.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);

    app.submit_prompt(prompt_submission("/effort max"));

    assert_eq!(
        app.session_config.thinking_effort,
        crate::session::ThinkingEffort::Max
    );
    assert_eq!(app.state.view.status, "Thinking effort switched to max");
}

#[tokio::test]
async fn slash_effort_maps_explicit_value_to_current_model_capability() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig::with_id(tempdir.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    app.connected_provider = Some(reasoning_connection(Some(
        cersei_provider::registry::ThinkingLevelMap::from_effort_values(["high", "max"]),
    )));
    app.connected_model_supports_thinking = true;

    app.submit_prompt(prompt_submission("/effort low"));

    assert_eq!(
        app.session_config.thinking_effort,
        crate::session::ThinkingEffort::High
    );
    assert_eq!(
        app.state.view.status,
        "Thinking effort switched to high (mapped from low)"
    );
}

#[tokio::test]
async fn inline_quit_command_uses_the_shutdown_event() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let mut running = completed_subagent_snapshot("agent-on-quit", "Inspect shutdown");
    running.status = crate::subagents::runs::SubagentStatus::Running;
    app.subagents.insert_snapshot_for_test(running);
    let mut commands = crate::commands::CommandPalette::inline();
    commands.filter.insert_str("quit");
    app.state.view.overlay = Overlay::CommandMenu(Box::new(commands));

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert!(!app.state.view.should_quit);
    match app.events.next().await.unwrap() {
        Event::App(AppEvent::Quit) => {}
        event => panic!("expected quit app event, got {event:?}"),
    }
    app.handle_app_event(AppEvent::Quit).await.unwrap();

    assert!(app.state.view.should_quit);
    assert!(app.subagents.snapshots().is_empty());
}

#[tokio::test]
async fn q_inserts_text_instead_of_quitting() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('q'), KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.prompt.text(), "q");
    assert!(
        tokio::time::timeout(Duration::from_millis(10), app.events.next())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn escape_idle_does_not_quit() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(!app.state.view.should_quit);
    assert!(
        tokio::time::timeout(Duration::from_millis(10), app.events.next())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn cancel_app_event_marks_stream_as_cancelling() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.begin_stream();

    app.handle_app_event(AppEvent::Cancel).await.unwrap();

    assert!(app.state.view.is_streaming);
    assert_eq!(app.state.view.status, "Cancelling");
    assert!(app.state.transcript.turns.is_empty());
}

#[tokio::test]
async fn second_cancel_while_cancelling_hard_aborts_active_stream() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent(&mut app);
    app.submit_prompt(prompt_submission("cancel me"));
    assert!(app.session.is_streaming());

    app.handle_app_event(AppEvent::Cancel).await.unwrap();
    assert!(app.session.is_streaming());
    assert!(app.state.view.is_streaming);
    assert_eq!(app.state.view.status, "Cancelling");

    app.handle_agent_event(Some(SessionEvent::Stream(StreamEvent::TextDelta {
        index: 0,
        text: "partial".to_string(),
    })));
    app.state.view.set_model_retry(1, 3, Duration::from_secs(1));
    app.handle_app_event(AppEvent::Cancel).await.unwrap();
    assert!(!app.session.is_streaming());
    assert!(!app.state.view.is_streaming);
    assert_eq!(app.state.view.status, "Operation aborted");
}

#[tokio::test]
async fn cancel_flushes_pending_settings_rebuild_state() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.begin_stream();
    let request_id = app.next_background_request_id();
    app.pending_agent_rebuild = Some(AgentRebuildState::Scheduled(request_id));

    app.handle_app_event(AppEvent::Cancel).await.unwrap();

    assert!(app.state.view.is_streaming);
    assert_eq!(app.state.view.status, "Cancelling");
    assert!(app.pending_agent_rebuild.is_none());
}

#[tokio::test]
async fn cancel_app_event_clears_active_user_request() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Started {
        name: "ask_user".to_string(),
        id: "ask-1".to_string(),
        input: json!({
            "questions": [{
                "id": "provider",
                "prompt": "Which provider?",
                "options": [
                    {"label": "Both", "description": "Cover both providers."},
                    {"label": "RunPod", "description": "RunPod only."}
                ]
            }]
        }),
        presentation: ToolPresentation::new(ToolDisplayKind::UserRequest),
    })));
    app.state.insert_str("draft notes");

    assert_eq!(
        app.state.input_surface(),
        crate::state::InputSurface::UserRequest
    );

    app.handle_app_event(AppEvent::Cancel).await.unwrap();

    assert!(app.state.transcript.active_user_request().is_none());
    assert_eq!(
        app.state.input_surface(),
        crate::state::InputSurface::Prompt
    );
    assert!(app.state.prompt.is_empty());
    assert_eq!(app.state.view.status, "Cancelling");
}

#[tokio::test]
async fn ctrl_c_after_cancelled_user_request_arms_quit() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Started {
        name: "ask_user".to_string(),
        id: "ask-1".to_string(),
        input: json!({
            "questions": [{
                "id": "provider",
                "prompt": "Which provider?",
                "options": [
                    {"label": "Both", "description": "Cover both providers."},
                    {"label": "RunPod", "description": "RunPod only."}
                ]
            }]
        }),
        presentation: ToolPresentation::new(ToolDisplayKind::UserRequest),
    })));

    app.handle_app_event(AppEvent::Cancel).await.unwrap();
    app.handle_agent_event(Some(SessionEvent::Run(RunEvent::Complete(
        cancelled_output(),
    ))));
    app.handle_key_events(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    assert!(app.quit_armed);
    assert_eq!(app.state.view.status, QUIT_CONFIRM_STATUS);
}

#[tokio::test]
async fn expired_user_request_submit_exits_question_ui() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Started {
        name: "ask_user".to_string(),
        id: "ask-1".to_string(),
        input: json!({
            "questions": [{
                "id": "provider",
                "prompt": "Which provider?",
                "options": [
                    {"label": "Both", "description": "Cover both providers."},
                    {"label": "RunPod", "description": "RunPod only."}
                ]
            }]
        }),
        presentation: ToolPresentation::new(ToolDisplayKind::UserRequest),
    })));

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(app.state.transcript.active_user_request().is_none());
    assert_eq!(
        app.state.input_surface(),
        crate::state::InputSurface::Prompt
    );
    assert_eq!(app.state.view.status, "Question expired");
}

#[tokio::test]
async fn user_request_notes_accept_spaces_after_tab() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Started {
        name: "ask_user".to_string(),
        id: "ask-1".to_string(),
        input: json!({
            "questions": [{
                "id": "provider",
                "prompt": "Which provider?",
                "options": [
                    {"label": "Both", "description": "Cover both providers."},
                    {"label": "RunPod", "description": "RunPod only."}
                ]
            }]
        }),
        presentation: ToolPresentation::new(ToolDisplayKind::UserRequest),
    })));

    app.handle_key_events(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Char('b'), KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.prompt.text(), "a b");
    assert!(
        app.state
            .transcript
            .active_user_request()
            .is_some_and(crate::state::ActiveRequest::notes_visible)
    );
}

#[tokio::test]
async fn enter_submits_buffered_input() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.insert_str("hello agent");

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    match app.events.next().await.unwrap() {
        Event::App(AppEvent::SubmitInput(prompt)) => assert_eq!(prompt.text(), "hello agent"),
        event => panic!("expected submit app event, got {event:?}"),
    }
}

#[tokio::test]
async fn resume_alias_opens_sessions_overlay() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.submit_prompt(prompt_submission("/resume"));

    assert!(matches!(app.state.view.overlay, Overlay::Sessions(_)));
}

#[test]
fn model_selector_opens_without_credentials_ui() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.open_model_settings();

    let Overlay::Model(model) = &app.state.view.overlay else {
        panic!("expected model overlay");
    };
    assert_eq!(model.filter.text(), "");
    assert_eq!(app.state.view.status, "Select model");
}

#[test]
fn model_selector_lists_builtin_provider_from_auth_file() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    seed_openrouter_catalog(&app.config_store, "anthropic/claude-sonnet-4.5");
    app.config_store
        .save_provider_api_key("openrouter", "sk-test")
        .expect("auth should save");

    app.open_model_settings();

    let Overlay::Model(model) = &app.state.view.overlay else {
        panic!("expected model overlay");
    };
    assert!(
        model
            .choices
            .iter()
            .any(|choice| choice.provider_id == "openrouter")
    );
}

#[tokio::test]
async fn model_selector_hides_unconfigured_catalog_models_but_connector_lists_provider() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    std::fs::create_dir_all(app.config_store.agent_dir())
        .expect("agent config dir should be created");
    std::fs::write(
        app.config_store.models_path(),
        r#"{"providers":{"cortecs-test":{"name":"Cortecs Test","baseUrl":"https://api.cortecs.test/v1","api":"openai-chat-completions","auth":"required","env":["MIMIR_TEST_CORTECS_KEY"],"models":{"model-a":{}}}}}"#,
    )
    .expect("models config should be written");

    app.open_model_settings();

    let Overlay::Model(model) = &app.state.view.overlay else {
        panic!("expected model overlay");
    };
    assert!(
        model
            .choices
            .iter()
            .all(|choice| choice.provider_id != "cortecs-test")
    );

    app.open_provider_connector();

    let Overlay::Login(login) = &app.state.view.overlay else {
        panic!("expected login overlay");
    };
    assert!(
        login
            .providers()
            .iter()
            .any(|provider| provider.id == "cortecs-test")
    );
}

#[test]
fn model_selector_excludes_hidden_models() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let hidden_model = "anthropic/claude-sonnet-4.5";
    seed_openrouter_catalog(&app.config_store, hidden_model);
    app.config_store
        .save_provider_api_key("openrouter", "sk-test")
        .expect("auth should save");
    app.config_store
        .toggle_hidden_model("openrouter", hidden_model)
        .expect("model should hide");

    app.open_model_settings();

    let Overlay::Model(model) = &app.state.view.overlay else {
        panic!("expected model overlay");
    };
    assert!(
        model
            .visible_choices()
            .iter()
            .all(|choice| choice.model != hidden_model)
    );
    assert!(
        model
            .managed_choices()
            .iter()
            .any(|choice| choice.model == hidden_model)
    );
}

#[test]
fn manage_models_toggles_visibility() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.view.overlay = Overlay::Model(Box::new(crate::state::ModelOverlay::new(
        vec![crate::state::ModelChoice::new(
            "openrouter".to_string(),
            "OpenRouter".to_string(),
            "anthropic/claude-sonnet-4.5".to_string(),
        )],
        std::collections::HashMap::new(),
        None,
        None,
    )));
    if let Overlay::Model(model) = &mut app.state.view.overlay {
        model.show_manage();
    }

    app.toggle_model_visibility(&crate::state::ModelChoice::new(
        "openrouter".to_string(),
        "OpenRouter".to_string(),
        "anthropic/claude-sonnet-4.5".to_string(),
    ));

    let (settings, warnings) = app
        .config_store
        .load_settings_with_project(&app.session_config.cwd, true);
    assert!(warnings.is_empty());
    assert_eq!(
        settings.hidden_models.get("openrouter"),
        Some(&vec!["anthropic/claude-sonnet-4.5".to_string()])
    );
}

#[test]
fn manage_models_reports_project_visibility_override() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    std::fs::create_dir_all(cwd.join(".mimir")).expect("project config dir should be created");
    std::fs::write(
        cwd.join(".mimir").join("settings.json"),
        r#"{"hiddenModels":{}}"#,
    )
    .expect("project settings should be written");
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.session_config.cwd = cwd;
    app.session_config.project_trusted = true;
    let choice = crate::state::ModelChoice::new(
        "openrouter".to_string(),
        "OpenRouter".to_string(),
        "anthropic/claude-sonnet-4.5".to_string(),
    );
    app.state.view.overlay = Overlay::Model(Box::new(crate::state::ModelOverlay::new(
        vec![choice.clone()],
        std::collections::HashMap::new(),
        None,
        None,
    )));
    if let Overlay::Model(model) = &mut app.state.view.overlay {
        model.show_manage();
    }

    app.toggle_model_visibility(&choice);

    assert_eq!(
        app.state.view.status,
        "Project settings override model visibility"
    );
    assert!(app.session_config.hidden_models.is_empty());
    let Overlay::Model(model) = &app.state.view.overlay else {
        panic!("expected model overlay");
    };
    assert!(!model.is_hidden(&choice));
}

#[test]
fn trusted_project_default_override_is_detected() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    std::fs::create_dir_all(cwd.join(".mimir")).expect("project config dir should be created");
    std::fs::write(
        cwd.join(".mimir").join("settings.json"),
        r#"{"defaultProvider":"ollama","defaultModel":"project-model"}"#,
    )
    .expect("project settings should be written");
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.session_config.cwd = cwd;
    app.session_config.project_trusted = true;
    app.config_store
        .save_global_default_model("ollama", "global-model")
        .expect("global default should save");

    assert!(app.trusted_project_overrides_default_model("ollama", "global-model"));
    assert!(!app.trusted_project_overrides_default_model("ollama", "project-model"));
}

#[tokio::test]
async fn model_selector_uses_models_json_and_persists_default() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    std::fs::create_dir_all(app.config_store.agent_dir())
        .expect("agent config dir should be created");
    std::fs::write(
        app.config_store.models_path(),
        r#"{"providers":{"ollama":{"name":"Ollama","baseUrl":"http://localhost:11434/v1","api":"openai-chat-completions","auth":"required","env":["OLLAMA_API_KEY"],"models":{"qwen2.5-coder:7b":{"name":"Qwen 2.5 Coder","limit":{"context":128000}}}}}}"#,
    )
    .expect("models config should be written");
    app.config_store
        .save_provider_api_key("ollama", "sk-test")
        .expect("auth should save");

    app.open_model_settings();
    let choice = {
        let Overlay::Model(model) = &app.state.view.overlay else {
            panic!("expected model overlay");
        };
        let choice = model
            .choices
            .iter()
            .find(|choice| choice.provider_id == "ollama" && choice.model == "qwen2.5-coder:7b")
            .expect("custom ollama model should be listed");
        assert_eq!(choice.display_label(), "Ollama/Qwen 2.5 Coder");
        choice.clone()
    };

    app.connect_model_choice(choice).await.unwrap();

    let (settings, warnings) = app
        .config_store
        .load_settings_with_project(&app.session_config.cwd, true);
    assert!(warnings.is_empty());
    assert_eq!(
        app.connected_provider
            .as_ref()
            .map(crate::llm::connection::Connection::display_label)
            .as_deref(),
        Some("ollama/qwen2.5-coder:7b")
    );
    assert_eq!(settings.default_provider.as_deref(), Some("ollama"));
    assert_eq!(settings.default_model.as_deref(), Some("qwen2.5-coder:7b"));
}

#[test]
fn provider_model_refresh_persists_new_rows_and_updates_the_open_selector() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    std::fs::create_dir_all(app.config_store.agent_dir())
        .expect("agent config dir should be created");
    std::fs::write(
        app.config_store.models_path(),
        r#"{"providers":{"gateway-test":{"name":"Gateway","baseUrl":"https://gateway.test/v1","api":"openai-responses","auth":"required","models":{"model-old":{}}}}}"#,
    )
    .expect("models config should be written");
    app.config_store
        .save_provider_api_key("gateway-test", "sk-test")
        .expect("provider key should be saved");
    app.open_model_settings();
    let request_id = 42;
    let Overlay::Model(overlay) = &mut app.state.view.overlay else {
        panic!("expected model overlay");
    };
    assert!(matches!(
        overlay.selected_action(),
        crate::state::ModelOverlayAction::SelectModel(choice)
            if choice.provider_id == "gateway-test" && choice.model == "model-old"
    ));

    overlay.begin_provider_refresh(request_id, 1);

    app.handle_provider_models_refreshed(
        request_id,
        vec![(
            "gateway-test".to_string(),
            Ok(vec!["model-old".to_string(), "model-new".to_string()]),
        )],
    );

    let Overlay::Model(overlay) = &app.state.view.overlay else {
        panic!("expected model overlay");
    };
    assert!(matches!(
        overlay.selected_action(),
        crate::state::ModelOverlayAction::SelectModel(choice)
            if choice.provider_id == "gateway-test" && choice.model == "model-old"
    ));

    assert!(
        overlay
            .choices
            .iter()
            .any(|choice| { choice.provider_id == "gateway-test" && choice.model == "model-new" })
    );
    assert_eq!(
        overlay.message.as_deref(),
        Some("Added 1 provider models (1 refreshed)")
    );
    let saved: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(app.config_store.models_path())
            .expect("models file should be readable"),
    )
    .expect("models file should remain valid JSON");
    assert_eq!(
        saved["providers"]["gateway-test"]["models"]["model-new"],
        serde_json::json!({})
    );
}

#[tokio::test]
async fn custom_provider_selection_persists_split_config() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let mut login = crate::state::LoginOverlay::new(1);
    login.open_custom_connection();
    login.name.insert_str("Local");
    login.base_url.insert_str("http://localhost:11434");
    login.api_key.insert_str("sk-test");
    let draft = login.custom_connection_draft().unwrap();
    login.begin_validating(2, draft);
    login.show_models(vec!["model-a".to_string(), "model-b".to_string()]);
    app.state.view.overlay = Overlay::Login(Box::new(login));

    app.connect_model("model-a").await.unwrap();

    let (settings, warnings) = app
        .config_store
        .load_settings_with_project(&app.session_config.cwd, true);
    let (auth, auth_warnings) = app.config_store.load_auth();
    assert!(warnings.is_empty());
    assert!(auth_warnings.is_empty());
    assert_eq!(settings.default_provider.as_deref(), Some("custom-local"));
    assert_eq!(settings.default_model.as_deref(), Some("model-a"));
    assert!(matches!(
        auth.get("custom-local"),
        Some(cersei_provider::registry::ProviderCredential::ApiKey(key))
            if key.key() == "sk-test"
    ));
    assert!(
        !std::fs::read_to_string(app.config_store.models_path())
            .unwrap()
            .contains("apiKey")
    );
}

#[test]
fn stale_login_model_fetch_result_after_reopen_is_ignored() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let mut draft_source = crate::state::LoginOverlay::new(1);
    draft_source.open_custom_connection();
    draft_source.name.insert_str("Local");
    draft_source.base_url.insert_str("http://localhost:11434");
    let draft = draft_source.custom_connection_draft().unwrap();

    app.state.view.overlay = Overlay::Login(Box::new(crate::state::LoginOverlay::new(0)));
    let stale_request_id = app.next_background_request_id();
    app.state.view.overlay = Overlay::Login(Box::new(crate::state::LoginOverlay::new(0)));
    let fresh_request_id = app.next_background_request_id();
    assert_ne!(stale_request_id, fresh_request_id);
    if let Overlay::Login(login) = &mut app.state.view.overlay {
        login.begin_validating(fresh_request_id, draft);
    }

    app.handle_login_models_fetched(stale_request_id, Ok(vec!["stale-model".to_string()]));

    let Overlay::Login(login) = &app.state.view.overlay else {
        panic!("login overlay should remain open");
    };
    assert_eq!(login.stage, crate::state::LoginStage::Validating);
    assert!(login.models.is_empty());
}

#[test]
fn stale_chatgpt_oauth_completion_is_ignored() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.view.overlay = Overlay::Login(Box::new(crate::state::LoginOverlay::new(0)));
    let stale_request_id = app.next_background_request_id();
    let fresh_request_id = app.next_background_request_id();
    assert_ne!(stale_request_id, fresh_request_id);

    if let Overlay::Login(login) = &mut app.state.view.overlay {
        login.begin_oauth_device_login(fresh_request_id);
    }

    app.handle_chatgpt_oauth_finished(
        stale_request_id,
        Ok(cersei_provider::registry::ProviderCredential::oauth(
            "access",
            "refresh",
            1_900_000_000_000,
            Some("acct-1".to_string()),
        )),
    );

    let Overlay::Login(login) = &app.state.view.overlay else {
        panic!("login overlay should remain open");
    };
    assert_eq!(login.stage, crate::state::LoginStage::OAuthDeviceCode);
    assert!(!app.provider_credentials.contains_key("chatgpt"));
}

#[tokio::test]
async fn chatgpt_oauth_completion_lists_and_resolves_builtin_models() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.open_provider_connector();

    let oauth_request_id = app.next_background_request_id();
    let Overlay::Login(login) = &mut app.state.view.overlay else {
        panic!("provider connector should be open");
    };
    login.selected_provider = login
        .providers()
        .iter()
        .position(|provider| provider.id == "chatgpt")
        .expect("ChatGPT should be listed");
    login.begin_oauth_device_login(oauth_request_id);

    app.handle_chatgpt_oauth_finished(
        oauth_request_id,
        Ok(cersei_provider::registry::ProviderCredential::oauth(
            "access",
            "refresh",
            1_900_000_000_000,
            Some("acct-1".to_string()),
        )),
    );

    let Overlay::Login(login) = &app.state.view.overlay else {
        panic!("provider connector should remain open");
    };
    assert_eq!(login.stage, crate::state::LoginStage::Validating);
    let validation_request_id = login.request_id;
    let draft = login
        .pending_connection
        .clone()
        .expect("ChatGPT validation should have a connection draft");
    let models = crate::llm::connection::fetch_models(draft)
        .await
        .expect("ChatGPT should use its projected catalog models");
    assert_eq!(
        models,
        vec![
            "gpt-5.5".to_string(),
            "gpt-5.6-luna".to_string(),
            "gpt-5.6-sol".to_string(),
            "gpt-5.6-terra".to_string(),
        ]
    );
    let selectable = crate::llm::connection::selectable_model_rows(
        &app.session_config,
        &app.provider_credentials,
    );
    assert!(selectable.iter().any(|row| {
        row.provider_id == "chatgpt"
            && row.model_id == "gpt-5.6-sol"
            && row.model_name.as_deref() == Some("GPT-5.6 Sol")
    }));

    app.handle_login_models_fetched(validation_request_id, Ok(models));
    let Overlay::Login(login) = &app.state.view.overlay else {
        panic!("provider connector should remain open");
    };
    assert_eq!(login.stage, crate::state::LoginStage::ModelPicker);
    let connection = login
        .connection_for_model("gpt-5.6-sol")
        .expect("a projected ChatGPT model should resolve");
    assert_eq!(
        connection.resolved().api_format,
        cersei_provider::registry::ApiFormat::ChatGptResponses
    );
}

#[tokio::test]
async fn slash_opens_inline_command_menu() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
        .await
        .unwrap();

    let Overlay::CommandMenu(commands) = &app.state.view.overlay else {
        panic!("expected inline command menu");
    };
    assert_eq!(commands.filter.text(), "/");
    assert!(app.state.prompt.is_empty());
}

#[tokio::test]
async fn ctrl_p_without_submitted_plan_keeps_plan_draft_closed() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.insert_str("draft prompt");

    app.handle_key_events(KeyEvent::new(KeyCode::BackTab, KeyModifiers::SHIFT))
        .await
        .unwrap();

    assert!(app.state.is_plan_mode());
    assert!(!app.state.plan.is_view_open());
    assert_eq!(app.state.prompt.text(), "draft prompt");

    app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    assert!(app.state.is_plan_mode());
    assert!(!app.state.plan.is_view_open());
    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert_eq!(app.state.prompt.text(), "draft prompt");
    assert_eq!(app.state.view.status, "No submitted plan yet");
}

#[tokio::test]
async fn ctrl_p_toggles_plan_review_view_without_clearing_actions() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    open_plan_review(&mut app);

    assert!(app.state.is_plan_mode());
    assert!(!app.state.plan.is_view_open());
    assert!(app.state.plan.review_is_pending());
    assert_eq!(app.state.view.status, "Plan review");

    app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    assert!(app.state.is_plan_mode());
    assert!(app.state.plan.is_view_open());
    assert!(app.state.plan.review_is_pending());
    assert_eq!(app.state.view.status, "Plan review");

    app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    assert!(app.state.is_plan_mode());
    assert!(!app.state.plan.is_view_open());
    assert!(app.state.plan.review_is_pending());
    assert_eq!(app.state.view.status, "Plan review");
}

#[tokio::test]
async fn ctrl_p_without_plan_reports_no_plan() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    assert!(!app.state.plan.is_view_open());
    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert_eq!(app.state.view.status, "No submitted plan yet");
}

#[tokio::test]
async fn shift_tab_toggles_chat_and_plan_modes() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::BackTab, KeyModifiers::SHIFT))
        .await
        .unwrap();

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Plan);
    assert!(!app.state.plan.is_view_open());

    app.handle_key_events(KeyEvent::new(KeyCode::BackTab, KeyModifiers::SHIFT))
        .await
        .unwrap();

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Chat);
    assert!(!app.state.plan.review_is_pending());
}

#[test]
fn slash_plan_toggles_plan_mode() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.submit_prompt(prompt_submission("/plan"));

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Plan);
    assert!(!app.state.plan.is_view_open());
    assert_eq!(app.state.view.status, "Plan Mode");
}

#[tokio::test]
async fn new_session_event_resets_ui_state_and_preserves_model_config() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let old_id = app.session_config.id.clone();
    let old_cwd = app.session_config.cwd.clone();
    app.session_config.default_provider = Some("openai".to_string());
    app.session_config.default_model = Some("gpt-test".to_string());
    app.state.push_user("old prompt");
    app.state.insert_str("draft prompt");
    app.state.view.overlay = Overlay::Commands(Box::default());
    app.pending_session_resume = Some(PendingSessionResume {
        request_id: 7,
        target_session_id: "stale-session".to_string(),
    });

    app.handle_event(Event::App(AppEvent::NewSession))
        .await
        .unwrap();

    assert_ne!(app.session_config.id, old_id);
    assert_eq!(app.session_config.cwd, old_cwd);
    assert_eq!(
        app.session_config.default_provider.as_deref(),
        Some("openai")
    );
    assert_eq!(
        app.session_config.default_model.as_deref(),
        Some("gpt-test")
    );
    assert!(app.state.transcript.turns.is_empty());
    assert!(app.state.prompt.is_empty());
    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert!(app.pending_session_resume.is_none());
    assert_eq!(app.state.view.status, "New session · connect a model");
}

#[tokio::test]
async fn new_session_with_saved_provider_resets_before_model_attach_finishes() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let old_id = app.session_config.id.clone();
    app.connected_provider = Some(text_only_connection());
    app.state.push_user("old prompt");
    app.state.insert_str("draft prompt");

    app.handle_event(Event::App(AppEvent::NewSession))
        .await
        .unwrap();

    assert_ne!(app.session_config.id, old_id);
    assert!(app.state.transcript.turns.is_empty());
    assert!(app.state.prompt.is_empty());
    assert!(!app.session.has_agent());
    assert!(app.pending_session_agent_attach.is_some());
    assert_eq!(app.state.view.status, "New session · connecting model");
}

#[tokio::test]
async fn new_session_ignores_late_follow_up_persistence_from_old_session() {
    let memory = cersei_memory::InMemorySessionStore::new();
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent_with_memory(&mut app, memory.clone());
    let old_id = app.session_config.id.clone();

    app.enqueue_realtime_follow_up(prompt_submission("steer this"));
    assert_eq!(app.session.pending_follow_up_count(), 1);
    assert_eq!(
        app.state
            .transcript
            .optimistic_user_turns()
            .last()
            .map(crate::state::OptimisticUserTurn::text_content),
        Some("steer this".to_string())
    );

    app.handle_event(Event::App(AppEvent::NewSession))
        .await
        .unwrap();
    let new_id = app.session_config.id.clone();

    assert_ne!(new_id, old_id);
    assert!(app.state.transcript.turns.is_empty());
    assert!(app.state.transcript.optimistic_user_turns().is_empty());
    assert!(app.state.prompt.is_empty());
    assert_eq!(app.state.view.status, "New session · connect a model");

    let mut saw_persisted = false;
    while !saw_persisted {
        let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
            .await
            .expect("old follow-up persistence event should arrive")
            .expect("event channel should stay open");
        match &event {
            Event::App(AppEvent::FollowUpPromptPersisted {
                session_id,
                result: Ok(_),
                ..
            }) if session_id == &old_id => saw_persisted = true,
            other => panic!("unexpected follow-up persistence event: {other:?}"),
        }
        app.handle_event(event).await.unwrap();
    }

    let mut saw_cancelled = false;
    while !saw_cancelled {
        let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
            .await
            .expect("old follow-up cancellation event should arrive")
            .expect("event channel should stay open");
        match &event {
            Event::App(AppEvent::FollowUpPromptStatusPersisted {
                session_id,
                result: Ok(()),
                ..
            }) if session_id == &old_id => saw_cancelled = true,
            other => panic!("unexpected follow-up cancellation event: {other:?}"),
        }
        app.handle_event(event).await.unwrap();
    }

    assert_eq!(app.session_config.id, new_id);
    assert!(app.state.transcript.turns.is_empty());
    assert!(app.state.transcript.optimistic_user_turns().is_empty());
    assert!(app.state.prompt.is_empty());
    assert_eq!(app.state.view.status, "New session · connect a model");

    let active_leaf = cersei_memory::SessionStore::active_leaf_target(&memory, &old_id)
        .await
        .expect("old active leaf should load");
    let transcript = memory
        .load_transcript(&old_id)
        .expect("old transcript should load");
    assert!(
        transcript
            .pending_prompt_commands(&active_leaf)
            .expect("pending command reducer should run")
            .is_empty()
    );
}

#[test]
fn plan_progress_update_does_not_open_actions_or_save_plan() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    app.state.set_input_mode(crate::state::InputMode::Plan);
    app.state.transcript.turns.push(crate::state::Turn {
        role: crate::state::TurnRole::Assistant,
        parts: vec![crate::state::TurnPart::Text(
            "I am still investigating the codebase.".to_string(),
        )],
    });

    app.handle_assistant_completion();

    assert!(app.state.plan.document().is_none());
    assert!(!app.state.plan.is_view_open());
    assert!(!app.state.plan.review_is_pending());
    assert_eq!(app.state.view.status, PLAN_FORMAT_STATUS);
    assert!(!tmp.path().join(".mimir/plans/progress.md").exists());
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "Integration-style regression covers plan persistence and inline review state in one flow."
)]
async fn plan_submitted_event_saves_and_shows_inline_review() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    app.state.set_input_mode(crate::state::InputMode::Plan);
    app.state
        .set_status_items(vec![in_progress_status("Draft plan")]);

    app.handle_agent_event(Some(SessionEvent::Stream(StreamEvent::TextDelta {
        index: 0,
        text: "draft text that stays transcript text".to_string(),
    })));
    app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Started {
        name: "read_file".to_string(),
        id: "tool-1".to_string(),
        input: json!({ "path": "crates/mimir-cli/src/app/plan_flow.rs" }),
        presentation: ToolPresentation::new(ToolDisplayKind::FileRead),
    })));
    app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Finished {
        name: "read_file".to_string(),
        id: "tool-1".to_string(),
        result: "plan flow contents".to_string(),

        model_result: "plan flow contents".to_string(),
        is_error: false,
        details: serde_json::Value::Null,
        output_profile: ToolOutputProfile::default(),
        presentation: ToolPresentation::new(ToolDisplayKind::FileRead),
        duration: Duration::from_millis(12),
    })));
    assert!(app.state.view.is_streaming);
    assert!(app.state.transcript.progressing_parts().iter().any(
        |part| matches!(part, crate::state::TurnPart::Text(text) if text.contains("draft text"))
    ));

    app.handle_agent_event(Some(SessionEvent::Plan(PlanEvent::Submitted {
        id: "plan-1".to_string(),
        session_id: "session-a".to_string(),
        plan: submitted_plan("Structured plan"),
    })));

    let document = app
        .state
        .plan
        .document()
        .expect("submitted plan should save immediately");
    assert_eq!(document.slug, "session-a-structured-plan");
    assert_eq!(
        document.proposal.as_ref(),
        Some(&submitted_plan("Structured plan"))
    );
    assert_eq!(document.sections[3].title, "Delivery Plan");
    assert!(document.sections[3].body.contains("1. Tool metadata"));
    assert!(document.markdown.contains("# Delivery Plan"));
    assert!(!app.state.plan.is_view_open());
    assert!(app.state.plan.review_is_pending());
    assert!(
        app.state.status.is_empty(),
        "submitted plan should clear the visible work-status list"
    );
    assert!(!app.state.view.is_streaming);
    assert_eq!(
        app.state.input_surface(),
        crate::state::InputSurface::PlanReview {
            plan_view_open: false,
            prompt_empty: true,
            focus: crate::state::PlanControlFocus::Actions
        }
    );
    let transcript_parts = app
        .state
        .transcript
        .progressing_parts()
        .iter()
        .chain(
            app.state
                .transcript
                .turns
                .iter()
                .flat_map(|turn| turn.parts.iter()),
        )
        .collect::<Vec<_>>();
    let preview = transcript_parts
        .iter()
        .copied()
        .find_map(|part| match part {
            crate::state::TurnPart::PlanReady(preview) => Some(preview),
            crate::state::TurnPart::Text(_)
            | crate::state::TurnPart::SubagentCompletion(_)
            | crate::state::TurnPart::Thinking(_)
            | crate::state::TurnPart::Tool(_)
            | crate::state::TurnPart::WorkDuration(_)
            | crate::state::TurnPart::Shell(_)
            | crate::state::TurnPart::Checkpoint(_)
            | crate::state::TurnPart::BranchSummary(_) => None,
        })
        .expect("plan-ready preview should be shown inline");
    assert_eq!(preview.name, "Structured plan");
    assert_eq!(preview.section.title, "Delivery Plan");
    assert!(preview.section.body.contains("Tool metadata"));
    assert!(!preview.section.body.contains("Ship the structured plan"));
    assert!(transcript_parts.iter().any(|part| matches!(
        part,
        crate::state::TurnPart::Text(text)
            if text.contains("draft text that stays transcript text")
    )));
    assert!(transcript_parts.iter().any(|part| matches!(
        part,
        crate::state::TurnPart::Tool(tool)
            if tool.id == "tool-1"
                && tool.name == "read_file"
                && tool.status == crate::state::ToolStatus::Done
    )));
    assert!(!transcript_parts.iter().any(|part| matches!(
        part,
        crate::state::TurnPart::Text(text)
            if text.contains("draft text that should be discarded")
    )));
    assert!(!transcript_parts.iter().any(|part| matches!(
        part,
        crate::state::TurnPart::Tool(tool)
            if tool.name == "plan_ready"
    )));
    assert!(
        tmp.path()
            .join(".mimir/plans/session-a-structured-plan.md")
            .exists()
    );

    app.state.plan.close_view();
    app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    assert!(app.state.plan.is_view_open());
}

#[tokio::test]
async fn plan_submitted_event_commits_work_duration_footer() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    app.state.set_input_mode(crate::state::InputMode::Plan);

    app.state.apply_stream_event(&StreamEvent::TextDelta {
        index: 0,
        text: "draft plan text".to_string(),
    });
    app.state.view.stream_started_at = Instant::now().checked_sub(Duration::from_secs(121));
    app.handle_agent_event(Some(SessionEvent::Plan(PlanEvent::Submitted {
        id: "plan-1".to_string(),
        session_id: "session-a".to_string(),
        plan: submitted_plan("Structured plan"),
    })));

    let parts = app
        .state
        .transcript
        .turns
        .last()
        .expect("assistant turn should be committed")
        .parts
        .as_slice();
    assert!(parts.iter().any(|part| matches!(
        part,
        crate::state::TurnPart::WorkDuration(duration) if duration.as_secs() > 60
    )));
}

#[tokio::test]
async fn resumed_submitted_plan_replays_inline_delivery_preview() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig {
        id: "session-a".to_string(),
        dir: tmp.path().join("sessions"),
        cwd: tmp.path().join("workspace"),
        thinking_effort: crate::session::ThinkingEffort::default(),
        classifier: None,

        summary_model: None,
        brainstorm_mode_enabled: true,
        default_provider: None,
        default_model: None,
        hidden_models: std::collections::HashMap::new(),
        custom_providers: std::collections::HashMap::new(),
        default_project_trust: crate::trust::DefaultProjectTrust::Ask,
        project_trusted: true,
        web_search_provider: cersei_tools::web_search::WebSearchProvider::default(),
        subagents: crate::config::SubagentSettings::default(),

        theme_name: crate::ui::theme::DEFAULT_THEME_NAME.to_string(),
        trace: crate::observability::AgentTraceSettings::disabled(),
    };
    let memory =
        cersei_memory::JsonlSessionStore::with_cwd(session_config.dir.clone(), &session_config.cwd);
    let document = crate::plan::PlanStore::for_cwd(&session_config.cwd)
        .save_submitted("session-a", &submitted_plan("Structured plan"))
        .expect("submitted plan should save");

    cersei_memory::SessionStore::checkpoint(
        &memory,
        "session-a",
        &[Message::user("make a plan")],
        &[],
    )
    .await
    .expect("session should checkpoint");
    cersei_memory::SessionStore::append_entries(
        &memory,
        "session-a",
        cersei_memory::SessionAppendParent::Active,
        &[cersei_memory::SessionAppendItem::PlanLifecycle(
            cersei_memory::SessionPlanLifecycle {
                artifact: cersei_agent::PlanArtifactRef::new(
                    document.slug.clone(),
                    document.path.clone(),
                    document.slug.clone(),
                    document.display_name(),
                ),
                status: cersei_memory::PlanLifecycleStatus::ReviewPending,
                source_tool_id: Some("plan-1".to_string()),
            },
        )],
    )
    .await
    .expect("plan lifecycle should store");

    let transcript = memory
        .load_transcript("session-a")
        .await
        .expect("transcript should load");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    app.state
        .replace_history_transcript(&transcript)
        .expect("transcript should project");

    let preview = app
        .state
        .transcript
        .turns
        .iter()
        .flat_map(|turn| turn.parts.iter())
        .find_map(|part| match part {
            crate::state::TurnPart::PlanReady(preview) => Some(preview),
            crate::state::TurnPart::Text(_)
            | crate::state::TurnPart::SubagentCompletion(_)
            | crate::state::TurnPart::Thinking(_)
            | crate::state::TurnPart::Tool(_)
            | crate::state::TurnPart::WorkDuration(_)
            | crate::state::TurnPart::Shell(_)
            | crate::state::TurnPart::Checkpoint(_)
            | crate::state::TurnPart::BranchSummary(_) => None,
        })
        .expect("submitted plan preview should replay inline");

    assert_eq!(preview.name, "Structured plan");
    assert_eq!(preview.section.title, "Delivery Plan");
    assert!(preview.section.body.contains("Tool metadata"));
}

#[test]
fn plan_submitted_event_registers_runtime_plan_artifact() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    attach_noop_agent(&mut app);
    app.state.set_input_mode(crate::state::InputMode::Plan);

    app.handle_agent_event(Some(SessionEvent::Plan(PlanEvent::Submitted {
        id: "plan-1".to_string(),
        session_id: "session-a".to_string(),
        plan: submitted_plan("Structured plan"),
    })));

    let document = app
        .state
        .plan
        .document()
        .expect("submitted plan should save");
    assert_registered_plan_artifact(&app, document, "Structured plan");
}

#[test]
fn plan_updated_replaces_content_without_moving_current_artifact() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    app.state.set_input_mode(crate::state::InputMode::Plan);

    app.handle_agent_event(Some(SessionEvent::Plan(PlanEvent::Submitted {
        id: "plan-1".to_string(),
        session_id: "session-a".to_string(),
        plan: submitted_plan("Original plan"),
    })));
    app.state.begin_stream();
    app.handle_agent_event(Some(SessionEvent::Plan(PlanEvent::Updated {
        id: "plan-2".to_string(),
        session_id: "session-a".to_string(),
        plan: submitted_plan("Replacement plan"),
    })));

    let document = app
        .state
        .plan
        .document()
        .expect("replacement plan should be current");

    assert_eq!(document.slug, "session-a-original-plan");
    assert_eq!(
        document.proposal.as_ref().map(|plan| plan.name.as_str()),
        Some("Replacement plan")
    );
    assert!(document.markdown.contains("Ship the structured plan."));
    assert!(
        tmp.path()
            .join(".mimir/plans/session-a-original-plan.md")
            .exists()
    );
    assert!(
        !tmp.path()
            .join(".mimir/plans/session-a-replacement-plan.md")
            .exists()
    );
    assert!(!app.state.view.is_streaming);
    assert_eq!(
        app.state.input_surface(),
        crate::state::InputSurface::PlanReview {
            plan_view_open: false,
            prompt_empty: true,
            focus: crate::state::PlanControlFocus::Actions
        }
    );
}

#[test]
fn plan_submitted_event_is_ignored_outside_plan_mode() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);

    app.handle_agent_event(Some(SessionEvent::Plan(PlanEvent::Submitted {
        id: "plan-1".to_string(),
        session_id: "session-a".to_string(),
        plan: submitted_plan("Structured plan"),
    })));

    assert!(app.state.plan.document().is_none());
    assert!(!app.state.plan.is_view_open());
    assert_eq!(app.state.view.status, "Plan ignored · not in Plan Mode");
    assert!(
        !tmp.path()
            .join(".mimir/plans/session-a-structured-plan.md")
            .exists()
    );
}

#[test]
fn plan_submitted_event_for_other_session_is_ignored() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    app.state.set_input_mode(crate::state::InputMode::Plan);

    app.handle_agent_event(Some(SessionEvent::Plan(PlanEvent::Submitted {
        id: "plan-1".to_string(),
        session_id: "session-b".to_string(),
        plan: submitted_plan("Structured plan"),
    })));

    assert!(app.state.plan.document().is_none());
    assert_eq!(app.state.view.status, "Plan ignored · session mismatch");
    assert!(
        !tmp.path()
            .join(".mimir/plans/session-a-structured-plan.md")
            .exists()
    );
}

#[test]
fn restore_plan_for_session_uses_lifecycle_plan_artifact() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    attach_noop_agent(&mut app);

    let old = app
        .plan_store
        .save_submitted("session-a", &submitted_plan("Old plan"))
        .expect("old plan should save");
    app.plan_store
        .save(
            "session-a",
            "session-a-z-restored-plan",
            "# Requirements\nSaved\n# Testing\nRun tests.",
        )
        .expect("saved plan should save");

    restore_plan_for_document(
        &mut app,
        &old,
        cersei_memory::PlanLifecycleStatus::ReviewPending,
    )
    .expect("lifecycle plan should restore");

    let document = app
        .state
        .plan
        .document()
        .expect("lifecycle plan should restore");
    assert_eq!(document.slug, "session-a-old-plan");
    assert!(document.markdown.contains("Ship the structured plan."));
    assert_registered_plan_artifact(&app, document, "old-plan");
    assert!(!app.state.plan.is_view_open());
    assert!(app.state.plan.review_is_pending());
}

#[test]
fn session_reload_surfaces_missing_plan_artifact() {
    let tmp = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    let document = PlanDocument::new(
        "session-a".to_string(),
        "missing-plan".to_string(),
        tmp.path().join("missing-plan.md"),
        None,
        "# Plan\nMissing".to_string(),
    );
    let transcript = transcript_with_plan_lifecycle(
        &document,
        cersei_memory::PlanLifecycleStatus::ReviewPending,
    );

    app.state
        .replace_history_transcript(&transcript)
        .expect("session transcript should project");
    let lifecycle = transcript
        .active_plan_lifecycle(&cersei_memory::SessionLeafTarget::Entry("plan".to_string()))
        .expect("plan lifecycle should project");
    app.restore_plan_for_session(lifecycle);

    assert!(app.state.plan.document().is_none());
    assert_eq!(app.state.view.status, "Plan unavailable · file missing");
    assert!(app.state.transcript.turns.iter().any(|turn| {
        turn.role == crate::state::TurnRole::System
            && turn.text_content().contains("Plan unavailable")
            && turn.text_content().contains("file is missing")
    }));
}

#[test]
fn restore_accepted_lifecycle_returns_to_actionable_review() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    attach_noop_agent(&mut app);

    let document = app
        .plan_store
        .save(
            "session-a",
            "session-a-accepted-plan",
            "# Requirements\nSaved\n# Testing\nRun tests.",
        )
        .expect("saved plan should save");
    let accepted = document;

    restore_plan_for_document(
        &mut app,
        &accepted,
        cersei_memory::PlanLifecycleStatus::Accepted,
    )
    .expect("accepted lifecycle should restore");

    assert!(app.state.plan.review_is_pending());
    assert_eq!(
        app.state.plan.selected_review_action(),
        Some(crate::state::PlanAction::Implement)
    );
}

#[tokio::test]
async fn restore_plan_for_session_keeps_accepted_plan_transcript_active() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    attach_noop_agent(&mut app);

    let document = app
        .plan_store
        .save(
            "session-a",
            "session-a-accepted-plan",
            "# Requirements\nSaved\n# Testing\nRun tests.",
        )
        .expect("saved plan should save");
    let accepted = document;
    let messages = vec![
        Message::user(cersei_agent::RunInput::ACCEPTED_PLAN_VISIBLE_TEXT),
        Message::assistant("Implementation work after accepting the plan."),
    ];

    app.state.replace_history(&messages);
    restore_plan_for_document(
        &mut app,
        &accepted,
        cersei_memory::PlanLifecycleStatus::Implementing,
    )
    .expect("accepted plan should restore as implementing state");

    assert!(app.session.plan_artifact().is_none());
    assert!(!app.state.plan.is_view_open());
    assert!(!app.state.plan.review_is_pending());
    assert_eq!(
        app.state.input_surface(),
        crate::state::InputSurface::Prompt
    );
    assert_eq!(
        app.state
            .transcript
            .turns
            .last()
            .map(crate::state::Turn::text_content),
        Some("Implementation work after accepting the plan.".to_string())
    );

    app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    assert!(app.state.plan.is_view_open());
    assert_eq!(app.state.view.status, "Plan view");
}

#[tokio::test]
async fn ctrl_p_reloads_current_plan_from_disk() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);

    let document = app
        .plan_store
        .save(
            "session-a",
            "session-a-restored-plan",
            "# Requirements\nOriginal",
        )
        .expect("plan should save");
    restore_plan_for_document(
        &mut app,
        &document,
        cersei_memory::PlanLifecycleStatus::ReviewPending,
    )
    .expect("saved plan should restore");
    app.plan_store
        .save(
            "session-a",
            "session-a-restored-plan",
            "# Requirements\nEdited on disk",
        )
        .expect("edited plan should save");

    app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    let document = app
        .state
        .plan
        .document()
        .expect("plan should remain loaded");
    assert!(app.state.plan.is_view_open());
    assert!(document.markdown.contains("# Requirements\nEdited on disk"));
}

#[test]
fn plan_artifact_change_reloads_current_plan_from_disk() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    attach_noop_agent(&mut app);

    let document = app
        .plan_store
        .save(
            "session-a",
            "session-a-restored-plan",
            "# Requirements\nOriginal",
        )
        .expect("plan should save");
    let path = document.path.clone();
    restore_plan_for_document(
        &mut app,
        &document,
        cersei_memory::PlanLifecycleStatus::ReviewPending,
    )
    .expect("saved plan should restore");
    let stale_document = PlanDocument::new(
        "session-a".to_string(),
        "session-a-restored-plan".to_string(),
        path.clone(),
        Some(std::time::SystemTime::UNIX_EPOCH),
        document.markdown,
    );
    app.plan_store
        .save(
            "session-a",
            "session-a-restored-plan",
            "# Requirements\nEdited on disk",
        )
        .expect("edited plan should save");
    app.state.plan.set_document(stale_document);

    let generation = app.plan_watcher.generation();
    app.handle_plan_artifact_changed(generation, &path);

    let document = app
        .state
        .plan
        .document()
        .expect("plan should remain loaded");
    assert!(document.markdown.contains("# Requirements\nEdited on disk"));
    assert!(app.state.view.dirty);
}

#[test]
fn plan_artifact_change_clears_missing_current_plan_artifact() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);

    let document = app
        .plan_store
        .save(
            "session-a",
            "session-a-restored-plan",
            "# Requirements\nOriginal",
        )
        .expect("plan should save");
    restore_plan_for_document(
        &mut app,
        &document,
        cersei_memory::PlanLifecycleStatus::ReviewPending,
    )
    .expect("saved plan should restore");
    let generation = app.plan_watcher.generation();
    let path = document.path.clone();
    std::fs::remove_file(&path).expect("plan artifact should be removable");

    app.handle_plan_artifact_changed(generation, &path);

    assert!(app.state.plan.document().is_none());
    assert!(app.state.plan.tracked_artifact().is_none());
    assert!(app.session.plan_artifact().is_none());
    assert_eq!(app.state.view.status, "Plan unavailable · file missing");
}

#[test]
fn stale_plan_artifact_change_is_ignored() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);

    let document = app
        .plan_store
        .save(
            "session-a",
            "session-a-restored-plan",
            "# Requirements\nOriginal",
        )
        .expect("plan should save");
    restore_plan_for_document(
        &mut app,
        &document,
        cersei_memory::PlanLifecycleStatus::ReviewPending,
    )
    .expect("saved plan should restore");
    app.plan_store
        .save(
            "session-a",
            "session-a-restored-plan",
            "# Requirements\nEdited on disk",
        )
        .expect("edited plan should save");

    let stale_generation = app.plan_watcher.generation().saturating_sub(1);
    app.handle_plan_artifact_changed(stale_generation, &document.path);

    let document = app
        .state
        .plan
        .document()
        .expect("plan should remain loaded");
    assert!(document.markdown.contains("# Requirements\nOriginal"));
}

#[test]
fn restore_without_lifecycle_ignores_untagged_markdown() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    let messages = vec![
        Message::user("Add configurable formatting"),
        Message::assistant("# Requirements\nPlain markdown plan"),
    ];

    app.state.replace_history(&messages);
    restore_without_plan_lifecycle(&mut app);

    assert!(app.state.plan.document().is_none());
    assert!(!app.state.plan.is_view_open());
    assert!(
        !tmp.path()
            .join(".mimir/plans/add-configurable-formatting.md")
            .exists()
    );
}

#[tokio::test]
async fn inline_plan_review_tab_cycles_actions() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.set_input_mode(crate::state::InputMode::Plan);
    app.state.plan.start_session("session-a");
    app.state.plan.review_submitted_plan(PlanDocument::new(
        "session-a".to_string(),
        "ship-feature".to_string(),
        "plan.md".into(),
        None,
        "# Requirements\nNeed it\n# Testing\nRun tests".to_string(),
    ));

    app.handle_key_events(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.plan.selected_tab(), 0);
    assert_eq!(
        app.state
            .plan
            .review_action()
            .expect("action chooser should remain open")
            .selected_index(),
        1
    );

    app.handle_key_events(KeyEvent::new(KeyCode::BackTab, KeyModifiers::SHIFT))
        .await
        .unwrap();

    assert_eq!(app.state.plan.selected_tab(), 0);
    assert_eq!(
        app.state
            .plan
            .review_action()
            .expect("action chooser should remain open")
            .selected_index(),
        0
    );
}

#[tokio::test]
async fn plan_view_tabs_keep_focus_when_action_chooser_is_open() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.set_input_mode(crate::state::InputMode::Plan);
    app.state.plan.start_session("session-a");
    app.state.plan.review_submitted_plan(PlanDocument::new(
        "session-a".to_string(),
        "ship-feature".to_string(),
        "plan.md".into(),
        None,
        "# Requirements\nNeed it\n# Testing\nRun tests".to_string(),
    ));
    app.state.plan.open_view();

    app.handle_key_events(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.plan.selected_tab(), 1);
    assert_eq!(
        app.state
            .plan
            .review_action()
            .expect("action chooser should remain open")
            .selected_index(),
        0
    );
}

#[tokio::test]
async fn plan_review_down_from_last_action_focuses_prompt() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    open_plan_review(&mut app);

    for _ in 0..PlanActionChooser::actions().len().saturating_sub(1) {
        app.handle_key_events(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE))
            .await
            .unwrap();
    }

    assert_eq!(
        app.state
            .plan
            .review_action()
            .map(PlanActionChooser::selected_index),
        Some(PlanActionChooser::actions().len().saturating_sub(1))
    );

    app.handle_key_events(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(
        app.state.plan.control_focus(),
        crate::state::PlanControlFocus::Prompt
    );

    app.handle_key_events(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(
        app.state.plan.control_focus(),
        crate::state::PlanControlFocus::Actions
    );
}

#[tokio::test]
async fn plan_review_escape_focuses_prompt_without_closing_actions() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    open_plan_review(&mut app);

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(app.state.is_plan_mode());
    assert!(app.state.plan.review_is_pending());
    assert_eq!(
        app.state.plan.control_focus(),
        crate::state::PlanControlFocus::Prompt
    );
}

#[tokio::test]
async fn plan_review_number_selects_action_without_typing() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    open_plan_review(&mut app);

    app.handle_key_events(KeyEvent::new(KeyCode::Char('2'), KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(
        app.state
            .plan
            .review_action()
            .map(PlanActionChooser::selected_index),
        Some(1)
    );
    assert_eq!(app.state.prompt.text(), "");
}

#[tokio::test]
async fn streaming_plan_view_keeps_tab_navigation_enabled() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.set_input_mode(crate::state::InputMode::Plan);
    app.state.plan.start_session("session-a");
    app.state.plan.review_submitted_plan(PlanDocument::new(
        "session-a".to_string(),
        "ship-feature".to_string(),
        "plan.md".into(),
        None,
        "# Requirements\nNeed it\n# Testing\nRun tests".to_string(),
    ));
    app.state.plan.open_view();
    app.state.view.is_streaming = true;

    app.handle_key_events(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.plan.selected_tab(), 1);
    assert_eq!(
        app.state
            .plan
            .review_action()
            .expect("action chooser should remain open")
            .selected_index(),
        0
    );

    app.state.plan.update_scroll_dimensions(20, 5);
    app.state.plan.scroll_to_top();

    app.handle_key_events(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.plan.scroll_offset(), 1);
    assert_eq!(
        app.state
            .plan
            .review_action()
            .expect("action chooser should remain open")
            .selected_index(),
        0
    );

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(app.state.plan.is_view_open());
}

#[tokio::test]
async fn plan_review_allows_prompt_editing() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    open_plan_review(&mut app);

    app.handle_key_events(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.prompt.text(), "x");
    assert!(app.state.plan.review_is_pending());
    assert_eq!(
        app.state.plan.control_focus(),
        crate::state::PlanControlFocus::Prompt
    );
}

#[tokio::test]
async fn non_empty_plan_review_enter_submits_refinement_text() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    open_plan_review(&mut app);
    app.state.insert_str("tighten the testing plan");

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(app.state.is_plan_mode());
    assert!(!app.state.plan.is_view_open());
    assert!(app.state.plan.review_is_pending());
    assert_eq!(app.state.prompt.text(), "");
    match app.events.next().await.unwrap() {
        Event::App(AppEvent::SubmitInput(prompt)) => {
            assert_eq!(prompt.text(), "tighten the testing plan");
        }
        event => panic!("expected submit app event, got {event:?}"),
    }
}

#[tokio::test]
async fn plan_review_feedback_builds_existing_artifact_refinement_request() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    let recorded = Arc::new(std::sync::Mutex::new(None));
    attach_recording_agent(&mut app, Arc::clone(&recorded));
    app.state.set_input_mode(crate::state::InputMode::Plan);
    app.handle_agent_event(Some(SessionEvent::Plan(PlanEvent::Submitted {
        id: "plan-1".to_string(),
        session_id: "session-a".to_string(),
        plan: submitted_plan("Ship feature"),
    })));
    let document = app
        .state
        .plan
        .document()
        .expect("plan event should save document")
        .clone();
    let reloaded_markdown = document
        .markdown
        .replace("Ship the structured plan.", "Reloaded plan body from disk.");
    std::fs::write(&document.path, reloaded_markdown)
        .expect("test should update saved plan artifact");
    app.state.insert_str("tighten the saved plan");

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();
    let prompt = match app.events.next().await.unwrap() {
        Event::App(AppEvent::SubmitInput(prompt)) => prompt,
        event => panic!("expected submit app event, got {event:?}"),
    };
    app.submit_prompt(prompt);
    assert!(
        app.session.is_streaming(),
        "refinement stream should start; status was {}",
        app.state.view.status
    );
    drain_until_idle(&mut app).await;
    assert!(app.state.plan.review_is_pending());
    assert_eq!(app.state.view.status, "Error");

    let recorded = recorded
        .lock()
        .expect("recorded request mutex should not be poisoned")
        .take()
        .unwrap_or_else(|| {
            panic!(
                "provider should capture request; status was {}; transcript={:?}",
                app.state.view.status, app.state.transcript.turns
            )
        });
    assert!(recorded.system.contains("## SAVED-PLAN REFINEMENT"));
    assert!(recorded.system.contains("Reloaded plan body from disk."));
    assert!(
        recorded
            .system
            .contains("feedback on the current saved plan")
    );
    assert!(recorded.system.contains("include_anchors=true"));
    assert!(
        recorded
            .system
            .contains(&document.path.display().to_string())
    );
    assert!(
        recorded
            .tool_names
            .iter()
            .any(|name| name == cersei_tools::tool_names::EDIT_FILE)
    );
    assert_eq!(
        recorded.submit_schema,
        Some(cersei_tools::submit::existing_plan_submit_schema())
    );
}

#[test]
fn no_new_plan_completion_restores_existing_review_chooser() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.set_input_mode(crate::state::InputMode::Plan);
    app.state.plan.start_session("session-a");
    app.state.plan.review_submitted_plan(PlanDocument::new(
        "session-a".to_string(),
        "ship-feature".to_string(),
        "plan.md".into(),
        None,
        "# Requirements\nNeed it\n# Testing\nRun tests".to_string(),
    ));
    app.state
        .plan
        .review_action_mut()
        .expect("review action should exist")
        .select_index(1);
    app.state.plan.mark_submit_pending();

    app.handle_assistant_completion();

    assert!(app.state.plan.review_is_pending());
    assert_eq!(
        app.state.plan.selected_review_action(),
        Some(crate::state::PlanAction::SaveAndStop)
    );
    assert_eq!(
        app.state.input_surface(),
        crate::state::InputSurface::PlanReview {
            plan_view_open: false,
            prompt_empty: true,
            focus: crate::state::PlanControlFocus::Actions,
        }
    );
    assert_eq!(app.state.view.status, "Plan review");
}

#[tokio::test]
async fn slash_plan_feedback_preserves_review_refinement_state() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let recorded = Arc::new(std::sync::Mutex::new(None));
    attach_recording_agent(&mut app, Arc::clone(&recorded));
    open_plan_review(&mut app);
    app.state
        .plan
        .review_action_mut()
        .expect("review action should exist")
        .select_index(1);

    app.submit_prompt(prompt_submission("/plan tighten the saved plan"));
    assert!(
        app.session.is_streaming(),
        "slash refinement stream should start"
    );
    drain_until_idle(&mut app).await;

    assert!(
        recorded
            .lock()
            .expect("recorded request mutex should not be poisoned")
            .is_some()
    );
    assert!(app.state.plan.review_is_pending());
    assert_eq!(
        app.state.plan.selected_review_action(),
        Some(crate::state::PlanAction::SaveAndStop)
    );
    assert_eq!(app.state.view.status, "Error");
}

#[tokio::test]
async fn empty_plan_review_prompt_enter_activates_selected_action() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    app.state.set_input_mode(crate::state::InputMode::Plan);
    app.handle_agent_event(Some(SessionEvent::Plan(PlanEvent::Submitted {
        id: "plan-1".to_string(),
        session_id: "session-a".to_string(),
        plan: submitted_plan("Ship feature"),
    })));

    app.handle_key_events(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(
        app.state.plan.control_focus(),
        crate::state::PlanControlFocus::Prompt
    );
    assert_eq!(app.state.prompt.text(), "");

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Chat);
    assert!(!app.state.plan.review_is_pending());
    assert_eq!(
        app.state.input_surface(),
        crate::state::InputSurface::Prompt
    );
    assert!(
        tmp.path()
            .join(".mimir/plans/session-a-ship-feature.md")
            .exists()
    );
    assert!(app.state.view.status.starts_with("Plan saved · "));
}

#[tokio::test]
async fn full_plan_review_typing_focuses_and_edits_prompt() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    open_plan_review(&mut app);

    app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Char('b'), KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(app.state.is_plan_mode());
    assert!(app.state.plan.is_view_open());
    assert!(app.state.plan.review_is_pending());
    assert_eq!(app.state.prompt.text(), "b");
    assert_eq!(
        app.state.plan.control_focus(),
        crate::state::PlanControlFocus::Prompt
    );
}

#[tokio::test]
async fn bare_enter_without_agent_keeps_plan_review_pending() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    open_plan_review(&mut app);

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Plan);
    assert!(app.state.plan.review_is_pending());
    assert!(app.state.plan.document().is_some());
    assert_eq!(app.state.view.status, "No agent attached");
}

#[tokio::test]
async fn realtime_follow_up_during_plan_implementation_keeps_plan_intent() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent(&mut app);
    let session_id = app.session_config.id.clone();
    app.state.plan.start_session(&session_id);
    assert!(app.state.plan.set_document(PlanDocument::new(
        session_id,
        "ship-feature".to_string(),
        "plan.md".into(),
        None,
        "# Requirements\nNeed it\n# Delivery Plan\n1. [*] Ship it".to_string(),
    )));
    set_plan_lifecycle(&mut app, cersei_memory::PlanLifecycleStatus::Implementing);
    app.set_input_mode(crate::state::InputMode::Chat);

    app.enqueue_realtime_follow_up(prompt_submission("tighten scope"));
    assert_eq!(
        app.state
            .transcript
            .optimistic_user_turns()
            .last()
            .map(crate::state::OptimisticUserTurn::text_content),
        Some("tighten scope".to_string())
    );
    assert!(app.state.transcript.turns.is_empty());
    assert!(app.state.view.dirty);

    let follow_up = app
        .session
        .pending_follow_up()
        .expect("follow-up should be queued");
    assert_eq!(follow_up.input().visible_text(), "tighten scope");
    assert_eq!(
        follow_up.input().prompt_intent(),
        cersei_agent::PromptIntent::RealtimeFollowUp
    );
    match follow_up.input().task_intent() {
        cersei_agent::TaskIntent::PlanImplement { artifact, context } => {
            assert_eq!(artifact.slug, "ship-feature");
            assert_eq!(context, &cersei_agent::AcceptedPlanContext::CurrentSession);
        }
        other => panic!("expected plan implementation intent, got {other:?}"),
    }
}

#[tokio::test]
async fn realtime_follow_up_waits_for_persistence_before_starting() {
    let memory = cersei_memory::InMemorySessionStore::new();
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent_with_memory(&mut app, memory);

    app.enqueue_realtime_follow_up(prompt_submission("continue"));
    assert_eq!(app.session.pending_follow_up_count(), 1);

    app.start_next_follow_up_if_idle();

    assert_eq!(app.session.pending_follow_up_count(), 1);
    assert!(!app.session.is_streaming());

    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("persistence event should arrive")
        .expect("event channel should stay open");
    app.handle_event(event).await.unwrap();

    assert_eq!(app.session.pending_follow_up_count(), 0);
    assert!(app.state.transcript.optimistic_user_turns().is_empty());
    assert_eq!(
        app.state
            .transcript
            .turns
            .last()
            .map(crate::state::Turn::text_content),
        Some("continue".to_string())
    );
    assert!(app.session.is_streaming());
    assert!(app.state.view.is_streaming);
}

#[tokio::test]
async fn explicit_follow_up_runs_before_pending_subagent_completions() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent(&mut app);
    let command_id = "prompt-user-first".to_string();
    let input = cersei_agent::RunInput::continue_task("use the corrected scope")
        .with_prompt_command_id(command_id.clone());
    app.session.push_follow_up(QueuedFollowUp::new(
        app.session_config.id.clone(),
        command_id.clone(),
        input,
    ));
    assert!(app.session.mark_follow_up_persisted(&command_id).is_some());
    app.subagents
        .insert_snapshot_for_test(completed_subagent_snapshot(
            "agent-later",
            "Background findings",
        ));
    app.handle_subagent_completed(&app.session_config.id.clone(), "agent-later");

    app.start_next_follow_up_if_idle();

    assert_eq!(app.session.last_prompt(), Some("use the corrected scope"));
    assert_eq!(app.pending_subagent_completions.len(), 1);
    assert!(app.session.is_streaming());
}

#[tokio::test]
async fn simultaneous_subagent_completions_leave_overflow_for_the_next_follow_up() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let captured = Arc::new(std::sync::Mutex::new(None));
    attach_recording_agent(&mut app, Arc::clone(&captured));
    for (id, description) in [
        ("agent-one", "Find auth files"),
        ("agent-two", "Trace auth callers"),
        ("agent-three", "Inspect auth tests"),
        ("agent-four", "Map auth state"),
        ("agent-five", "Check auth config"),
        ("agent-six", "Review auth docs"),
    ] {
        app.subagents
            .insert_snapshot_for_test(completed_subagent_snapshot(id, description));
        app.handle_subagent_completed(&app.session_config.id.clone(), id);
    }

    assert_eq!(app.pending_subagent_completions.len(), 6);
    app.start_next_follow_up_if_idle();
    assert_eq!(app.pending_subagent_completions.len(), 2);
    while app.session.next_event().await.is_some() {}

    let request = captured
        .lock()
        .expect("recorded request mutex should not be poisoned")
        .take()
        .expect("completion follow-up should reach the provider");
    let display_text = request
        .messages
        .iter()
        .map(Message::display_text)
        .collect::<Vec<_>>()
        .join("\n");
    let model_text = request
        .messages
        .iter()
        .map(Message::model_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(display_text.is_empty(), "{display_text:?}");
    assert_eq!(
        model_text.matches("<subagent_completion>").count(),
        crate::subagents::runs::COMPLETION_FOLLOW_UP_MAX_ITEMS
    );
    assert!(model_text.contains("agent-one"));
    assert!(model_text.contains("agent-four"));
    assert!(!model_text.contains("agent-five"));
    assert!(model_text.contains("continue the current task"));
    assert!(!model_text.contains("[SUBAGENT_COMPLETION]"));
    let completion_notices = app
        .state
        .transcript
        .turns
        .iter()
        .filter(|turn| {
            turn.role == crate::state::TurnRole::System
                && turn.text_content().contains(" completed:")
        })
        .count();
    assert_eq!(completion_notices, 6);
    assert!(
        app.state
            .transcript
            .turns
            .iter()
            .all(|turn| turn.role != crate::state::TurnRole::User)
    );

    let mut restored = App::new_with_events(EventHandler::new_for_test());
    restored.state.replace_history(&request.messages);
    assert!(
        restored
            .state
            .transcript
            .turns
            .iter()
            .all(|turn| turn.role != crate::state::TurnRole::User)
    );
}

#[test]
fn foreground_agent_inline_progress_matches_actual_widget_visibility() {
    for (widget_mode, terminal_height, overlay_open, detailed) in [
        (crate::config::AgentWidgetMode::All, 24, false, false),
        (crate::config::AgentWidgetMode::Background, 24, false, true),
        (crate::config::AgentWidgetMode::Off, 24, false, true),
        (crate::config::AgentWidgetMode::All, 11, false, true),
        (crate::config::AgentWidgetMode::All, 24, true, true),
    ] {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.session_config.subagents.widget_mode = widget_mode;
        app.state.view.root_area = Some(ratatui::layout::Rect::new(0, 0, 100, terminal_height));
        if overlay_open {
            app.open_command_menu();
        }
        app.state
            .start_tool(crate::state::ToolStartedUpdate::from_arguments(
                "parent-agent-call",
                "agent",
                &serde_json::json!({
                    "agent": "explore",
                    "task": "Inspect auth",
                    "description": "Find auth files"
                }),
                ToolPresentation::new(ToolDisplayKind::Agent),
            ));
        let mut snapshot = completed_subagent_snapshot("foreground-agent", "Find auth files");
        snapshot.status = crate::subagents::runs::SubagentStatus::Running;
        snapshot.background = false;
        snapshot.turns = 4;
        snapshot.tool_uses = 3;
        snapshot.activity = "searching".to_string();
        snapshot.parent_tool_call_id = Some("parent-agent-call".to_string());
        app.subagents.insert_snapshot_for_test(snapshot);

        app.tick();

        let tool = app
            .state
            .transcript
            .progressing_parts()
            .iter()
            .find_map(|part| match part {
                crate::state::TurnPart::Tool(tool) => Some(tool),
                _ => None,
            })
            .expect("foreground Agent tool should remain inline");
        let output = tool
            .output_full()
            .expect("live Agent progress should render");
        assert!(output.contains("searching…"));
        assert_eq!(output.contains("↻4≤30"), detailed);
        assert_eq!(output.contains("3 tool uses"), detailed);
    }
}

#[tokio::test]
async fn background_completion_never_interrupts_the_active_parent_turn() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_pending_agent_with_memory(&mut app, cersei_memory::InMemorySessionStore::new());
    app.start_agent_input(cersei_agent::RunInput::new("keep working"));
    assert!(app.session.is_streaming());

    app.subagents
        .insert_snapshot_for_test(completed_subagent_snapshot("agent-later", "Read module"));
    app.handle_subagent_completed(&app.session_config.id.clone(), "agent-later");
    app.start_next_follow_up_if_idle();

    assert!(app.session.is_streaming());
    assert_eq!(app.pending_subagent_completions.len(), 1);
    app.session.cancel();
    let _ = tokio::time::timeout(Duration::from_secs(1), async {
        while app.session.next_event().await.is_some() {}
    })
    .await;
}

#[tokio::test]
async fn terminal_result_claim_suppresses_the_redundant_automatic_turn() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent(&mut app);
    app.subagents
        .insert_snapshot_for_test(completed_subagent_snapshot(
            "agent-consumed",
            "Consumed result",
        ));
    app.handle_subagent_completed(&app.session_config.id.clone(), "agent-consumed");

    assert_eq!(app.pending_subagent_completions.len(), 1);
    assert!(app.subagents.claim_completion("agent-consumed"));
    app.start_next_follow_up_if_idle();

    assert!(app.pending_subagent_completions.is_empty());
    assert!(!app.session.is_streaming());
}

#[tokio::test]
async fn failed_session_resume_retries_a_deferred_subagent_follow_up() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent(&mut app);
    let request_id = 41;
    let target_session_id = "unavailable-session".to_string();
    app.pending_session_resume = Some(PendingSessionResume {
        request_id,
        target_session_id: target_session_id.clone(),
    });
    app.subagents
        .insert_snapshot_for_test(completed_subagent_snapshot(
            "agent-during-resume",
            "Inspect resume",
        ));
    app.handle_subagent_completed(&app.session_config.id.clone(), "agent-during-resume");
    app.start_next_follow_up_if_idle();
    assert!(!app.session.is_streaming());

    app.handle_session_resumed(
        request_id,
        &cersei_types::SessionInfo {
            id: target_session_id,
            path: None,
            cwd: Some(app.session_config.cwd.clone()),
            created_at: chrono::Utc::now(),
            updated_at: chrono::Utc::now(),
            title: "Unavailable".to_string(),
            message_count: 0,
            model: None,
        },
        Err("session unavailable".to_string()),
    )
    .unwrap();

    assert!(app.pending_subagent_completions.is_empty());
    assert!(app.session.is_streaming());
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "single chronological integration scenario verifies cancellation, persistence, tree shape, restoration, and rendering"
)]
async fn realtime_follow_up_persists_one_chronological_visible_turn() {
    let memory = cersei_memory::InMemorySessionStore::new();
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_pending_agent_with_memory(&mut app, memory.clone());

    app.submit_prompt(prompt_submission("long task"));
    assert!(app.session.is_streaming());
    app.state.apply_stream_event(&StreamEvent::TextDelta {
        index: 0,
        text: "partial answer".to_string(),
    });
    app.state.view.stream_started_at = Instant::now().checked_sub(Duration::from_secs(121));

    app.enqueue_realtime_follow_up(prompt_submission("steer this"));

    assert!(app.session.is_cancelling_stream());
    assert!(app.state.view.is_cancelling_stream());
    assert_eq!(
        app.state
            .transcript
            .optimistic_user_turns()
            .last()
            .map(crate::state::OptimisticUserTurn::text_content),
        Some("steer this".to_string())
    );

    let deadline = Instant::now() + Duration::from_secs(1);
    loop {
        assert!(
            Instant::now() < deadline,
            "live steering should gracefully cancel the active turn"
        );
        let event = tokio::time::timeout(Duration::from_millis(100), app.session.next_event())
            .await
            .expect("cancelled active turn should keep emitting")
            .expect("cancelled active turn should emit completion");
        match &event {
            SessionEvent::Run(RunEvent::Complete(output)) => {
                assert_eq!(output.stop_reason, StopReason::Cancelled);
                app.handle_agent_event(Some(event));
                break;
            }
            SessionEvent::Run(RunEvent::Error(message)) => {
                panic!("live steering must not surface a cancelled run as an error: {message}");
            }
            _ => app.handle_agent_event(Some(event)),
        }
    }

    assert!(
        app.state
            .transcript
            .turns
            .iter()
            .all(|turn| !turn.text_content().contains("Error: Cancelled"))
    );
    let steered_turn = app
        .state
        .transcript
        .turns
        .iter()
        .find(|turn| turn.text_content().contains("partial answer"))
        .expect("cancelled steered turn should keep visible partial progress");
    assert!(
        !steered_turn
            .parts
            .iter()
            .any(|part| matches!(part, crate::state::TurnPart::WorkDuration(_)))
    );
    assert_eq!(
        app.state
            .transcript
            .optimistic_user_turns()
            .last()
            .map(crate::state::OptimisticUserTurn::text_content),
        Some("steer this".to_string())
    );

    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("follow-up persistence event should arrive")
        .expect("event channel should stay open");
    app.handle_event(event).await.unwrap();

    assert!(app.state.transcript.optimistic_user_turns().is_empty());
    assert_eq!(
        app.state
            .transcript
            .turns
            .last()
            .map(crate::state::Turn::text_content),
        Some("steer this".to_string())
    );
    assert!(app.session.is_streaming());
    assert!(app.state.view.is_streaming);

    let session_id = app.session_config.id.clone();
    let deadline = Instant::now() + Duration::from_secs(1);
    let transcript = loop {
        assert!(
            Instant::now() < deadline,
            "follow-up user message should reach session persistence"
        );
        let transcript = memory
            .load_transcript(&session_id)
            .expect("persisted transcript should load");
        if transcript
            .entries
            .iter()
            .filter_map(cersei_memory::SessionEntry::message)
            .any(|message| message.display_text() == "steer this")
        {
            break transcript;
        }
        tokio::task::yield_now().await;
    };
    let active_leaf = cersei_memory::SessionLeafTarget::from_entry_id(transcript.default_leaf_id());
    let projection = memory
        .project_session(&session_id, active_leaf.clone())
        .await
        .expect("persisted follow-up should project");
    let tree = memory
        .tree_snapshot(&session_id, active_leaf)
        .await
        .expect("persisted follow-up should produce a tree");

    let follow_up_rows = tree
        .rows
        .iter()
        .filter(|row| row.prompt_text.as_deref() == Some("steer this"))
        .collect::<Vec<_>>();
    assert_eq!(follow_up_rows.len(), 1);
    let follow_up_row = follow_up_rows[0];
    let root_row = tree
        .rows
        .iter()
        .find(|row| row.prompt_text.as_deref() == Some("long task"))
        .expect("prior prompt should remain in the tree");
    assert_eq!(
        tree.rows
            .iter()
            .filter(|row| row.parent_id.is_none())
            .count(),
        1,
        "no synthetic root should appear"
    );
    assert!(
        tree.rows
            .iter()
            .all(|row| row.kind != cersei_memory::SessionTreeRowKind::BranchSummary),
        "live steering should not create a branch summary"
    );
    assert_eq!(root_row.parent_id, None);
    let follow_up_index = tree
        .rows
        .iter()
        .position(|row| row.entry_id == follow_up_row.entry_id)
        .unwrap();
    let parent_index = tree
        .rows
        .iter()
        .position(|row| Some(row.entry_id.as_str()) == follow_up_row.parent_id.as_deref())
        .expect("follow-up should retain its chronological parent");
    assert!(parent_index < follow_up_index);
    assert!(follow_up_row.on_active_path);
    let selected_row = tree
        .rows
        .iter()
        .find(|row| Some(row.entry_id.as_str()) == tree.selected_entry_id.as_deref())
        .expect("selected active row should exist");
    assert!(selected_row.is_active_leaf);
    let selected_index = tree
        .rows
        .iter()
        .position(|row| row.entry_id == selected_row.entry_id)
        .expect("selected active row should be ordered");
    assert!(follow_up_index <= selected_index);

    let mut restored = App::new_with_events(EventHandler::new_for_test());
    restored.session_config.id.clone_from(&session_id);
    restored.state.replace_history_projection(&projection);
    let visible_turns = restored
        .state
        .transcript
        .turns
        .iter()
        .map(crate::state::Turn::text_content)
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>();
    assert_eq!(visible_turns.first().map(String::as_str), Some("long task"));
    assert_eq!(visible_turns.last().map(String::as_str), Some("steer this"));
    assert_eq!(
        visible_turns
            .iter()
            .filter(|text| text.as_str() == "steer this")
            .count(),
        1
    );

    let area = ratatui::layout::Rect::new(0, 0, 80, 20);
    let mut buffer = ratatui::buffer::Buffer::empty(area);
    ratatui::widgets::Widget::render(&restored, area, &mut buffer);
    let mut rendered = String::new();
    for row in area.top()..area.bottom() {
        for column in area.left()..area.right() {
            rendered.push_str(buffer[(column, row)].symbol());
        }
    }
    assert_eq!(rendered.matches("steer this").count(), 1);
    assert!(rendered.contains("long task"));
    assert!(!rendered.contains("<real_time_follow_up>"));
}

#[tokio::test]
async fn late_follow_up_persistence_waits_during_session_resume() {
    let memory = cersei_memory::InMemorySessionStore::new();
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent_with_memory(&mut app, memory);

    app.enqueue_realtime_follow_up(prompt_submission("continue"));
    app.pending_session_resume = Some(PendingSessionResume {
        request_id: 1,
        target_session_id: "next-session".to_string(),
    });

    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("persistence event should arrive")
        .expect("event channel should stay open");
    app.handle_event(event).await.unwrap();

    assert_eq!(app.session.pending_follow_up_count(), 1);
    assert!(
        app.session
            .pending_follow_up()
            .is_some_and(QueuedFollowUp::persisted)
    );
    assert_eq!(
        app.state
            .transcript
            .optimistic_user_turns()
            .last()
            .map(crate::state::OptimisticUserTurn::text_content),
        Some("continue".to_string())
    );
    assert!(!app.session.is_streaming());
    assert!(!app.state.view.is_streaming);

    app.pending_session_resume = None;
    app.start_next_follow_up_if_idle();

    assert_eq!(app.session.pending_follow_up_count(), 0);
    assert!(app.state.transcript.optimistic_user_turns().is_empty());
    assert_eq!(
        app.state
            .transcript
            .turns
            .last()
            .map(crate::state::Turn::text_content),
        Some("continue".to_string())
    );
    assert!(app.session.is_streaming());
}

#[test]
fn restore_pending_realtime_follow_up_from_lifecycle() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let session_id = app.session_config.id.clone();
    app.state.plan.start_session(&session_id);
    assert!(app.state.plan.set_document(PlanDocument::new(
        session_id,
        "ship-feature".to_string(),
        "plan.md".into(),
        None,
        "# Requirements\nNeed it\n# Delivery Plan\n1. [*] Ship it".to_string(),
    )));
    set_plan_lifecycle(&mut app, cersei_memory::PlanLifecycleStatus::Implementing);

    let artifact = cersei_agent::PlanArtifactRef::new(
        "ship-feature",
        "plan.md",
        "ship-feature",
        "Ship Feature",
    );
    let reference = cersei_agent::RunReference::new(
        "@src/lib.rs:2-4",
        "src/lib.rs",
        cersei_agent::RunReferenceKind::File,
    )
    .with_line_range(cersei_agent::LineRange::new(2, 4));
    let skill = cersei_agent::RunSkill::new(
        "@deploy",
        "deploy",
        Some(PathBuf::from("/skills/deploy/SKILL.md")),
    );
    let input = cersei_agent::RunInput::plan_implementation_artifact(
        "tighten scope",
        "# stale markdown should be replaced from active plan",
        cersei_agent::AcceptedPlanContext::CurrentSession,
        artifact,
    )
    .with_reference(reference.clone())
    .with_skill(skill.clone())
    .with_image(cersei_agent::RunImage::new(
        "[Image #1]",
        test_image_source("abc123"),
    ))
    .realtime_follow_up()
    .with_prompt_command_id("prompt-1");
    let transcript = cersei_memory::SessionTranscript {
        header: None,
        entries: vec![
            cersei_memory::SessionEntry::new_message(
                "root".to_string(),
                None,
                "2026-06-24T12:00:00.000Z".to_string(),
                Message::user("root"),
            ),
            cersei_memory::SessionEntry::new_prompt_command(
                "prompt-entry".to_string(),
                Some("root".to_string()),
                "2026-06-24T12:00:01.000Z".to_string(),
                input.prompt_command("prompt-1", cersei_memory::PromptCommandStatus::Queued),
            ),
        ],
        path: None,
    };

    let commands = transcript
        .pending_prompt_commands(&cersei_memory::SessionLeafTarget::Entry(
            "prompt-entry".to_string(),
        ))
        .expect("queued follow-up should restore");
    app.restore_pending_follow_ups(&commands);

    let restored = app
        .session
        .pending_follow_up()
        .expect("follow-up should be queued")
        .input()
        .clone();
    assert_eq!(restored.visible_text(), "tighten scope");
    assert_eq!(restored.prompt_command_id(), Some("prompt-1"));
    assert_eq!(
        restored.prompt_intent(),
        cersei_agent::PromptIntent::RealtimeFollowUp
    );
    assert_eq!(restored.references(), &[reference]);
    assert_eq!(restored.skills(), &[skill]);

    assert_eq!(restored.images().len(), 1);
    assert_eq!(restored.images()[0].placeholder(), "[Image #1]");
    assert_eq!(restored.images()[0].source(), &test_image_source("abc123"));
    assert!(matches!(
        restored.task_intent(),
        cersei_agent::TaskIntent::PlanImplement { .. }
    ));
}

#[tokio::test]
async fn cancelling_pending_follow_up_persists_cancelled_lifecycle() {
    let memory = cersei_memory::InMemorySessionStore::new();
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent_with_memory(&mut app, memory.clone());
    let session_id = app.session_config.id.clone();

    app.state.begin_stream();

    app.enqueue_realtime_follow_up(prompt_submission("ignore this"));
    assert_eq!(app.session.pending_follow_up_count(), 1);
    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("persistence event should arrive")
        .expect("event channel should stay open");
    app.handle_event(event).await.unwrap();
    assert!(
        app.session
            .pending_follow_up()
            .is_some_and(QueuedFollowUp::persisted)
    );

    app.cancel_pending_follow_ups().await;
    assert!(app.state.transcript.optimistic_user_turns().is_empty());

    let transcript = memory
        .load_transcript(&session_id)
        .expect("transcript should load");
    let pending = transcript
        .pending_prompt_commands(&cersei_memory::SessionLeafTarget::Default)
        .expect("pending command reducer should run");
    assert!(pending.is_empty());
    assert_eq!(app.session.pending_follow_up_count(), 0);
}

#[tokio::test]
async fn cancelling_unpersisted_follow_up_cancels_after_late_persistence() {
    let memory = cersei_memory::InMemorySessionStore::new();
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent_with_memory(&mut app, memory.clone());
    let session_id = app.session_config.id.clone();

    app.enqueue_realtime_follow_up(prompt_submission("ignore this"));
    app.cancel_pending_follow_ups().await;
    assert!(app.state.transcript.optimistic_user_turns().is_empty());

    assert_eq!(app.session.pending_follow_up_count(), 0);
    assert_eq!(app.session.late_cancelled_follow_up_count(), 1);

    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("persistence event should arrive")
        .expect("event channel should stay open");
    app.handle_event(event).await.unwrap();

    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("cancellation event should arrive")
        .expect("event channel should stay open");
    app.handle_event(event).await.unwrap();

    let transcript = memory
        .load_transcript(&session_id)
        .expect("transcript should load");
    let pending = transcript
        .pending_prompt_commands(&cersei_memory::SessionLeafTarget::Default)
        .expect("pending command reducer should run");
    assert!(pending.is_empty());
    assert_eq!(app.session.pending_follow_up_count(), 0);
    assert_eq!(app.session.late_cancelled_follow_up_count(), 0);
}

#[tokio::test]
async fn late_follow_up_cancel_survives_pending_queue_restore() {
    let memory = cersei_memory::InMemorySessionStore::new();
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent_with_memory(&mut app, memory.clone());
    let session_id = app.session_config.id.clone();

    app.enqueue_realtime_follow_up(prompt_submission("ignore this"));
    app.cancel_pending_follow_ups().await;

    assert_eq!(app.session.pending_follow_up_count(), 0);
    assert_eq!(app.session.late_cancelled_follow_up_count(), 1);

    let replacement_transcript = memory
        .load_transcript("replacement")
        .expect("empty replacement transcript should load");
    let commands = replacement_transcript
        .pending_prompt_commands(&cersei_memory::SessionLeafTarget::Default)
        .expect("queue restore should replace active pending follow-ups");
    app.restore_pending_follow_ups(&commands);

    assert_eq!(app.session.pending_follow_up_count(), 0);
    assert_eq!(app.session.late_cancelled_follow_up_count(), 1);

    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("persistence event should arrive")
        .expect("event channel should stay open");
    app.handle_event(event).await.unwrap();

    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("cancellation event should arrive")
        .expect("event channel should stay open");
    app.handle_event(event).await.unwrap();

    let transcript = memory
        .load_transcript(&session_id)
        .expect("transcript should load");
    let pending = transcript
        .pending_prompt_commands(&cersei_memory::SessionLeafTarget::Default)
        .expect("pending command reducer should run");
    assert!(pending.is_empty());
    assert_eq!(app.session.pending_follow_up_count(), 0);
    assert_eq!(app.session.late_cancelled_follow_up_count(), 0);
}

#[tokio::test]
async fn resume_restores_active_history_and_pending_follow_up_after_cancel() {
    let memory = cersei_memory::InMemorySessionStore::new();
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent_with_memory(&mut app, memory.clone());
    let session_id = app.session_config.id.clone();

    app.session
        .append_message(Message::user("active root"))
        .await
        .expect("active user message should persist");
    app.session
        .append_message(Message::assistant("partial answer before cancel"))
        .await
        .expect("active assistant message should persist");
    app.state.replace_history(&[
        Message::user("active root"),
        Message::assistant("partial answer before cancel"),
    ]);
    app.state.begin_stream();
    app.handle_app_event(AppEvent::Cancel).await.unwrap();
    app.handle_agent_event(Some(SessionEvent::Run(RunEvent::Complete(
        cancelled_output(),
    ))));
    app.enqueue_realtime_follow_up(prompt_submission("resume follow-up"));

    app.pending_session_resume = Some(PendingSessionResume {
        request_id: 1,
        target_session_id: "resumed-session".to_string(),
    });

    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("persistence event should arrive")
        .expect("event channel should stay open");
    app.handle_event(event).await.unwrap();
    assert_eq!(app.session.pending_follow_up_count(), 1);

    let transcript = memory
        .load_transcript(&session_id)
        .expect("transcript should load");
    assert_eq!(
        transcript
            .pending_prompt_commands(&cersei_memory::SessionLeafTarget::Default)
            .expect("pending command reducer should run")
            .len(),
        1
    );

    let mut resumed = App::new_with_events(EventHandler::new_for_test());
    resumed.session_config.id.clone_from(&session_id);
    resumed.state.plan.start_session(&session_id);
    resumed
        .state
        .replace_history_transcript(&transcript)
        .expect("transcript should project");
    let commands = transcript
        .pending_prompt_commands(&cersei_memory::SessionLeafTarget::Default)
        .expect("queued follow-up should restore");
    resumed.restore_pending_follow_ups(&commands);
    attach_noop_agent_with_memory(&mut resumed, memory);

    assert_eq!(resumed.session.pending_follow_up_count(), 1);
    assert_eq!(
        resumed
            .state
            .transcript
            .turns
            .first()
            .map(crate::state::Turn::text_content),
        Some("active root".to_string())
    );
    assert_eq!(
        resumed
            .session
            .pending_follow_up()
            .map(|follow_up| follow_up.input().visible_text()),
        Some("resume follow-up")
    );

    resumed.start_next_follow_up_if_idle();

    assert_eq!(resumed.session.pending_follow_up_count(), 0);
    assert!(resumed.session.is_streaming());
    assert_eq!(
        resumed
            .state
            .transcript
            .turns
            .last()
            .map(crate::state::Turn::text_content),
        Some("resume follow-up".to_string())
    );
}

#[tokio::test]
async fn completed_plan_implementation_clears_active_plan_lifecycle() {
    let memory = cersei_memory::InMemorySessionStore::new();
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent_with_memory(&mut app, memory.clone());
    let session_id = app.session_config.id.clone();
    app.state.plan.start_session(&session_id);
    assert!(app.state.plan.set_document(PlanDocument::new(
        session_id.clone(),
        "ship-feature".to_string(),
        "plan.md".into(),
        None,
        "# Requirements\nNeed it\n# Delivery Plan\n1. [*] Ship it".to_string(),
    )));
    set_plan_lifecycle(&mut app, cersei_memory::PlanLifecycleStatus::Implementing);
    app.state.begin_stream();

    app.handle_agent_event(Some(SessionEvent::Run(RunEvent::Complete(Box::new(
        empty_agent_output(),
    )))));

    let transcript = memory
        .load_transcript(&session_id)
        .expect("transcript should load");
    assert!(
        transcript
            .active_plan_lifecycle(&cersei_memory::SessionLeafTarget::Default)
            .expect("active plan lookup should succeed")
            .is_none()
    );
    assert!(app.state.plan.is_idle());
    assert!(app.state.plan.document().is_none());
    assert!(app.session.plan_artifact().is_none());
}

#[tokio::test]
async fn failed_implementing_lifecycle_save_keeps_plan_actionable() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    attach_noop_agent_with_memory(
        &mut app,
        LifecycleStatusFailMemory::new(cersei_memory::PlanLifecycleStatus::Implementing),
    );
    app.state.set_input_mode(crate::state::InputMode::Plan);
    app.handle_agent_event(Some(SessionEvent::Plan(PlanEvent::Submitted {
        id: "plan-1".to_string(),
        session_id: "session-a".to_string(),
        plan: submitted_plan("Ship feature"),
    })));

    app.implement_current_plan().await;

    assert_eq!(app.state.view.status, "Plan lifecycle save failed");
    assert_eq!(app.state.input_mode(), crate::state::InputMode::Plan);
    assert!(!app.state.plan.is_implementing());
    assert!(app.state.plan.review_is_pending());
    assert_eq!(
        app.state.plan.selected_review_action(),
        Some(crate::state::PlanAction::Implement)
    );
}

#[tokio::test]
async fn failed_completed_lifecycle_save_keeps_plan_implementing() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    attach_noop_agent_with_memory(
        &mut app,
        LifecycleStatusFailMemory::new(cersei_memory::PlanLifecycleStatus::Completed),
    );
    let session_id = app.session_config.id.clone();
    app.state.plan.start_session(&session_id);
    assert!(app.state.plan.set_document(PlanDocument::new(
        session_id,
        "ship-feature".to_string(),
        "plan.md".into(),
        None,
        "# Requirements\nNeed it\n# Delivery Plan\n1. [*] Ship it".to_string(),
    )));
    set_plan_lifecycle(&mut app, cersei_memory::PlanLifecycleStatus::Implementing);

    app.complete_implementing_plan().await;

    assert_eq!(app.state.view.status, "Plan lifecycle save failed");
    assert!(app.state.plan.is_implementing());
    assert!(app.state.plan.document().is_some());
}

#[tokio::test]
async fn saved_stopped_plan_refinement_reuses_active_artifact() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    attach_noop_agent(&mut app);
    let original = app
        .plan_store
        .save("session-a", "session-a-saved-plan", "# Requirements\nOld")
        .expect("saved plan should write");
    app.state.plan.start_session("session-a");
    assert!(app.state.plan.set_document(original.clone()));
    app.set_input_mode(crate::state::InputMode::Plan);
    app.state.plan.begin_planning();

    app.handle_agent_event(Some(SessionEvent::Plan(PlanEvent::Submitted {
        id: "plan-2".to_string(),
        session_id: "session-a".to_string(),
        plan: submitted_plan("Renamed plan"),
    })));

    let updated = app
        .state
        .plan
        .document()
        .expect("refined plan should remain active");
    assert_eq!(updated.path, original.path);
    assert_eq!(updated.slug, original.slug);
    assert!(updated.markdown.contains("Ship the structured plan."));
}

#[tokio::test]
async fn save_plan_and_stop_saves_without_implementing() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    app.state.set_input_mode(crate::state::InputMode::Plan);
    app.handle_agent_event(Some(SessionEvent::Plan(PlanEvent::Submitted {
        id: "plan-1".to_string(),
        session_id: "session-a".to_string(),
        plan: submitted_plan("Ship feature"),
    })));

    app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
        .await
        .unwrap();
    assert!(app.state.plan.is_view_open());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('2'), KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Chat);
    assert!(!app.state.plan.is_view_open());
    assert!(!app.state.plan.review_is_pending());
    assert!(app.state.plan.is_idle());
    assert!(app.state.plan.document().is_some());
    assert_eq!(
        app.state.input_surface(),
        crate::state::InputSurface::Prompt
    );
    assert!(
        tmp.path()
            .join(".mimir/plans/session-a-ship-feature.md")
            .exists()
    );
    assert!(app.state.view.status.starts_with("Plan saved · "));

    app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
        .await
        .unwrap();
    assert!(app.state.plan.is_view_open());
    assert_eq!(
        app.state.input_surface(),
        crate::state::InputSurface::PlanView {
            prompt_empty: true,
            focus: crate::state::PlanControlFocus::Actions,
            controls_visible: true,
        }
    );
    assert!(!app.state.plan.review_is_pending());

    let resumed_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut resumed = App::new_with_session_config(EventHandler::new_for_test(), resumed_config);
    let saved = app
        .state
        .plan
        .document()
        .expect("saved plan should remain in source app")
        .clone();
    restore_plan_for_document(
        &mut resumed,
        &saved,
        cersei_memory::PlanLifecycleStatus::SavedStopped,
    )
    .expect("fresh session should restore saved plan artifact");
    assert!(!resumed.state.plan.is_view_open());
    assert!(!resumed.state.plan.review_is_pending());
    assert_eq!(
        resumed.state.input_surface(),
        crate::state::InputSurface::Prompt
    );

    resumed
        .handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    let document = resumed
        .state
        .plan
        .document()
        .expect("saved plan should stay loaded after Ctrl-P");
    assert_eq!(document.slug, "session-a-ship-feature");
    assert!(resumed.state.plan.is_view_open());
    assert_eq!(
        resumed.state.input_surface(),
        crate::state::InputSurface::PlanView {
            prompt_empty: true,
            focus: crate::state::PlanControlFocus::Actions,
            controls_visible: true,
        }
    );
}

#[test]
fn mouse_click_selects_visible_plan_tab() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.plan.start_session("session-a");
    app.state.plan.set_document(PlanDocument::new(
        "session-a".to_string(),
        "ship-feature".to_string(),
        "plan.md".into(),
        None,
        "# Requirements\nNeed it\n# Testing\nRun tests".to_string(),
    ));
    app.state.plan.toggle_view();
    app.state.view.messages_area = Some(ratatui::layout::Rect::new(1, 0, 80, 12));

    app.handle_mouse_event(MouseEvent {
        kind: MouseEventKind::Down(MouseButton::Left),
        column: 16,
        row: 1,
        modifiers: KeyModifiers::NONE,
    });

    assert_eq!(app.state.plan.selected_tab(), 1);
}

#[test]
fn slash_plan_with_prompt_enters_plan_mode_and_submits_seed() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.submit_prompt(prompt_submission("/plan add shell context"));

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Plan);
    assert!(app.state.is_plan_mode());
    assert!(!app.state.plan.review_is_pending());
    assert!(app.state.plan.tracked_artifact().is_none());
    assert_eq!(
        app.state
            .transcript
            .turns
            .first()
            .map(crate::state::Turn::text_content)
            .as_deref(),
        Some("add shell context")
    );
    assert_eq!(app.state.view.status, "No agent attached");
}

#[test]
fn slash_init_submits_bundled_prompt_without_agent() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.submit_prompt(prompt_submission("/init api docs"));

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Chat);
    assert_eq!(app.state.view.status, "No agent attached");
    let text = app
        .state
        .transcript
        .turns
        .first()
        .map(crate::state::Turn::text_content)
        .expect("init prompt should be submitted");
    assert!(text.contains("## [INIT] Project Guidelines"));
    assert!(text.contains("Create a project-root `AGENTS.md`"));
    assert!(text.contains("## User Focus\napi docs"));
    assert!(!text.contains(".mimir"));
    assert!(!text.contains("playbook"));
    assert!(!text.contains("@include"));
    assert!(!text.to_ascii_lowercase().contains("global"));
}

#[test]
fn slash_init_exact_matching_rejects_longer_commands() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.submit_prompt(prompt_submission("/initx"));

    assert_eq!(
        app.state
            .transcript
            .turns
            .first()
            .map(crate::state::Turn::text_content)
            .as_deref(),
        Some("/initx")
    );
}

#[test]
fn slash_init_exits_plan_mode_without_clearing_plan_document() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.set_input_mode(crate::state::InputMode::Plan);
    app.state.plan.start_session("session-a");
    app.state.plan.review_submitted_plan(PlanDocument::new(
        "session-a".to_string(),
        "ship-feature".to_string(),
        "plan.md".into(),
        None,
        "# Requirements\nShip it".to_string(),
    ));

    app.submit_prompt(prompt_submission("/init"));

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Chat);
    assert!(app.state.plan.is_idle());
    assert!(app.state.plan.has_document());
    assert!(!app.state.plan.is_view_open());
    assert_eq!(app.state.view.status, "No agent attached");
    assert!(
        app.state
            .transcript
            .turns
            .first()
            .map(crate::state::Turn::text_content)
            .is_some_and(|text| text.contains("## [INIT] Project Guidelines"))
    );
}

#[test]
fn plan_prompt_without_agent_does_not_mark_submit_pending() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.submit_prompt(prompt_submission("/plan"));
    app.submit_prompt(prompt_submission("add typed plan review"));

    assert!(app.state.is_plan_mode());
    assert!(!app.state.plan.review_is_pending());
    assert!(!app.state.view.is_streaming);
    assert_eq!(app.state.view.status, "No agent attached");
}

#[tokio::test]
async fn empty_bang_enters_shell_and_empty_enter_returns_to_chat() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('!'), KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Shell);

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Chat);
    assert_eq!(app.state.view.status, "Ready");
}

#[tokio::test]
async fn foreground_shell_submit_can_be_cancelled_from_key_events() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "shell-cancel-session");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    attach_noop_agent(&mut app);
    let marker = tmp.path().join("cancelled-child-finished");
    let command = if cfg!(windows) {
        "ping -n 6 127.0.0.1 >NUL".to_string()
    } else {
        format!("sleep 1; printf finished > {}", marker.display())
    };

    app.handle_key_events(KeyEvent::new(KeyCode::Char('!'), KeyModifiers::NONE))
        .await
        .unwrap();
    app.state.insert_str(&command);
    tokio::time::timeout(
        Duration::from_millis(200),
        app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)),
    )
    .await
    .expect("shell submit should not block the event loop")
    .unwrap();

    assert!(app.pending_shell_command.is_some());
    assert!(app.state.view.is_streaming);
    assert_eq!(app.state.view.status, "Running Shell");

    app.handle_key_events(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL))
        .await
        .unwrap();
    match app.events.next().await.unwrap() {
        Event::App(AppEvent::Cancel) => {}
        event => panic!("expected cancel app event, got {event:?}"),
    }
    app.handle_app_event(AppEvent::Cancel).await.unwrap();
    assert!(app.state.view.is_cancelling_stream());

    let event = tokio::time::timeout(Duration::from_secs(3), app.events.next())
        .await
        .expect("cancelled shell should finish promptly")
        .unwrap();
    match event {
        Event::App(AppEvent::ShellCommandFinished { request_id, result }) => {
            app.handle_app_event(AppEvent::ShellCommandFinished { request_id, result })
                .await
                .unwrap();
        }
        event => panic!("expected shell completion app event, got {event:?}"),
    }

    assert!(app.pending_shell_command.is_none());
    assert!(!app.state.view.is_streaming);
    assert_eq!(app.state.view.status, "Shell cancelled");

    let agent = app.session.agent().expect("agent remains attached");
    assert!(agent.messages().last().is_some_and(|message| {
        message
            .display_text()
            .contains("<user_shell_command status=\"cancelled\">")
    }));

    let last = agent
        .messages()
        .last()
        .cloned()
        .expect("shell context persisted");
    let Message::User(user) = last else {
        panic!("user shell context must remain a user message");
    };
    assert!(
        user.details
            .get(cersei_agent::ToolOutputProjection::DETAILS_KEY)
            .is_some(),
        "user shell history must retain typed projection details"
    );

    let direct_shell = &user.details["direct_shell"];
    assert_eq!(direct_shell["command"], command);
    assert!(direct_shell["duration_ms"].as_u64().is_some());
    assert!(direct_shell["bounded_output"].as_str().is_some());
    if cfg!(unix) {
        tokio::time::sleep(Duration::from_millis(1_250)).await;
        assert!(
            !marker.exists(),
            "cancelled foreground child must not complete its delayed side effect"
        );
    }
}
#[tokio::test]
async fn direct_shell_disk_restore_uses_artifact_then_bounded_model_output() {
    use sha2::{Digest, Sha256};

    let temp = tempfile::tempdir().unwrap();
    let session_id = "direct-shell-disk";
    let session_config = SessionConfig::with_id(temp.path(), session_id);
    let app = App::new_with_session_config(EventHandler::new_for_test(), session_config.clone());
    let raw = "rich line\n".repeat(3_000);
    let bounded = "bounded shell history";
    let digest = Sha256::digest(raw.as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    let relative = format!("artifacts/tool-output/{}/{}.txt", &digest[..2], digest);
    let artifact_path = session_config
        .tool_output_artifact_dir()
        .expect("valid session id should derive artifact root")
        .join(&relative);
    std::fs::create_dir_all(artifact_path.parent().unwrap()).unwrap();
    std::fs::write(&artifact_path, &raw).unwrap();

    let mut details = serde_json::Value::Null;
    cersei_agent::ToolOutputProjection {
        display: cersei_agent::ToolDisplayProjection {
            text: raw.clone(),
            availability: cersei_agent::ToolDisplayAvailability::RawArtifactPreferred,
        },
        model_text: bounded.to_string(),
        raw_artifact: Some(cersei_agent::RawOutputArtifact {
            path: relative,
            sha256: digest,
            bytes: u64::try_from(raw.len()).unwrap(),
            publication_id: String::new(),
        }),
        reductions: Vec::new(),
        retention: cersei_agent::ToolRetentionFacts {
            shell: None,
            source_reads: Vec::new(),
            file_changes: Vec::new(),
            retrieval: None,
            failure: cersei_agent::ToolFailureFacts {
                is_error: false,
                retry_policy: "none".to_string(),
                critical_lines: Vec::new(),
            },
            summary_eligibility: cersei_agent::ToolSummaryEligibility::AlreadySemanticallyReduced,
        },
    }
    .write_to_details(&mut details);
    crate::state::DirectShellMessageDetails::new("produce output", false, Some(77), bounded, None)
        .write_to_details(&mut details);
    let canonical = format!(
        "<user_shell_command status=\"succeeded\">\ncommand: produce output\n\n{bounded}\n</user_shell_command>"
    );
    SessionStore::checkpoint(
        &app.memory,
        session_id,
        &[Message::user_with_details(&canonical, details)],
        &[],
    )
    .await
    .unwrap();

    let projection = app
        .memory
        .project_session(session_id, cersei_memory::SessionLeafTarget::Default)
        .await
        .unwrap();
    assert_eq!(projection.model_messages[0].display_text(), canonical);
    assert!(projection.model_messages[0].display_text().len() < raw.len());

    let mut restored = App::new_with_session_config(
        EventHandler::new_for_test(),
        SessionConfig::with_id(temp.path(), session_id),
    );
    restored.apply_session_projection(&projection);
    let shell = match &restored.state.transcript.turns[0].parts[0] {
        crate::state::TurnPart::Shell(shell) => shell,
        other => panic!("expected restored shell transcript, got {other:?}"),
    };
    assert_eq!(shell.output, raw);
    assert_eq!(shell.duration_ms, Some(77));

    std::fs::write(&artifact_path, "corrupt").unwrap();
    restored.apply_session_projection(&projection);
    let shell = match &restored.state.transcript.turns[0].parts[0] {
        crate::state::TurnPart::Shell(shell) => shell,
        other => panic!("expected restored shell transcript, got {other:?}"),
    };
    assert_eq!(shell.output, bounded);
}

#[tokio::test]
async fn stale_shell_completion_does_not_restore_cancelled_ui_state() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "stale-shell-session");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    attach_noop_agent(&mut app);
    let command = if cfg!(windows) {
        "ping -n 6 127.0.0.1 >NUL"
    } else {
        "sleep 5"
    };

    app.run_user_shell(command);
    assert!(app.pending_shell_command.is_some());
    app.session.hard_cancel();
    app.state.abort_stream();
    app.state.set_status("Cancelled state retained");
    let transcript_parts = app.state.transcript.progressing_parts().len();
    let history_messages = app
        .session
        .agent()
        .expect("agent remains attached")
        .messages()
        .len();

    let event = tokio::time::timeout(Duration::from_secs(3), app.events.next())
        .await
        .expect("hard-cancelled shell should terminate promptly")
        .unwrap();
    match event {
        Event::App(AppEvent::ShellCommandFinished { request_id, result }) => {
            app.handle_app_event(AppEvent::ShellCommandFinished { request_id, result })
                .await
                .unwrap();
        }
        event => panic!("expected stale shell completion, got {event:?}"),
    }

    assert!(app.pending_shell_command.is_none());
    assert!(!app.state.view.is_streaming);
    assert_eq!(app.state.view.status, "Cancelled state retained");

    assert_eq!(
        app.state.transcript.progressing_parts().len(),
        transcript_parts,
        "stale completion must not mutate the transcript"
    );
    assert_eq!(
        app.session
            .agent()
            .expect("agent remains attached")
            .messages()
            .len(),
        history_messages,
        "stale completion must not append model-visible history"
    );
}

#[tokio::test]
async fn shell_mode_returns_to_previous_plan_mode() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::BackTab, KeyModifiers::SHIFT))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Char('!'), KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Shell);

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Plan);
}

#[tokio::test]
async fn empty_escape_or_backspace_exits_shell_and_plan_modes() {
    for key in [KeyCode::Escape, KeyCode::Backspace] {
        let mut app = App::new_with_events(EventHandler::new_for_test());

        app.handle_key_events(KeyEvent::new(KeyCode::Char('!'), KeyModifiers::NONE))
            .await
            .unwrap();
        app.handle_key_events(KeyEvent::new(key, KeyModifiers::NONE))
            .await
            .unwrap();

        assert_eq!(app.state.input_mode(), crate::state::InputMode::Chat);

        app.handle_key_events(KeyEvent::new(KeyCode::BackTab, KeyModifiers::SHIFT))
            .await
            .unwrap();
        app.handle_key_events(KeyEvent::new(KeyCode::Char('!'), KeyModifiers::NONE))
            .await
            .unwrap();
        app.handle_key_events(KeyEvent::new(key, KeyModifiers::NONE))
            .await
            .unwrap();

        assert_eq!(app.state.input_mode(), crate::state::InputMode::Plan);

        app.handle_key_events(KeyEvent::new(key, KeyModifiers::NONE))
            .await
            .unwrap();

        assert_eq!(app.state.input_mode(), crate::state::InputMode::Chat);
    }
}

#[tokio::test]
async fn inline_command_menu_filters_live() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Char('e'), KeyModifiers::NONE))
        .await
        .unwrap();

    let Overlay::CommandMenu(commands) = &app.state.view.overlay else {
        panic!("expected inline command menu");
    };
    let filtered = commands.filtered_commands();
    assert_eq!(commands.filter.text(), "/se");
    assert!(filtered.len() >= 2);
    assert_eq!(filtered[0].id, crate::commands::CommandId::Sessions);
}

#[tokio::test]
async fn inline_command_menu_keeps_space_as_filter_text() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
        .await
        .unwrap();
    for character in ['p', 'l', 'a', 'n', ' ', 'r'] {
        app.handle_key_events(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE))
            .await
            .unwrap();
    }

    let Overlay::CommandMenu(commands) = &app.state.view.overlay else {
        panic!("expected inline command menu");
    };
    assert_eq!(commands.filter.text(), "/plan r");
}

#[tokio::test]
async fn inline_init_command_submits_expanded_prompt() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
        .await
        .unwrap();
    for character in ['i', 'n', 'i', 't', ' ', 'a', 'p', 'i'] {
        app.handle_key_events(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE))
            .await
            .unwrap();
    }
    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert_eq!(app.state.view.status, "No agent attached");
    assert!(
        app.state
            .transcript
            .turns
            .first()
            .map(crate::state::Turn::text_content)
            .is_some_and(|text| text.contains("## User Focus\napi"))
    );
}

#[tokio::test]
async fn inline_effort_command_preserves_argument() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let mut session_config = SessionConfig::with_id(tempdir.path(), "session-a");
    session_config.thinking_effort = crate::session::ThinkingEffort::High;
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);

    app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
        .await
        .unwrap();
    for character in ['e', 'f', 'f', 'o', 'r', 't', ' ', 'l', 'o', 'w'] {
        app.handle_key_events(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE))
            .await
            .unwrap();
    }
    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert_eq!(
        app.session_config.thinking_effort,
        crate::session::ThinkingEffort::Low
    );
    assert_eq!(app.state.view.status, "Thinking effort switched to low");
}

#[tokio::test]
async fn inline_init_command_from_shell_mode_returns_to_chat() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('!'), KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(app.state.input_mode(), crate::state::InputMode::Shell);

    app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
        .await
        .unwrap();
    for character in ['i', 'n', 'i', 't'] {
        app.handle_key_events(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE))
            .await
            .unwrap();
    }
    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Chat);
    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert!(
        app.state
            .transcript
            .turns
            .first()
            .map(crate::state::Turn::text_content)
            .is_some_and(|text| text.contains("## [INIT] Project Guidelines"))
    );
}

#[tokio::test]
async fn inline_sessions_command_opens_sessions_overlay() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig {
        id: "fresh-session".to_string(),
        dir: tempdir.path().to_path_buf(),
        cwd: PathBuf::from("/workspace/app"),
        thinking_effort: crate::session::ThinkingEffort::default(),
        classifier: None,

        summary_model: None,
        brainstorm_mode_enabled: true,
        default_provider: None,
        default_model: None,
        hidden_models: std::collections::HashMap::new(),
        custom_providers: std::collections::HashMap::new(),
        default_project_trust: crate::trust::DefaultProjectTrust::Ask,
        project_trusted: true,
        web_search_provider: cersei_tools::web_search::WebSearchProvider::default(),
        subagents: crate::config::SubagentSettings::default(),

        theme_name: crate::ui::theme::DEFAULT_THEME_NAME.to_string(),
        trace: crate::observability::AgentTraceSettings::disabled(),
    };
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);

    app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
        .await
        .unwrap();
    for character in ['s', 'e', 's', 's'] {
        app.handle_key_events(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE))
            .await
            .unwrap();
    }
    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(matches!(app.state.view.overlay, Overlay::Sessions(_)));
}

#[tokio::test]
async fn inline_model_command_opens_model_overlay() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig::with_id(tempdir.path(), "fresh-session");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);

    app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
        .await
        .unwrap();
    for character in ['m', 'o', 'd', 'e', 'l'] {
        app.handle_key_events(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE))
            .await
            .unwrap();
    }
    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    let Overlay::Model(model) = &app.state.view.overlay else {
        panic!("expected model overlay");
    };
    assert_eq!(model.filter.text(), "");
    assert_eq!(app.state.view.status, "Select model");
}

#[tokio::test]
async fn backspace_on_bare_slash_closes_inline_command_menu() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Backspace, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(matches!(app.state.view.overlay, Overlay::None));
}

#[tokio::test]
async fn escape_closes_open_overlay() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.open_commands();

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(matches!(app.state.view.overlay, Overlay::None));
}

#[tokio::test]
async fn modified_enter_and_ctrl_j_insert_prompt_newline() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.insert_str("first");

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::ALT))
        .await
        .unwrap();
    app.state.insert_str("second");

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::SHIFT))
        .await
        .unwrap();
    app.state.insert_str("third");
    app.handle_key_events(KeyEvent::new(KeyCode::Char('j'), KeyModifiers::CONTROL))
        .await
        .unwrap();
    app.state.insert_str("fourth");

    assert_eq!(app.state.prompt.text(), "first\nsecond\nthird\nfourth");
}

#[tokio::test]
async fn ctrl_u_clears_prompt() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.insert_str("draft");

    app.handle_key_events(KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    assert!(app.state.prompt.is_empty());
}

#[tokio::test]
async fn up_keeps_non_empty_multiline_prompt_in_editor() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.insert_str("history");
    app.state.submit_input();
    app.state.insert_str("draft");

    app.handle_key_events(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.prompt.text(), "draft");
}

#[tokio::test]
async fn up_and_down_move_multiline_prompt_cursor() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.insert_str("abc");
    app.state.insert_prompt_newline();
    app.state.insert_str("de");

    app.handle_key_events(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.prompt.textarea().cursor(), DataCursor(0, 2));

    app.handle_key_events(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.prompt.textarea().cursor(), DataCursor(1, 2));
}

#[tokio::test]
async fn modified_arrows_move_prompt_cursor_by_word() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.insert_str("alpha beta gamma");

    app.handle_key_events(KeyEvent::new(KeyCode::Left, KeyModifiers::CONTROL))
        .await
        .unwrap();
    assert_eq!(app.state.prompt.textarea().cursor(), DataCursor(0, 11));

    app.handle_key_events(KeyEvent::new(KeyCode::Left, KeyModifiers::ALT))
        .await
        .unwrap();
    assert_eq!(app.state.prompt.textarea().cursor(), DataCursor(0, 6));

    app.handle_key_events(KeyEvent::new(KeyCode::Right, KeyModifiers::ALT))
        .await
        .unwrap();
    assert_eq!(app.state.prompt.textarea().cursor(), DataCursor(0, 11));

    app.handle_key_events(KeyEvent::new(KeyCode::Right, KeyModifiers::CONTROL))
        .await
        .unwrap();
    assert_eq!(app.state.prompt.textarea().cursor(), DataCursor(0, 16));
}

#[tokio::test]
async fn page_up_scrolls_chat_with_non_empty_prompt() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.insert_str("draft");
    app.state.update_transcript_scroll_dimensions(20, 5);

    app.handle_key_events(KeyEvent::new(KeyCode::PageUp, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.prompt.text(), "draft");
    assert!(!app.state.is_sticky_bottom());
    assert_eq!(app.state.transcript.transcript_scroll_offset(), 5);
}

#[test]
fn mouse_wheel_scrolls_chat() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.update_transcript_scroll_dimensions(20, 5);

    app.handle_mouse_event(MouseEvent {
        kind: MouseEventKind::ScrollUp,
        column: 0,
        row: 0,
        modifiers: KeyModifiers::NONE,
    });

    assert!(!app.state.is_sticky_bottom());
    assert_eq!(app.state.transcript.transcript_scroll_offset(), 9);
}

#[test]
fn mouse_wheel_does_not_scroll_behind_overlay() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.update_transcript_scroll_dimensions(20, 5);
    app.open_commands();

    app.handle_mouse_event(MouseEvent {
        kind: MouseEventKind::ScrollUp,
        column: 0,
        row: 0,
        modifiers: KeyModifiers::NONE,
    });

    assert!(app.state.is_sticky_bottom());
    assert_eq!(app.state.transcript.transcript_scroll_offset(), 15);
}

#[test]
fn streaming_tick_requests_redraw_for_working_status() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.begin_stream();
    app.state.mark_clean();

    app.tick();

    assert!(app.state.view.dirty);
}

#[test]
fn active_agents_widget_ticks_while_parent_is_idle() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.view.root_area = Some(ratatui::layout::Rect::new(0, 0, 100, 24));
    let mut snapshot = completed_subagent_snapshot("background-agent", "Animate widget");
    snapshot.status = crate::subagents::runs::SubagentStatus::Running;
    app.subagents.insert_snapshot_for_test(snapshot);
    app.state.mark_clean();

    app.tick();

    assert!(app.state.view.dirty);
}

#[tokio::test]
async fn paste_inserts_multiline_prompt_text() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_event(Event::Terminal(TerminalEvent::Paste(
        "first\nsecond".to_string(),
    )))
    .await
    .unwrap();

    assert_eq!(app.state.prompt.text(), "first\nsecond");
}

#[tokio::test]
async fn paste_normalizes_carriage_return_newlines() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_event(Event::Terminal(TerminalEvent::Paste(
        "first\rsecond\r\nthird".to_string(),
    )))
    .await
    .unwrap();

    assert_eq!(app.state.prompt.text(), "first\nsecond\nthird");
}

#[tokio::test]
async fn ctrl_v_does_not_read_native_clipboard_text() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_event(Event::Terminal(TerminalEvent::Key(KeyEvent::new(
        KeyCode::Char('v'),
        KeyModifiers::CONTROL,
    ))))
    .await
    .unwrap();

    assert!(app.pending_clipboard_paste.is_none());
    assert!(app.state.prompt.is_empty());
}

fn write_test_png(path: &std::path::Path) {
    let image = image::DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(
        2,
        2,
        image::Rgba([0, 255, 0, 255]),
    ));
    image
        .save_with_format(path, image::ImageFormat::Png)
        .expect("test image should be written");
}

#[tokio::test]
async fn paste_file_url_image_attaches_prompt_image() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let path = tempdir.path().join("screen.png");
    write_test_png(&path);
    let url = url::Url::from_file_path(&path).expect("file URL should be built");
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_event(Event::Terminal(TerminalEvent::Paste(url.to_string())))
        .await
        .unwrap();

    assert_eq!(app.state.prompt.text(), "[Image #1]");
    assert_eq!(app.state.prompt.image_count(), 1);
    assert_eq!(app.state.view.status, "Attached [Image #1]");
}

#[tokio::test]
async fn paste_quoted_image_path_attaches_prompt_image() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let path = tempdir.path().join("screen shot.png");
    write_test_png(&path);
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_event(Event::Terminal(TerminalEvent::Paste(format!(
        "\"{}\"",
        path.display()
    ))))
    .await
    .unwrap();

    assert_eq!(app.state.prompt.text(), "[Image #1]");
    assert_eq!(app.state.prompt.image_count(), 1);
    assert_eq!(app.state.view.status, "Attached [Image #1]");
}

#[tokio::test]
async fn paste_non_image_path_remains_prompt_text() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let path = tempdir.path().join("notes.txt");
    std::fs::write(&path, "not an image").expect("test text file should be written");
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_event(Event::Terminal(TerminalEvent::Paste(
        path.display().to_string(),
    )))
    .await
    .unwrap();

    assert_eq!(app.state.prompt.text(), path.display().to_string());
    assert_eq!(app.state.prompt.image_count(), 0);
}

#[test]
fn clipboard_paste_error_is_visible_and_actionable() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.pending_clipboard_paste = Some(7);

    app.handle_clipboard_paste_finished(7, Err("no image on clipboard".to_string()));

    assert_eq!(app.state.view.status, "Paste failed: no image on clipboard");
    assert!(
        app.state
            .transcript
            .turns
            .iter()
            .any(|turn| { turn.text_content().contains("try Ctrl+Alt+V") })
    );
}

#[tokio::test]
async fn repeated_space_key_inserts_prompt_spaces() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let mut repeated_space = KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE);
    repeated_space.kind = KeyEventKind::Repeat;

    app.handle_event(Event::Terminal(TerminalEvent::Key(repeated_space)))
        .await
        .unwrap();

    assert_eq!(app.state.prompt.text(), " ");
}

#[tokio::test]
async fn image_submit_blocks_non_vision_model_and_preserves_draft() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.connected_provider = Some(text_only_connection());

    attach_noop_agent(&mut app);
    app.state.insert_image(test_image_source("abc123"));

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.prompt.text(), "[Image #1]");
    assert!(app.state.prompt.history().is_empty());
    assert_eq!(app.state.view.status, "Image input not supported");
    assert!(app.state.transcript.turns.iter().any(|turn| {
        turn.text_content()
            .contains("Model text-only/text-only-model does not support image inputs")
    }));
    assert!(
        tokio::time::timeout(Duration::from_millis(25), app.events.next())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn image_submit_blocks_no_agent_and_preserves_draft() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.insert_image(test_image_source("abc123"));

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.prompt.text(), "[Image #1]");
    assert!(app.state.prompt.history().is_empty());
    assert_eq!(app.state.view.status, "No agent attached");
    assert!(app.state.transcript.turns.iter().any(|turn| {
        turn.text_content()
            .contains("Connect a model before submitting images.")
    }));
}

#[tokio::test]
async fn image_submit_blocks_shell_mode_slash_commands_and_too_many_images() {
    let mut shell_app = App::new_with_events(EventHandler::new_for_test());
    shell_app.set_input_mode(crate::state::InputMode::Shell);
    shell_app.state.insert_image(test_image_source("abc123"));
    shell_app
        .handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(shell_app.state.prompt.text(), "[Image #1]");
    assert_eq!(
        shell_app.state.view.status,
        "Image input is not supported in shell mode"
    );

    let mut slash_app = App::new_with_events(EventHandler::new_for_test());
    slash_app.state.insert_str("/plan ");
    slash_app.state.insert_image(test_image_source("abc123"));
    slash_app
        .handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(slash_app.state.prompt.text(), "/plan [Image #1]");
    assert_eq!(
        slash_app.state.view.status,
        "Image input is not supported with slash commands"
    );

    let mut count_app = App::new_with_events(EventHandler::new_for_test());
    for _ in 0..5 {
        count_app.state.insert_image(test_image_source("abc123"));
        count_app.state.insert_str(" ");
    }
    count_app
        .handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(count_app.state.prompt.image_count(), 5);
    assert_eq!(
        count_app.state.view.status,
        "Attach at most 4 images per message"
    );
}

#[tokio::test]
async fn repeated_ctrl_c_does_not_arm_quit() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let mut repeated_ctrl_c = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
    repeated_ctrl_c.kind = KeyEventKind::Repeat;

    app.handle_event(Event::Terminal(TerminalEvent::Key(repeated_ctrl_c)))
        .await
        .unwrap();

    assert!(!app.quit_armed);
    assert!(!app.state.view.should_quit);
}

#[tokio::test]
async fn large_paste_displays_placeholder_and_submits_full_text() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let large = "x".repeat(crate::state::LARGE_PASTE_CHAR_THRESHOLD + 10);
    let placeholder = format!("[Pasted Content {} chars]", large.chars().count());

    app.handle_event(Event::Terminal(TerminalEvent::Paste(large.clone())))
        .await
        .unwrap();

    assert_eq!(app.state.prompt.text(), placeholder);

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    match app.events.next().await.unwrap() {
        Event::App(AppEvent::SubmitInput(prompt)) => assert_eq!(prompt.text(), large),
        event => panic!("expected submit app event, got {event:?}"),
    }
}

#[tokio::test]
async fn enter_on_session_resumes_active_branch_projection() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig {
        id: "fresh-session".to_string(),
        dir: tempdir.path().to_path_buf(),
        cwd: PathBuf::from("/workspace/app"),
        thinking_effort: crate::session::ThinkingEffort::default(),
        classifier: None,

        summary_model: None,
        brainstorm_mode_enabled: true,
        default_provider: None,
        default_model: None,
        hidden_models: std::collections::HashMap::new(),
        custom_providers: std::collections::HashMap::new(),
        default_project_trust: crate::trust::DefaultProjectTrust::Ask,
        project_trusted: true,
        web_search_provider: cersei_tools::web_search::WebSearchProvider::default(),
        subagents: crate::config::SubagentSettings::default(),

        theme_name: crate::ui::theme::DEFAULT_THEME_NAME.to_string(),
        trace: crate::observability::AgentTraceSettings::disabled(),
    };
    let content = [
        json!({
            "type": "session",
            "version": 6,
            "id": "session-a",
            "timestamp": "2026-06-08T10:00:00Z",
            "cwd": "/workspace/app"
        }),
        json!({
            "type": "message",
            "id": "root",
            "parentId": null,
            "timestamp": "2026-06-08T10:01:00Z",
            "message": Message::user("root prompt")
        }),
        json!({
            "type": "message",
            "id": "old-leaf",
            "parentId": "root",
            "timestamp": "2026-06-08T10:02:00Z",
            "message": Message::assistant("old answer")
        }),
        json!({
            "type": "message",
            "id": "new-leaf",
            "parentId": "root",
            "timestamp": "2026-06-08T10:03:00Z",
            "message": Message::assistant("new answer")
        }),
    ]
    .into_iter()
    .map(|value| value.to_string())
    .collect::<Vec<_>>()
    .join("\n");
    std::fs::write(
        tempdir.path().join("session-a.jsonl"),
        format!("{content}\n"),
    )
    .expect("session file should be written");

    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    open_sessions_and_wait(&mut app).await;

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(app.state.view.status, "Resuming session...");
    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("resume event should arrive")
        .expect("event channel should stay open");
    app.handle_event(event).await.unwrap();

    assert_eq!(app.session_config.id, "session-a");
    assert!(matches!(app.state.view.overlay, Overlay::None));
    let contents = app
        .state
        .transcript
        .turns
        .iter()
        .map(crate::state::Turn::text_content)
        .collect::<Vec<_>>();
    assert_eq!(contents, ["root prompt", "new answer"]);
    assert_eq!(app.state.plan.session_id(), Some("session-a"));
    assert_eq!(app.state.view.status, "Session selected · connect a model");
}

#[tokio::test]
async fn enter_on_session_resumes_persisted_active_leaf() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig {
        id: "fresh-session".to_string(),
        dir: tempdir.path().to_path_buf(),
        cwd: PathBuf::from("/workspace/app"),
        thinking_effort: crate::session::ThinkingEffort::default(),
        classifier: None,

        summary_model: None,
        brainstorm_mode_enabled: true,
        default_provider: None,
        default_model: None,
        hidden_models: std::collections::HashMap::new(),
        custom_providers: std::collections::HashMap::new(),
        default_project_trust: crate::trust::DefaultProjectTrust::Ask,
        project_trusted: true,
        web_search_provider: cersei_tools::web_search::WebSearchProvider::default(),
        subagents: crate::config::SubagentSettings::default(),

        theme_name: crate::ui::theme::DEFAULT_THEME_NAME.to_string(),
        trace: crate::observability::AgentTraceSettings::disabled(),
    };
    let memory =
        cersei_memory::JsonlSessionStore::with_cwd(session_config.dir.clone(), &session_config.cwd);
    let root = cersei_memory::SessionStore::append_entries(
        &memory,
        "session-a",
        cersei_memory::SessionAppendParent::Active,
        &[cersei_memory::SessionAppendItem::Message(Message::user(
            "root prompt",
        ))],
    )
    .await
    .expect("root should append")
    .entry_ids[0]
        .clone();
    let old_leaf = cersei_memory::SessionStore::append_entries(
        &memory,
        "session-a",
        cersei_memory::SessionAppendParent::Active,
        &[cersei_memory::SessionAppendItem::Message(
            Message::assistant("old answer"),
        )],
    )
    .await
    .expect("old branch should append")
    .entry_ids[0]
        .clone();
    cersei_memory::SessionStore::append_entries(
        &memory,
        "session-a",
        cersei_memory::SessionAppendParent::Target(cersei_memory::SessionLeafTarget::Entry(root)),
        &[cersei_memory::SessionAppendItem::Message(
            Message::assistant("new answer"),
        )],
    )
    .await
    .expect("new branch should append");
    memory
        .set_active_leaf_target(
            "session-a",
            cersei_memory::SessionLeafTarget::Entry(old_leaf.clone()),
        )
        .await
        .expect("active leaf should persist");

    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    open_sessions_and_wait(&mut app).await;

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();
    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("resume event should arrive")
        .expect("event channel should stay open");
    app.handle_event(event).await.unwrap();

    let contents = app
        .state
        .transcript
        .turns
        .iter()
        .map(crate::state::Turn::text_content)
        .collect::<Vec<_>>();
    assert_eq!(contents, ["root prompt", "old answer"]);
    assert_eq!(
        app.session_active_leaf,
        cersei_memory::SessionLeafTarget::Entry(old_leaf)
    );
}

#[tokio::test]
async fn failed_background_session_resume_keeps_current_session_and_prompt() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig {
        id: "current-session".to_string(),
        dir: tempdir.path().to_path_buf(),
        cwd: PathBuf::from("/workspace/app"),
        thinking_effort: crate::session::ThinkingEffort::default(),
        classifier: None,

        summary_model: None,
        brainstorm_mode_enabled: true,
        default_provider: None,
        default_model: None,
        hidden_models: std::collections::HashMap::new(),
        custom_providers: std::collections::HashMap::new(),
        default_project_trust: crate::trust::DefaultProjectTrust::Ask,
        project_trusted: true,
        web_search_provider: cersei_tools::web_search::WebSearchProvider::default(),
        subagents: crate::config::SubagentSettings::default(),

        theme_name: crate::ui::theme::DEFAULT_THEME_NAME.to_string(),
        trace: crate::observability::AgentTraceSettings::disabled(),
    };
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    assert!(app.state.plan.set_document(PlanDocument::new(
        "current-session".to_string(),
        "current-plan".to_string(),
        "plan.md".into(),
        None,
        "# Requirements\nKeep current plan".to_string(),
    )));
    std::fs::write(
        tempdir.path().join("broken-session.jsonl"),
        format!(
            "{}\n",
            json!({
                "type": "session",
                "version": 6,
                "id": "other-session",
                "timestamp": "2026-06-08T10:00:00Z",
                "cwd": "/workspace/app"
            })
        ),
    )
    .expect("broken session file should be written");

    app.resume_session(cersei_types::SessionInfo {
        id: "broken-session".to_string(),
        path: Some(tempdir.path().join("broken-session.jsonl")),
        cwd: Some(PathBuf::from("/workspace/app")),
        created_at: chrono::Utc::now(),
        updated_at: chrono::Utc::now(),
        title: "Missing".to_string(),
        message_count: 0,
        model: None,
    })
    .await
    .unwrap();
    assert_eq!(app.session_config.id, "current-session");
    assert_eq!(app.state.plan.session_id(), Some("current-session"));

    app.state.insert_str("keep this draft");
    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(app.state.prompt.text(), "keep this draft");
    assert_eq!(app.state.view.status, "Resuming session...");

    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("resume event should arrive")
        .expect("event channel should stay open");
    app.handle_event(event).await.unwrap();

    assert_eq!(app.session_config.id, "current-session");
    assert_eq!(app.state.plan.session_id(), Some("current-session"));
    assert!(app.state.plan.document().is_some());
    assert_eq!(app.state.prompt.text(), "keep this draft");
    assert_eq!(app.state.view.status, "Session resume failed");
}

#[tokio::test]
async fn fork_tree_session_starts_new_plan_session() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig::with_id(tempdir.path(), "source-session");
    let memory =
        cersei_memory::JsonlSessionStore::with_cwd(session_config.dir.clone(), &session_config.cwd);
    cersei_memory::SessionStore::checkpoint(
        &memory,
        &session_config.id,
        &[
            Message::user("root prompt"),
            Message::assistant("root answer"),
        ],
        &[],
    )
    .await
    .expect("source session should checkpoint");
    let transcript = memory
        .load_transcript(&session_config.id)
        .await
        .expect("source transcript should load");
    let target = cersei_memory::SessionLeafTarget::from_entry_id(transcript.default_leaf_id());

    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    app.fork_tree_session(crate::state::TreeForkSelection {
        selected_entry_id: target
            .resolved_entry_id(&transcript)
            .expect("fork target should resolve"),
    })
    .await
    .expect("fork should create a new session");

    assert_ne!(app.session_config.id, "source-session");
    assert_eq!(
        app.state.plan.session_id(),
        Some(app.session_config.id.as_str())
    );
    let contents = app
        .state
        .transcript
        .turns
        .iter()
        .map(crate::state::Turn::text_content)
        .collect::<Vec<_>>();
    assert_eq!(contents, ["root prompt", "root answer"]);
    assert_eq!(app.state.view.status, "Forked session · connect a model");
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "regression fixture covers persisted compaction, UI projection, live agent restore, and append"
)]
async fn context_compaction_projection_rebuilds_visible_history() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig {
        id: "session-a".to_string(),
        dir: tempdir.path().to_path_buf(),
        cwd: PathBuf::from("/workspace/app"),
        thinking_effort: crate::session::ThinkingEffort::default(),
        classifier: None,

        summary_model: None,
        brainstorm_mode_enabled: true,
        default_provider: None,
        default_model: None,
        hidden_models: std::collections::HashMap::new(),
        custom_providers: std::collections::HashMap::new(),
        default_project_trust: crate::trust::DefaultProjectTrust::Ask,
        project_trusted: true,
        web_search_provider: cersei_tools::web_search::WebSearchProvider::default(),
        subagents: crate::config::SubagentSettings::default(),

        theme_name: crate::ui::theme::DEFAULT_THEME_NAME.to_string(),
        trace: crate::observability::AgentTraceSettings::disabled(),
    };
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    let memory = app.memory.clone();
    let messages = vec![
        Message::user("discarded prompt"),
        Message::assistant("discarded answer"),
        Message::user("kept prompt"),
        Message::assistant("kept answer"),
    ];
    cersei_memory::SessionStore::checkpoint(&memory, &app.session_config.id, &messages, &[])
        .await
        .expect("messages should seed JSONL history");
    let transcript = memory
        .load_transcript(&app.session_config.id)
        .await
        .expect("transcript should load");
    let projected = transcript
        .active_projected_entries(&cersei_memory::SessionLeafTarget::Default)
        .expect("seeded transcript should project");
    let first_kept_entry_id = match &projected[2] {
        cersei_memory::ProjectedSessionEntry::Message(message)
        | cersei_memory::ProjectedSessionEntry::BranchSummary(message) => message.entry_id.clone(),
        cersei_memory::ProjectedSessionEntry::Compaction(_) => {
            panic!("kept boundary should be an original message")
        }
    };
    memory
        .append_entries(
            &app.session_config.id,
            cersei_memory::SessionAppendParent::Active,
            &[cersei_memory::SessionAppendItem::Compaction(
                cersei_memory::SessionCompaction {
                    summary: "latest summary".to_string(),
                    first_kept_entry_id: Some(first_kept_entry_id),
                    tokens_before: 400,
                    details: Some(cersei_memory::SessionCompactionDetails {
                        origin: Some(cersei_memory::SessionCompactionOrigin::AutomaticTaskBoundary),
                        source_run_id: Some("run-projection".to_string()),
                        status: Some(cersei_agent::ContextCompactionStatus::Succeeded),
                        messages_before: Some(4),
                        messages_after: Some(3),
                        kept_message_count: Some(2),
                        kept_token_estimate: Some(12),
                        ..Default::default()
                    }),
                },
            )],
        )
        .await
        .expect("compaction entry should append");
    let projection = memory
        .project_session(
            &app.session_config.id,
            cersei_memory::SessionLeafTarget::Default,
        )
        .await
        .expect("live projection should build");

    app.state.replace_history(&messages);
    let agent = cersei_agent::Agent::builder()
        .provider(NoopProvider)
        .session_id(app.session_config.id.clone())
        .working_dir(app.session_config.cwd.clone())
        .shared_memory(Arc::new(memory.clone()))
        .with_messages(messages.clone())
        .build()
        .expect("noop agent should build");
    app.session.attach_agent(Arc::new(agent));
    assert_eq!(app.state.transcript.turns.len(), 4);

    app.apply_session_projection(&projection);

    let contents = app
        .state
        .transcript
        .turns
        .iter()
        .map(crate::state::Turn::text_content)
        .collect::<Vec<_>>();
    assert_eq!(
        contents,
        [
            "discarded prompt",
            "discarded answer",
            "kept prompt",
            "kept answer",
        ]
    );
    assert!(
        app.state
            .transcript
            .turns
            .iter()
            .flat_map(|turn| &turn.parts)
            .all(|part| !matches!(part, crate::state::TurnPart::Checkpoint(_)))
    );

    let area = ratatui::layout::Rect::new(0, 0, 100, 24);
    let mut buffer = ratatui::buffer::Buffer::empty(area);
    ratatui::widgets::Widget::render(&app, area, &mut buffer);
    let mut rendered = String::new();
    for row in area.top()..area.bottom() {
        for column in area.left()..area.right() {
            rendered.push_str(buffer[(column, row)].symbol());
        }
    }
    assert!(rendered.contains("discarded prompt"));
    assert!(rendered.contains("kept answer"));
    assert!(!rendered.contains("Automatic context compression"));
    let agent_messages = app
        .session
        .agent()
        .expect("agent should remain attached")
        .messages();
    assert_eq!(agent_messages.len(), 3);
    assert!(
        !agent_messages
            .iter()
            .any(|message| message.display_text().contains("discarded"))
    );
    app.session
        .append_message(Message::user("after projection"))
        .await
        .expect("live agent projection should append after compaction projection");
}

#[tokio::test]
async fn live_context_projection_preserves_visible_and_streaming_transcript() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig::with_id(tempdir.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    let memory = cersei_memory::InMemorySessionStore::new();
    let seeded = memory
        .append_entries(
            &app.session_config.id,
            cersei_memory::SessionAppendParent::Active,
            &[
                cersei_memory::SessionAppendItem::Message(Message::user("old prompt")),
                cersei_memory::SessionAppendItem::Message(Message::assistant("old answer")),
                cersei_memory::SessionAppendItem::Message(Message::user("kept request")),
            ],
        )
        .await
        .expect("history should seed");
    let kept_entry_id = seeded.entry_ids[2].clone();
    memory
        .append_entries(
            &app.session_config.id,
            cersei_memory::SessionAppendParent::Active,
            &[cersei_memory::SessionAppendItem::Compaction(
                cersei_memory::SessionCompaction {
                    summary: "[CONTINUATION_CHECKPOINT]\nprivate model checkpoint".to_string(),
                    first_kept_entry_id: Some(kept_entry_id),
                    tokens_before: 900,
                    details: Some(cersei_memory::SessionCompactionDetails {
                        origin: Some(cersei_memory::SessionCompactionOrigin::OverflowGuard),
                        source_run_id: Some("run-live".to_string()),
                        ..cersei_memory::SessionCompactionDetails::default()
                    }),
                },
            )],
        )
        .await
        .expect("compaction should append");
    let projection = memory
        .project_session(
            &app.session_config.id,
            cersei_memory::SessionLeafTarget::Default,
        )
        .await
        .expect("projection should build");

    app.state.replace_history(&[
        Message::user("old prompt"),
        Message::assistant("old answer"),
        Message::user("kept request"),
    ]);
    app.state.begin_stream();
    app.state.apply_stream_event(&StreamEvent::TextDelta {
        index: 0,
        text: "streaming answer survives".to_string(),
    });

    app.handle_agent_event(Some(SessionEvent::Context(
        cersei_agent::events::ContextEvent::Checkpoint(cersei_agent::HistoryCheckpointEvent {
            origin: cersei_memory::SessionCompactionOrigin::OverflowGuard,
            phase: cersei_agent::HistoryCheckpointPhase::Applied,
            ordering: cersei_agent::HistoryCheckpointOrder::live(1, 1),
            source_run_id: Some("run-live".to_string()),
            intent_id: None,
            checkpoint_id: None,
            reason: None,
        }),
    )));
    app.state.scroll_up(1);
    assert!(!app.state.is_sticky_bottom());

    let committed_before_projection = app
        .state
        .transcript
        .turns
        .iter()
        .map(crate::state::Turn::text_content)
        .collect::<Vec<_>>();

    app.handle_agent_event(Some(SessionEvent::Context(
        cersei_agent::events::ContextEvent::Projection(Arc::clone(&projection)),
    )));

    assert_eq!(
        app.state
            .transcript
            .turns
            .iter()
            .map(crate::state::Turn::text_content)
            .collect::<Vec<_>>(),
        committed_before_projection
    );
    assert!(app.state.view.is_streaming);
    assert!(app.state.transcript.has_progressing_parts());
    assert!(app
        .state
        .transcript
        .progressing_parts()
        .iter()
        .any(|part| matches!(part, crate::state::TurnPart::Text(text) if text == "streaming answer survives")));
    assert!(!app.state.is_sticky_bottom());
    let checkpoint_count = app
        .state
        .transcript
        .turns
        .iter()
        .flat_map(|turn| &turn.parts)
        .filter(|part| matches!(part, crate::state::TurnPart::Checkpoint(_)))
        .count();
    assert_eq!(checkpoint_count, 1);
    assert!(
        projection
            .model_messages
            .iter()
            .all(|message| message.display_text() != "old prompt"
                && message.display_text() != "old answer")
    );
    assert!(projection.display_items.iter().any(
        |item| matches!(item, cersei_memory::SessionDisplayItem::Message(message) if message.display_text() == "old prompt")
    ));
}

#[tokio::test]
async fn projection_without_mode_selection_resets_plan_input_mode() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig::with_id(tempdir.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    let memory = app.memory.clone();
    cersei_memory::SessionStore::checkpoint(
        &memory,
        &app.session_config.id,
        &[Message::user("hi")],
        &[],
    )
    .await
    .expect("history should persist");
    let projection = memory
        .project_session(
            &app.session_config.id,
            cersei_memory::SessionLeafTarget::Default,
        )
        .await
        .expect("projection should build");

    app.state.set_input_mode(crate::state::InputMode::Plan);
    assert!(app.state.is_plan_mode());

    app.apply_session_projection(&projection);

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Chat);
    assert!(!app.state.is_plan_mode());
}

#[tokio::test]
async fn compress_survives_restart_and_applies_before_the_next_run() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let config = SessionConfig::with_id(temp.path(), "compress-restart");
    let memory = cersei_memory::JsonlSessionStore::with_cwd(config.dir.clone(), &config.cwd);
    memory
        .append_entries(
            &config.id,
            cersei_memory::SessionAppendParent::Active,
            &[
                cersei_memory::SessionAppendItem::Message(Message::user("old task ".repeat(2_000))),
                cersei_memory::SessionAppendItem::Message(Message::assistant(
                    "old answer ".repeat(1_000),
                )),
                cersei_memory::SessionAppendItem::RunLifecycle(
                    cersei_memory::SessionRunLifecycle {
                        run_id: "run-old".to_string(),
                        status: cersei_memory::RunLifecycleStatus::Completed,
                        prompt_command_id: Some("prompt-old".to_string()),
                        started_at: None,
                        cancelled_at: None,
                        completed_at: Some("2026-07-10T00:00:00.000Z".to_string()),
                    },
                ),
            ],
        )
        .await
        .expect("old completed task should persist");

    let mut first = App::new_with_session_config(EventHandler::new_for_test(), config.clone());
    attach_deterministic_agent(&mut first, memory.clone());
    first.submit_prompt(prompt_submission("/compress"));
    let event = tokio::time::timeout(Duration::from_secs(1), first.events.next())
        .await
        .expect("compression queue event should arrive")
        .expect("event channel should remain open");
    first
        .handle_event(event)
        .await
        .expect("queue event should apply");
    let intent_id = first
        .state
        .checkpoint
        .latest()
        .and_then(|notice| notice.intent_id.clone())
        .expect("durable queued intent should be visible");
    drop(first);

    let mut restarted = App::new_with_session_config(EventHandler::new_for_test(), config.clone());
    let restarted_memory =
        cersei_memory::JsonlSessionStore::with_cwd(config.dir.clone(), &config.cwd);
    attach_deterministic_agent(&mut restarted, restarted_memory.clone());
    restarted
        .resume_session(cersei_types::SessionInfo {
            id: config.id.clone(),
            path: None,
            cwd: Some(config.cwd.clone()),
            created_at: chrono::Utc::now(),
            updated_at: chrono::Utc::now(),
            title: "Compression restart".to_string(),
            message_count: 2,
            model: Some("deterministic".to_string()),
        })
        .await
        .expect("production resume should start");
    let event = tokio::time::timeout(Duration::from_secs(1), restarted.events.next())
        .await
        .expect("session resume event should arrive")
        .expect("event channel should remain open");
    restarted
        .handle_event(event)
        .await
        .expect("production resume event should apply");
    assert_eq!(
        restarted
            .state
            .checkpoint
            .active()
            .and_then(|notice| notice.intent_id.as_deref()),
        Some(intent_id.as_str())
    );

    restarted.submit_prompt(prompt_submission("new task"));
    drain_until_idle(&mut restarted).await;
    let transcript = restarted_memory
        .load_transcript(&config.id)
        .await
        .expect("completed transcript should load");
    let compaction_index = transcript
        .entries
        .iter()
        .position(|entry| entry.compaction().is_some())
        .expect("compaction should persist");
    let user_index = transcript
        .entries
        .iter()
        .position(|entry| {
            entry
                .message()
                .is_some_and(|message| message.display_text() == "new task")
        })
        .expect("new user message should persist");
    let prompt_index = transcript
        .entries
        .iter()
        .position(|entry| {
            entry
                .prompt_command()
                .is_some_and(|command| command.text == "new task")
        })
        .expect("prompt command should persist");
    let run_index = transcript
        .entries
        .iter()
        .position(|entry| {
            entry
                .run_lifecycle()
                .is_some_and(|run| run.run_id != "run-old")
        })
        .expect("new run should persist");
    assert!(compaction_index < user_index && user_index < prompt_index && prompt_index < run_index);
    let compaction = transcript.entries[compaction_index]
        .compaction()
        .expect("compaction entry");
    let details = compaction.details.expect("compaction metadata");
    assert_eq!(
        details.origin,
        Some(cersei_memory::SessionCompactionOrigin::ManualQueued)
    );
    assert_eq!(details.source_run_id.as_deref(), Some("run-old"));
    assert!(transcript.entries.iter().any(|entry| {
        entry.compression_intent().is_some_and(|intent| {
            intent.intent_id == intent_id
                && intent.status == cersei_memory::CompressionIntentStatus::Applied
        })
    }));

    let mut restored = App::new_with_session_config(EventHandler::new_for_test(), config.clone());
    restored
        .resume_session(cersei_types::SessionInfo {
            id: config.id.clone(),
            path: None,
            cwd: Some(config.cwd.clone()),
            created_at: chrono::Utc::now(),
            updated_at: chrono::Utc::now(),
            title: "Compression restart".to_string(),
            message_count: transcript.entries.len(),
            model: Some("deterministic".to_string()),
        })
        .await
        .expect("second production resume should start");
    let event = tokio::time::timeout(Duration::from_secs(1), restored.events.next())
        .await
        .expect("second session resume event should arrive")
        .expect("event channel should remain open");
    restored
        .handle_event(event)
        .await
        .expect("second production resume event should apply");
    let visible_text = restored
        .state
        .transcript
        .turns
        .iter()
        .map(crate::state::Turn::text_content)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(visible_text.contains("old task old task"));
    assert!(visible_text.contains("old answer old answer"));
    assert!(visible_text.contains("new task"));
    assert!(!visible_text.contains("[CONTINUATION_CHECKPOINT]"));

    let notices = restored
        .state
        .transcript
        .turns
        .iter()
        .flat_map(|turn| &turn.parts)
        .filter_map(|part| match part {
            crate::state::TurnPart::Checkpoint(notice)
                if notice.intent_id.as_deref() == Some(intent_id.as_str())
                    || notice.origin == cersei_memory::SessionCompactionOrigin::ManualQueued =>
            {
                Some(notice)
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(notices.len(), 1, "notices: {notices:#?}");

    let active_leaf = restarted_memory
        .active_leaf_target(&config.id)
        .await
        .expect("active leaf should load");
    let compressed_projection = restarted_memory
        .project_session(&config.id, active_leaf)
        .await
        .expect("compressed projection should reload");
    assert!(
        compressed_projection
            .model_messages
            .iter()
            .all(|message| !message.display_text().starts_with("old task")
                && !message.display_text().starts_with("old answer"))
    );
}

#[tokio::test]
async fn compress_waits_for_durable_queue_before_success_or_next_task() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent(&mut app);

    app.submit_prompt(prompt_submission("/compress"));

    assert!(app.pending_compression_queue.is_some());
    assert!(app.state.checkpoint.latest().is_none());
    assert_eq!(app.state.view.status, "Saving compression request...");

    app.submit_prompt(prompt_submission("next task"));
    assert_eq!(app.state.prompt.text(), "next task");
    assert!(!app.session.is_streaming());

    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("queue persistence event should arrive")
        .expect("event channel should stay open");
    app.handle_event(event).await.expect("event should apply");

    assert!(app.pending_compression_queue.is_none());
    assert_eq!(
        app.state.checkpoint.latest().map(|notice| notice.phase),
        Some(cersei_agent::HistoryCheckpointPhase::Queued)
    );
    assert_eq!(
        app.state.view.status,
        "Context will be compressed before the next task"
    );

    let checkpoint_notices = app
        .state
        .transcript
        .turns
        .iter()
        .flat_map(|turn| &turn.parts)
        .filter(|part| matches!(part, crate::state::TurnPart::Checkpoint(_)))
        .count();
    assert_eq!(checkpoint_notices, 1);
    assert!(
        app.state
            .transcript
            .turns
            .iter()
            .flat_map(|turn| &turn.parts)
            .all(|part| !matches!(
                part,
                crate::state::TurnPart::Text(text)
                    if text.contains("Context will be compressed before the next task")
            ))
    );
}

#[tokio::test]
async fn compress_queue_failure_is_visible_without_queued_state() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let agent = cersei_agent::Agent::builder()
        .provider(NoopProvider)
        .session_id(app.session_config.id.clone())
        .build()
        .expect("agent without memory should build");
    app.session.attach_agent(Arc::new(agent));

    app.submit_prompt(prompt_submission("/compact"));
    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("queue failure event should arrive")
        .expect("event channel should stay open");
    app.handle_event(event).await.expect("event should apply");

    assert!(app.pending_compression_queue.is_none());
    assert!(app.state.checkpoint.latest().is_none());
    assert_eq!(app.state.view.status, "Compression not queued");
    assert!(app.state.transcript.turns.iter().any(|turn| {
        turn.text_content()
            .contains("Error queuing context compression")
    }));
}

#[tokio::test]
async fn queued_compression_escape_cancels_durably_and_blocks_prompts_while_persisting() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let config = SessionConfig::with_id(temp.path(), "cancel-queued-compression");
    let memory = cersei_memory::JsonlSessionStore::with_cwd(config.dir.clone(), &config.cwd);
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), config.clone());
    attach_noop_agent_with_memory(&mut app, memory.clone());

    app.submit_prompt(prompt_submission("/compress"));
    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("compression queue event should arrive")
        .expect("event channel should remain open");
    app.handle_event(event)
        .await
        .expect("queue event should apply");

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .expect("escape should start cancellation");
    assert!(app.pending_compression_cancel.is_some());
    assert_eq!(app.state.view.status, "Cancelling context compression...");
    app.submit_prompt(prompt_submission("must wait"));
    assert_eq!(app.state.prompt.text(), "must wait");
    assert!(!app.session.is_streaming());
    assert_eq!(
        app.state.view.status,
        "Waiting for compression cancellation persistence..."
    );

    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("compression cancellation event should arrive")
        .expect("event channel should remain open");
    app.handle_event(event)
        .await
        .expect("cancellation event should apply");

    assert!(app.pending_compression_cancel.is_none());
    assert!(app.state.checkpoint.active().is_none());
    assert_eq!(
        app.state.checkpoint.latest().map(|notice| notice.phase),
        Some(cersei_agent::HistoryCheckpointPhase::Cancelled)
    );
    assert_eq!(app.state.view.status, "Context compression cancelled");
    let projection = memory
        .project_session(
            &config.id,
            memory
                .active_leaf_target(&config.id)
                .await
                .expect("active leaf should load"),
        )
        .await
        .expect("cancelled projection should load");
    assert!(projection.pending_compression_intents.is_empty());
}

#[tokio::test]
async fn queued_compression_cancellation_persistence_failure_is_visible_and_unblocked() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent_with_memory(
        &mut app,
        LifecycleStatusFailMemory::compression_cancel_failure(),
    );

    app.submit_prompt(prompt_submission("/compress"));
    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("compression queue event should arrive")
        .expect("event channel should remain open");
    app.handle_event(event)
        .await
        .expect("queue event should apply");
    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .expect("escape should start cancellation");
    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("compression cancellation failure should arrive")
        .expect("event channel should remain open");
    app.handle_event(event)
        .await
        .expect("cancellation failure should apply");

    assert!(app.pending_compression_cancel.is_none());
    assert_eq!(app.state.view.status, "Compression cancellation failed");
    assert_eq!(
        app.state.checkpoint.active().map(|notice| notice.phase),
        Some(cersei_agent::HistoryCheckpointPhase::Queued)
    );
    assert!(app.state.transcript.turns.iter().any(|turn| {
        turn.text_content()
            .contains("forced compression cancellation failure")
    }));
}

#[tokio::test]
async fn restarted_queued_compression_cancels_through_production_resume() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let config = SessionConfig::with_id(temp.path(), "restart-then-cancel-compression");
    let memory = cersei_memory::JsonlSessionStore::with_cwd(config.dir.clone(), &config.cwd);
    let mut first = App::new_with_session_config(EventHandler::new_for_test(), config.clone());
    attach_noop_agent_with_memory(&mut first, memory.clone());
    first.submit_prompt(prompt_submission("/compress"));
    let event = tokio::time::timeout(Duration::from_secs(1), first.events.next())
        .await
        .expect("compression queue event should arrive")
        .expect("event channel should remain open");
    first
        .handle_event(event)
        .await
        .expect("queue event should apply");
    drop(first);

    let mut restarted = App::new_with_session_config(EventHandler::new_for_test(), config.clone());
    attach_noop_agent_with_memory(&mut restarted, memory.clone());
    restarted
        .resume_session(cersei_types::SessionInfo {
            id: config.id.clone(),
            path: None,
            cwd: Some(config.cwd.clone()),
            created_at: chrono::Utc::now(),
            updated_at: chrono::Utc::now(),
            title: "Restart cancellation".to_string(),
            message_count: 0,
            model: None,
        })
        .await
        .expect("production resume should start");
    let event = tokio::time::timeout(Duration::from_secs(1), restarted.events.next())
        .await
        .expect("resume event should arrive")
        .expect("event channel should remain open");
    restarted
        .handle_event(event)
        .await
        .expect("resume event should apply");
    assert!(restarted.state.checkpoint.active().is_some());

    restarted
        .handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .expect("restored intent should accept escape cancellation");
    let event = tokio::time::timeout(Duration::from_secs(1), restarted.events.next())
        .await
        .expect("cancellation event should arrive")
        .expect("event channel should remain open");
    restarted
        .handle_event(event)
        .await
        .expect("cancellation event should apply");
    assert!(restarted.state.checkpoint.active().is_none());
    assert_eq!(
        restarted
            .state
            .checkpoint
            .latest()
            .map(|notice| notice.phase),
        Some(cersei_agent::HistoryCheckpointPhase::Cancelled)
    );
}

#[tokio::test]
async fn already_resolved_compression_cancel_reconciles_without_stuck_intent_or_footer() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let config = SessionConfig::with_id(temp.path(), "resolved-compression-cancel");
    let memory = cersei_memory::JsonlSessionStore::with_cwd(config.dir.clone(), &config.cwd);
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), config.clone());
    attach_noop_agent_with_memory(&mut app, memory.clone());
    app.submit_prompt(prompt_submission("/compress"));
    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("compression queue event should arrive")
        .expect("event channel should remain open");
    app.handle_event(event)
        .await
        .expect("queue event should apply");
    let intent_id = app
        .queued_manual_compression_intent_id()
        .expect("queued intent should be visible");
    memory
        .terminalize_compression_intent(
            &config.id,
            &cersei_memory::SessionCompressionIntent::cancelled(
                intent_id.clone(),
                Some("resolved elsewhere".to_string()),
            ),
        )
        .await
        .expect("external resolution should persist");

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .expect("escape should reconcile the stale queued UI");
    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("reconciliation event should arrive")
        .expect("event channel should remain open");
    app.handle_event(event)
        .await
        .expect("reconciliation event should apply");

    assert!(app.pending_compression_cancel.is_none());
    assert!(app.state.checkpoint.active().is_none());
    assert_eq!(
        app.state.view.status,
        "Context compression request already resolved"
    );
    let checkpoint_notices = app
        .state
        .transcript
        .turns
        .iter()
        .flat_map(|turn| &turn.parts)
        .filter(|part| {
            matches!(part, crate::state::TurnPart::Checkpoint(notice) if notice.intent_id.as_deref() == Some(intent_id.as_str()))
        })
        .count();
    assert_eq!(checkpoint_notices, 1);
}
