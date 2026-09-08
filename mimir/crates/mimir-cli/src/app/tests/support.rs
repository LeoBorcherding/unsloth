use super::super::*;
pub(super) use crate::plan::PlanDocument;
pub(super) use crate::session::{ActiveStreamKind, QueuedFollowUp};

pub(super) use crate::state::{PlanActionChooser, TurnPart};
pub(super) use mimir_agent::events::{
    PlanEvent, RunEvent, SessionEvent, StreamEvent, ToolEvent, UsageEvent,
};
pub(super) use mimir_tools::{ToolDisplayKind, ToolOutputProfile, ToolPresentation};
pub(super) use mimir_types::{
    ImageSource, Message, PlanDeliveryStage, PlanProposal, PlanTab, StopReason, Usage,
};
pub(super) use ratatui::termina::{
    Event as TerminalEvent, WindowSize,
    event::{
        KeyCode, KeyEvent, KeyEventKind, Modifiers as KeyModifiers, MouseButton, MouseEvent,
        MouseEventKind,
    },
};
pub(super) use ratatui_textarea::DataCursor;
pub(super) use serde_json::json;
pub(super) use std::path::PathBuf;
pub(super) use std::sync::Arc;
pub(super) use std::time::{Duration, Instant};

pub(super) fn seed_openrouter_catalog(store: &crate::config::ConfigStore, model: &str) {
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
            r#"{{"providers":{{"openrouter":{{"id":"openrouter","name":"OpenRouter","env":["OPENROUTER_API_KEY"],"api":"https://openrouter.ai/api/v1","models":{{"{model}":{{"name":"OpenRouter Test","reasoning":false,"tool_call":true,"modalities":{{"input":["text"],"output":["text"]}},"limit":{{"context":128000,"output":8192}}}}}}}}}},"models":{{}}}}"#
        ),
    )
    .expect("openrouter catalog should be written");
}

pub(super) fn test_image_source(data: &str) -> ImageSource {
    ImageSource::base64("image/png", data, None)
}

pub(super) fn instruction_file(
    path: PathBuf,
    scope: InstructionScope,
) -> mimir_memory::instructions::InstructionFileInfo {
    mimir_memory::instructions::InstructionFileInfo {
        path,
        scope,
        content: "rules".to_string(),
        mtime: 0,
    }
}

pub(super) struct NoopProvider;
#[derive(Debug, Default)]
pub(super) struct RecordedCompletionRequest {
    pub(super) instructions: String,
    pub(super) tool_names: Vec<String>,
    pub(super) submit_schema: Option<serde_json::Value>,
    pub(super) messages: Vec<Message>,
}

pub(super) struct RecordingProvider {
    pub(super) request: Arc<std::sync::Mutex<Option<RecordedCompletionRequest>>>,
}

#[async_trait::async_trait]
impl mimir_provider::Provider for NoopProvider {
    fn name(&self) -> &'static str {
        "noop"
    }

    fn context_window(&self, _: &str) -> u64 {
        4096
    }

    fn capabilities(&self, _: &str) -> mimir_provider::ProviderCapabilities {
        mimir_provider::ProviderCapabilities::default()
    }

    async fn complete(
        &self,
        _: mimir_provider::CompletionRequest,
    ) -> mimir_types::Result<mimir_provider::CompletionStream> {
        Err(mimir_types::MimirError::Provider(
            "noop provider should not run".to_string(),
        ))
    }
}

#[async_trait::async_trait]
impl mimir_provider::Provider for RecordingProvider {
    fn name(&self) -> &'static str {
        "recording"
    }

    fn context_window(&self, _: &str) -> u64 {
        128_000
    }

    fn capabilities(&self, _: &str) -> mimir_provider::ProviderCapabilities {
        mimir_provider::ProviderCapabilities::default()
    }

    async fn complete(
        &self,
        request: mimir_provider::CompletionRequest,
    ) -> mimir_types::Result<mimir_provider::CompletionStream> {
        let recorded = RecordedCompletionRequest {
            instructions: [
                request.instructions.stable.as_deref(),
                request.instructions.request_local.as_deref(),
            ]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .join("\n\n"),
            tool_names: request.tools.iter().map(|tool| tool.name.clone()).collect(),
            submit_schema: request
                .tools
                .iter()
                .find(|tool| tool.name == mimir_tools::tool_names::SUBMIT)
                .map(|tool| tool.input_schema.clone()),
            messages: request.messages,
        };
        *self
            .request
            .lock()
            .expect("recorded request mutex should not be poisoned") = Some(recorded);
        Err(mimir_types::MimirError::Provider(
            "recording provider stops after capturing request".to_string(),
        ))
    }
}

pub(super) struct PendingProvider;

pub(super) struct AskUserProvider {
    pub(super) calls: Arc<std::sync::atomic::AtomicUsize>,
}

#[async_trait::async_trait]
impl mimir_provider::Provider for PendingProvider {
    fn name(&self) -> &'static str {
        "pending"
    }

    fn context_window(&self, _: &str) -> u64 {
        128_000
    }

    fn capabilities(&self, _: &str) -> mimir_provider::ProviderCapabilities {
        mimir_provider::ProviderCapabilities::default()
    }

    async fn complete(
        &self,
        _: mimir_provider::CompletionRequest,
    ) -> mimir_types::Result<mimir_provider::CompletionStream> {
        std::future::pending().await
    }
}

#[async_trait::async_trait]
impl mimir_provider::Provider for AskUserProvider {
    fn name(&self) -> &'static str {
        "ask-user"
    }

    fn context_window(&self, _: &str) -> u64 {
        128_000
    }

    fn capabilities(&self, _: &str) -> mimir_provider::ProviderCapabilities {
        mimir_provider::ProviderCapabilities {
            streaming: true,
            tool_use: true,
            system_prompt: true,
            ..Default::default()
        }
    }

    async fn complete(
        &self,
        _: mimir_provider::CompletionRequest,
    ) -> mimir_types::Result<mimir_provider::CompletionStream> {
        let call = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if call > 0 {
            return std::future::pending().await;
        }

        let input = json!({
            "questions": [{
                "id": "provider",
                "prompt": "Which provider?",
                "options": [
                    {"label": "Both", "description": "Cover both providers."},
                    {"label": "RunPod", "description": "RunPod only."}
                ]
            }]
        });
        let (tx, rx) = tokio::sync::mpsc::channel(8);
        for event in [
            mimir_types::StreamEvent::MessageStart {
                id: "response-1".to_string(),
                model: "test-model".to_string(),
            },
            mimir_types::StreamEvent::ContentBlockStart {
                index: 0,
                block_type: "tool_use".to_string(),
                id: Some("ask-1".to_string()),
                name: Some(mimir_tools::tool_names::ASK_USER.to_string()),
                provider_data: serde_json::Value::Null,
            },
            mimir_types::StreamEvent::InputJsonDelta {
                index: 0,
                partial_json: input.to_string(),
            },
            mimir_types::StreamEvent::ContentBlockStop { index: 0 },
            mimir_types::StreamEvent::MessageDelta {
                stop_reason: Some(StopReason::ToolUse),
                usage: Some(Usage::default()),
            },
            mimir_types::StreamEvent::MessageStop,
        ] {
            tx.send(event)
                .await
                .expect("ask_user provider stream should stay open");
        }
        drop(tx);
        Ok(mimir_provider::CompletionStream::new(rx))
    }
}

pub(super) fn cancelled_output() -> Box<mimir_agent::AgentOutput> {
    Box::new(mimir_agent::AgentOutput {
        message: Message::assistant(""),
        usage: Usage::default(),
        stop_reason: StopReason::Cancelled,
        turns: 1,
        tool_calls: Vec::new(),
        execution: mimir_agent::ExecutionController::new(None)
            .finish(mimir_agent::ExecutionTerminalCause::UserCancelled),

        goal_completion: None,
    })
}

pub(super) fn submitted_plan(name: &str) -> PlanProposal {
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

pub(super) fn in_progress_status(step: &str) -> mimir_tools::status_update::StatusItem {
    mimir_tools::status_update::StatusItem {
        step: step.to_string(),
        active_form: step.to_string(),
        status: mimir_tools::status_update::StatusItemStatus::InProgress,
        blocked_by: vec![],
    }
}

pub(super) fn prompt_submission(text: &str) -> crate::state::SubmittedPrompt {
    crate::state::SubmittedPrompt::new(text.to_string(), Vec::new(), Vec::new())
}

pub(super) fn text_only_connection() -> crate::llm::connection::Connection {
    let provider = mimir_provider::registry::ProviderSpec {
        id: "text-only".to_string(),
        name: "Text Only".to_string(),
        base_url: "http://localhost".to_string(),
        api_format: mimir_provider::registry::ApiFormat::OpenAiChatCompletions,
        credential_kind: mimir_provider::registry::CredentialKind::ApiKey,
        auth: mimir_provider::registry::AuthRequirement::None,
        env_keys: Vec::new(),
        headers: Vec::new(),
        cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
        cache_hints_configured: false,
        default_model: "text-only-model".to_string(),
        models: vec![mimir_provider::registry::ModelSpec {
            context_window: Some(128_000),
            ..mimir_provider::registry::ModelSpec::new("text-only-model")
        }],
    };
    crate::llm::connection::ConnectionDraft::new(
        provider,
        mimir_provider::registry::AuthStore::no_credentials(),
    )
    .with_model("text-only-model")
    .expect("text-only test connection should resolve")
}

pub(super) fn reasoning_connection(
    thinking_level_map: Option<mimir_provider::registry::ThinkingLevelMap>,
) -> crate::llm::connection::Connection {
    let mut model = mimir_provider::registry::ModelSpec::new("reasoning-model");
    model.capabilities.thinking = true;
    model.thinking_level_map = thinking_level_map;
    let provider = mimir_provider::registry::ProviderSpec {
        id: "reasoning".to_string(),
        name: "Reasoning".to_string(),
        base_url: "http://localhost".to_string(),
        api_format: mimir_provider::registry::ApiFormat::OpenAiChatCompletions,
        credential_kind: mimir_provider::registry::CredentialKind::ApiKey,
        auth: mimir_provider::registry::AuthRequirement::None,
        env_keys: Vec::new(),
        headers: Vec::new(),
        cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
        cache_hints_configured: false,
        default_model: "reasoning-model".to_string(),
        models: vec![model],
    };
    crate::llm::connection::ConnectionDraft::new(
        provider,
        mimir_provider::registry::AuthStore::no_credentials(),
    )
    .with_model("reasoning-model")
    .expect("reasoning test connection should resolve")
}

pub(super) fn empty_agent_output() -> mimir_agent::AgentOutput {
    mimir_agent::AgentOutput {
        message: Message::assistant(""),
        usage: Usage::default(),
        stop_reason: StopReason::EndTurn,
        turns: 0,
        tool_calls: Vec::new(),
        execution: mimir_agent::ExecutionController::new(None)
            .finish(mimir_agent::ExecutionTerminalCause::Completed),

        goal_completion: None,
    }
}

pub(super) fn complete_agent_turn(app: &mut App) {
    app.handle_agent_event(Some(SessionEvent::Run(RunEvent::Complete(Box::new(
        empty_agent_output(),
    )))));
}

pub(super) async fn handle_observed_agent_event(app: &mut App, event: SessionEvent) {
    let agent = app
        .controller()
        .host_for_test()
        .session
        .agent()
        .expect("observed test event requires an attached agent");
    agent.event_emitter().emit(event.clone());
    agent.observation_broker().drain().await;
    let plan = match &event {
        SessionEvent::Plan(PlanEvent::Submitted { id, .. } | PlanEvent::Updated { id, .. }) => {
            app.controller()
                .host_for_test()
                .observed_plan_document(id)
                .await
        }
        _ => None,
    };
    app.handle_agent_event_for_stream(Some(ActiveStreamKind::AgentTurn), Some(event), plan);
}

pub(super) async fn handle_next_app_event(app: &mut App) {
    let event = app.events.next().await.unwrap();
    app.handle_event(event).await.unwrap();
}

pub(super) async fn open_sessions_and_wait(app: &mut App) {
    app.open_sessions();
    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("sessions event should arrive")
        .expect("event channel should stay open");
    app.handle_event(event).await.unwrap();
}

pub(super) fn attach_noop_agent(app: &mut App) {
    attach_noop_agent_with_memory(app, app.memory.clone());
}

pub(super) fn attach_noop_agent_with_memory(
    app: &mut App,
    memory: mimir_memory::JsonlSessionStore,
) {
    let tool_view = app.controller().host_for_test().tool_catalog.view();
    let agent = mimir_agent::Agent::builder()
        .provider(NoopProvider)
        .tool_catalog(tool_view)
        .shared_memory(Arc::new(memory))
        .session_id(app.session.config.id.clone())
        .observation_broker(
            app.controller().host_for_test().observation_broker(),
            app.session.config.id.clone(),
            None,
        )
        .working_dir(app.session.config.cwd.clone())
        .build()
        .expect("noop agent should build");
    app.controller().attach_test_agent(Arc::new(agent));
    app.session = app.controller().presentation().as_ref().clone();
    app.controller()
        .host_for_test()
        .session
        .set_mode(app.session_mode());
}

pub(super) fn attach_recording_agent(
    app: &mut App,
    request: Arc<std::sync::Mutex<Option<RecordedCompletionRequest>>>,
) {
    attach_recording_agent_with_memory(app, request, app.memory.clone());
}

pub(super) fn attach_recording_agent_with_memory(
    app: &mut App,
    request: Arc<std::sync::Mutex<Option<RecordedCompletionRequest>>>,
    memory: mimir_memory::JsonlSessionStore,
) {
    let tool_view = crate::agent::tools::tool_view_for_agent(
        &app.controller().host_for_test().tool_catalog,
        false,
        false,
        false,
        None,
        false,
        false,
    );
    let agent = mimir_agent::Agent::builder()
        .provider(RecordingProvider { request })
        .tool_catalog(tool_view)
        .shared_memory(Arc::new(memory))
        .session_id(app.session.config.id.clone())
        .observation_broker(
            app.controller().host_for_test().observation_broker(),
            app.session.config.id.clone(),
            None,
        )
        .working_dir(app.session.config.cwd.clone())
        .build()
        .expect("recording agent should build");
    app.controller().attach_test_agent(Arc::new(agent));
    app.session = app.controller().presentation().as_ref().clone();
    app.controller()
        .host_for_test()
        .session
        .set_mode(app.session_mode());
}

pub(super) fn attach_pending_agent_with_memory(
    app: &mut App,
    memory: mimir_memory::JsonlSessionStore,
) {
    let agent = mimir_agent::Agent::builder()
        .provider(PendingProvider)
        .shared_memory(Arc::new(memory))
        .session_id(app.session.config.id.clone())
        .observation_broker(
            app.controller().host_for_test().observation_broker(),
            app.session.config.id.clone(),
            None,
        )
        .working_dir(app.session.config.cwd.clone())
        .build()
        .expect("pending agent should build");
    app.controller().attach_test_agent(Arc::new(agent));
    app.session = app.controller().presentation().as_ref().clone();
    app.controller()
        .host_for_test()
        .session
        .set_mode(app.session_mode());
}

pub(super) fn attach_ask_user_agent(app: &mut App, calls: Arc<std::sync::atomic::AtomicUsize>) {
    let catalog = mimir_tools::ToolCatalog::new();
    catalog
        .add(
            mimir_tools::ToolOwner::new("mimir.cli.test"),
            Arc::new(mimir_tools::ask_user::AskUserQuestionTool),
        )
        .expect("ask_user should register");
    let agent = mimir_agent::Agent::builder()
        .provider(AskUserProvider { calls })
        .tool_catalog(catalog.view())
        .session_id(app.session.config.id.clone())
        .observation_broker(
            app.controller().host_for_test().observation_broker(),
            app.session.config.id.clone(),
            None,
        )
        .working_dir(app.session.config.cwd.clone())
        .build()
        .expect("ask_user agent should build");
    app.controller().attach_test_agent(Arc::new(agent));
    app.session = app.controller().presentation().as_ref().clone();
    app.controller()
        .host_for_test()
        .session
        .set_mode(app.session_mode());
}

pub(super) fn completed_subagent_snapshot(
    id: &str,
    description: &str,
) -> crate::subagents::runs::SubagentSnapshot {
    crate::subagents::runs::SubagentSnapshot {
        attempt: 1,
        id: id.to_string(),
        agent: "explore".to_string(),
        model: None,
        description: description.to_string(),

        continued: false,
        status: crate::subagents::runs::SubagentStatus::Completed,
        background: true,
        parent_invocation_id: None,
        turns: 3,
        timeout: None,
        remaining: None,
        phase: "reserve".to_string(),
        tool_uses: 2,
        tokens: 1_024,
        context_percent: 12.0,
        compactions: 0,
        elapsed: Duration::from_secs(2),
        activity: "completed".to_string(),
    }
}

pub(super) fn assert_registered_plan_artifact(app: &App, document: &PlanDocument, name: &str) {
    let artifact = app
        .controller()
        .host_for_test()
        .session
        .plan_artifact()
        .expect("plan artifact should register on the agent runtime");
    assert_eq!(artifact.path(), document.path.as_path());
    assert_eq!(artifact.name(), Some(name));
}
pub(super) fn set_plan_lifecycle(app: &mut App, status: mimir_memory::PlanLifecycleStatus) {
    let document = app
        .state
        .plan
        .document()
        .expect("plan document should exist before setting lifecycle");
    app.state.plan.set_lifecycle(document.lifecycle(
        status,
        mimir_memory::PlanNoticeKind::Submitted,
        None,
    ));
}

pub(super) fn transcript_with_plan_lifecycle(
    document: &PlanDocument,
    status: mimir_memory::PlanLifecycleStatus,
) -> mimir_memory::SessionTranscript {
    mimir_memory::SessionTranscript {
        header: None,
        entries: vec![
            mimir_memory::SessionEntry::new_message(
                "root".to_string(),
                None,
                "2026-06-24T12:00:00.000Z".to_string(),
                Message::user("root"),
            ),
            mimir_memory::SessionEntry::new_plan_lifecycle(
                "plan".to_string(),
                Some("root".to_string()),
                "2026-06-24T12:00:01.000Z".to_string(),
                document.lifecycle(status, mimir_memory::PlanNoticeKind::Submitted, None),
            ),
        ],
        path: None,
    }
}

pub(super) fn restore_plan_for_document(
    app: &mut App,
    document: &PlanDocument,
    status: mimir_memory::PlanLifecycleStatus,
) -> color_eyre::Result<()> {
    let transcript = transcript_with_plan_lifecycle(document, status);
    let projection = mimir_memory::SessionProjectionSnapshot::from_transcript(
        &app.session.config.id,
        0,
        &transcript,
        &mimir_memory::SessionLeafTarget::Entry("plan".to_string()),
    )?;
    app.restore_plan_for_session(projection.plan_lifecycle);
    Ok(())
}

pub(super) fn restore_without_plan_lifecycle(app: &mut App) {
    app.restore_plan_for_session(None);
}

pub(super) fn open_plan_review(app: &mut App) {
    app.state.set_input_mode(crate::state::InputMode::Plan);
    app.session.mode = mimir_agent::SessionMode::Plan;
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

pub(super) async fn handle_next_session_event(app: &mut App, reason: &str) {
    let update = tokio::time::timeout(Duration::from_secs(2), app.updates.recv())
        .await
        .expect(reason);
    app.handle_session_update(update).await;
}

pub(super) async fn drain_until_idle(app: &mut App) {
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while app.controller().is_busy() || app.state.view.is_streaming {
        assert!(
            std::time::Instant::now() < deadline,
            "session stream should finish"
        );
        handle_next_session_event(app, "session stream should emit events").await;
    }
}

pub(super) async fn drain_until_stream_cancelled(app: &mut App) {
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while app.controller().is_busy() {
        assert!(
            std::time::Instant::now() < deadline,
            "cancelled stream should finish"
        );
        handle_next_session_event(app, "cancelled stream should emit events").await;
    }
}

pub(super) async fn wait_for_active_session_entry(app: &mut App) {
    tokio::time::timeout(Duration::from_secs(1), async {
        while app.session.stream_kind != Some(crate::session::ActiveStreamKind::AgentTurn)
            || !matches!(
                app.controller().active_leaf_target().await.unwrap(),
                mimir_memory::SessionLeafTarget::Entry(_)
            )
        {
            let update = app.updates.recv().await.expect("session should stay open");
            app.handle_session_update(Ok(update)).await;
        }
    })
    .await
    .expect("session execution should start after prompt persistence");
}

pub(super) fn write_test_png(path: &std::path::Path) {
    let image = image::DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(
        2,
        2,
        image::Rgba([0, 255, 0, 255]),
    ));
    image
        .save_with_format(path, image::ImageFormat::Png)
        .expect("test image should be written");
}

pub(super) async fn finish_loading(app: &mut App) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while app.pending_transition.is_some() {
            let event = app.events.next().await.unwrap();
            app.handle_event(event).await.unwrap();
        }
    })
    .await
    .expect("loading task should finish");
}

// Drive the same durable acceptance event the TUI receives without blocking its input loop.
pub(super) async fn enqueue_realtime_follow_up(
    app: &mut App,
    prompt: crate::state::SubmittedPrompt,
) {
    app.enqueue_realtime_follow_up(prompt);
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let update = app.updates.recv().await.expect("follow-up update");
            let accepted = matches!(
                update.1,
                crate::runtime::controller::SessionUpdate::FollowUpAccepted { .. }
            );
            app.apply_session_update(Ok(update)).await;
            if accepted {
                break;
            }
        }
    })
    .await
    .expect("follow-up should become durable");
}
