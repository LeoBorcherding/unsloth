use super::*;
use crate::runtime::{RuntimeHost, SessionFrontend, SessionHostOpen};
use mimir_agent::{RunInput, SessionMode};
use mimir_plugin::session_control::SessionControl;
use mimir_provider::{
    CompletionRequest, CompletionStream,
    catalog::{InvocationContext, ModelDescriptor, ProviderFactory},
};
use std::sync::{Arc, Mutex};

struct Factory {
    models: Mutex<Result<Vec<ModelDescriptor>, String>>,
    requests: tokio::sync::mpsc::UnboundedSender<CompletionRequest>,
    release: Arc<tokio::sync::Semaphore>,
    discovery_gate: Mutex<Option<Arc<tokio::sync::Semaphore>>>,
}

#[async_trait::async_trait]
impl ProviderFactory for Factory {
    async fn discover(&self) -> mimir_types::Result<Vec<ModelDescriptor>> {
        let gate = self.discovery_gate.lock().unwrap().clone();
        if let Some(gate) = gate {
            gate.acquire().await.unwrap().forget();
        }
        self.models
            .lock()
            .unwrap()
            .clone()
            .map_err(mimir_types::MimirError::Provider)
    }
    async fn start(
        &self,
        request: CompletionRequest,
        _: InvocationContext,
    ) -> mimir_types::Result<CompletionStream> {
        self.requests.send(request.clone()).unwrap();
        self.release.acquire().await.unwrap().forget();
        let (sender, receiver) = tokio::sync::mpsc::channel(8);
        for event in [
            mimir_types::StreamEvent::MessageStart {
                id: "answer".into(),
                model: request.model,
            },
            mimir_types::StreamEvent::ContentBlockStart {
                index: 0,
                block_type: "text".into(),
                id: None,
                name: None,
                provider_data: serde_json::Value::Null,
            },
            mimir_types::StreamEvent::TextDelta {
                index: 0,
                text: "Readable saved answer".into(),
            },
            mimir_types::StreamEvent::ContentBlockStop { index: 0 },
            mimir_types::StreamEvent::MessageDelta {
                stop_reason: Some(mimir_types::StopReason::EndTurn),
                usage: None,
            },
            mimir_types::StreamEvent::MessageStop,
        ] {
            sender.send(event).await.unwrap();
        }
        Ok(CompletionStream::new(receiver))
    }
}

fn model(id: &str) -> ModelDescriptor {
    ModelDescriptor {
        id: id.into(),
        name: Some(id.into()),
        context_window: Some(32768),
        max_output_tokens: Some(512),
        capabilities: mimir_provider::ProviderCapabilities {
            streaming: true,
            thinking: true,
            ..Default::default()
        },
        thinking_level_map: Some(
            mimir_provider::registry::ThinkingLevelMap::from_effort_values(["low", "high"]),
        ),
        thinking_toggle: false,
        cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
    }
}

fn request(config: crate::session::SessionConfig) -> SessionHostOpen {
    SessionHostOpen {
        session_config: config,
        mode: SessionMode::Build,
        frontend: SessionFrontend::Headless,
        interactive: false,
        connection: None,
        resolve_default: true,
        mcp_servers: vec![],
        require_trace: false,
        tool_extensions: mimir_tools::Extensions::default(),
    }
}

struct Fixture {
    runtime: RuntimeHost,
    attachment: Arc<crate::runtime::session_registry::SessionAttachment>,
    config: crate::session::SessionConfig,
    factory: Arc<Factory>,
    registration: mimir_provider::catalog::ProviderRegistration,
    requests: tokio::sync::mpsc::UnboundedReceiver<CompletionRequest>,
}

async fn fixture(root: &std::path::Path) -> Fixture {
    let mut config = crate::session::SessionConfig::with_id(root, "live-model-inventory");
    config.dir = root.join("sessions");
    config.agent_dir = root.join("agent");
    config.default_provider = Some("external-fixture".into());
    config.default_model = Some("old".into());
    config.project_trusted = true;
    let runtime = RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
        SessionFrontend::Headless,
    );
    let (requests, receiver) = tokio::sync::mpsc::unbounded_channel();
    let factory = Arc::new(Factory {
        models: Mutex::new(Ok(vec![model("old")])),
        requests,
        release: Arc::new(tokio::sync::Semaphore::new(0)),
        discovery_gate: Mutex::new(None),
    });
    let registration = runtime
        .model_catalog()
        .register("external-owner", "external-fixture", factory.clone())
        .await
        .unwrap();
    config.model_catalog.0 = runtime.model_catalog().clone();
    let (attachment, _) = runtime
        .open_controller(request(config.clone()), false)
        .await
        .unwrap();
    Fixture {
        runtime,
        attachment,
        config,
        factory,
        registration,
        requests: receiver,
    }
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn refresh_changes_live_choices_without_replacing_agent_or_external_owner() {
    let temp = tempfile::tempdir().unwrap();
    let fixture = fixture(temp.path()).await;
    let controller = &fixture.attachment.controller;
    let session = fixture.runtime.current(&fixture.config.id).unwrap();
    let agent = controller
        .host
        .lock()
        .await
        .as_ref()
        .unwrap()
        .session()
        .agent()
        .unwrap();
    let generation = fixture
        .runtime
        .model_catalog()
        .model("external-fixture/old")
        .unwrap()
        .generation;
    let before = controller.configuration().selected;
    let mut changed = model("old");
    changed.name = Some("Updated display label".into());
    changed.thinking_level_map =
        Some(mimir_provider::registry::ThinkingLevelMap::from_effort_values(["low"]));
    *fixture.factory.models.lock().unwrap() = Ok(vec![changed, model("new")]);
    assert_eq!(
        session
            .models()
            .await
            .unwrap()
            .iter()
            .find(|provider| provider.id == "external-fixture")
            .unwrap()
            .models
            .len(),
        1
    );
    let catalog = session.refresh_models().await.unwrap();
    let models = &catalog
        .iter()
        .find(|provider| provider.id == "external-fixture")
        .unwrap()
        .models;
    assert_eq!(models.len(), 2);
    assert_eq!(models[0].name, "Updated display label");
    assert_eq!(models[0].context_window, Some(32768));
    assert_eq!(models[0].max_output_tokens, Some(512));
    assert!(
        matches!(&models[0].reasoning, api::ReasoningControl::Levels(levels) if levels == &["low"])
    );
    assert_eq!(
        fixture
            .runtime
            .model_catalog()
            .model("external-fixture/new")
            .unwrap()
            .generation,
        generation
    );
    assert!(Arc::ptr_eq(
        &agent,
        &controller
            .host
            .lock()
            .await
            .as_ref()
            .unwrap()
            .session()
            .agent()
            .unwrap()
    ));
    assert_eq!(
        controller.configuration().selected,
        before,
        "refresh must preserve the exact request override"
    );
    assert!(controller.configuration().settings.project_trusted);
    assert_eq!(controller.configuration().settings.cwd, temp.path());
    session
        .configure(api::ConfigurationChange {
            preserve_thinking: None,
            provider: None,
            model: Some("new".into()),
            reasoning: Some("low".into()),
            mode: None,
        })
        .await
        .unwrap();
    assert_eq!(
        session
            .state()
            .await
            .unwrap()
            .configuration
            .model
            .as_deref(),
        Some("new")
    );
    *fixture.factory.models.lock().unwrap() = Ok(vec![model("old")]);
    session.refresh_models().await.unwrap();
    let state = session.state().await.unwrap();
    assert_eq!(state.configuration.model.as_deref(), Some("new"));
    assert!(state.selection_unavailable.is_some());
    assert!(
        session
            .configure(api::ConfigurationChange {
                preserve_thinking: None,
                provider: None,
                model: None,
                reasoning: None,
                mode: None
            })
            .await
            .is_err()
    );
    *fixture.factory.models.lock().unwrap() = Ok(vec![model("new")]);
    session.refresh_models().await.unwrap();
    assert!(
        session
            .state()
            .await
            .unwrap()
            .selection_unavailable
            .is_some(),
        "rediscovery is not implicit retry"
    );
    let retried = session
        .configure(api::ConfigurationChange {
            preserve_thinking: None,
            provider: None,
            model: None,
            reasoning: None,
            mode: None,
        })
        .await
        .unwrap();
    assert_eq!(retried.reasoning.as_deref(), Some("low"));
    assert!(
        session
            .state()
            .await
            .unwrap()
            .selection_unavailable
            .is_none()
    );
    drop(session);
    fixture.attachment.release().await.unwrap();
    assert_eq!(
        fixture
            .runtime
            .model_catalog()
            .model("external-fixture/new")
            .unwrap()
            .generation,
        generation
    );
    fixture.registration.retire().await.unwrap();
    fixture.runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn failed_refresh_is_sanitized_and_preserves_last_good_inventory_and_selection() {
    let temp = tempfile::tempdir().unwrap();
    let fixture = fixture(temp.path()).await;
    let session = fixture.runtime.current(&fixture.config.id).unwrap();
    let catalog = format!("{:?}", session.models().await.unwrap());
    let before = session.state().await.unwrap().configuration;
    *fixture.factory.models.lock().unwrap() = Err("private-token-that-must-not-leak".into());
    let error = session.refresh_models().await.unwrap_err();
    assert!(
        matches!(error, SessionError::Failed(ref message) if !message.contains("private-token"))
    );
    assert_eq!(format!("{:?}", session.models().await.unwrap()), catalog);
    assert_eq!(
        session.state().await.unwrap().configuration.model,
        before.model
    );
    *fixture.factory.models.lock().unwrap() = Ok(vec![model("old"), model("recovered")]);
    session.refresh_models().await.unwrap();
    assert_eq!(
        session
            .models()
            .await
            .unwrap()
            .iter()
            .find(|provider| provider.id == "external-fixture")
            .unwrap()
            .models
            .len(),
        2
    );
    drop(session);
    fixture.attachment.release().await.unwrap();
    fixture.registration.retire().await.unwrap();
    fixture.runtime.shutdown().await.unwrap();
}

async fn queued_image_admission(initial_vision: bool) {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let temp = tempfile::tempdir().unwrap();
        let mut fixture = fixture(temp.path()).await;
        let controller = &fixture.attachment.controller;
        let session = fixture.runtime.current(&fixture.config.id).unwrap();
        let mut vision = model("vision");
        vision.capabilities.vision = true;
        *fixture.factory.models.lock().unwrap() = Ok(vec![model("old"), vision]);
        session.refresh_models().await.unwrap();
        let (initial, next) = if initial_vision {
            ("vision", "old")
        } else {
            ("old", "vision")
        };
        session.configure(api::ConfigurationChange { preserve_thinking: None,
            provider: None, model: Some(initial.into()), reasoning: None, mode: None,
        }).await.unwrap();
        let mut active = controller
            .submit(RunInput::new("running"), super::super::InputDelivery::Start)
            .await.unwrap();
        assert_eq!(fixture.requests.recv().await.unwrap().model, initial);
        session.configure(api::ConfigurationChange { preserve_thinking: None,
            provider: None, model: Some(next.into()), reasoning: None, mode: None,
        }).await.unwrap();
        let state = session.state().await.unwrap();
        assert_eq!(state.configuration.model.as_deref(), Some(next));
        assert_eq!(state.running_configuration.unwrap().model.as_deref(), Some(initial));
        let mut png = std::io::Cursor::new(Vec::new());
        image::DynamicImage::new_rgb8(1, 1)
            .write_to(&mut png, image::ImageFormat::Png).unwrap();
        let admission = session.prompt(api::Input {
references: Vec::new(),
            subagent_mentions: Vec::new(),
            text: "describe this".into(),
            images: vec![api::Image { media_type: "image/png".into(), data: png.into_inner() }],
            skills: Vec::new(),
        }, api::Delivery::FollowUp, Some("queued-image".into())).await;
        if initial_vision {
            assert!(matches!(admission, Err(SessionError::Invalid(_))),
                "queued image must use next text-only model, not running vision model: {admission:?}");
            assert_eq!(session.submitted_request("queued-image".into()).await.unwrap(), None);
        } else {
            let id = admission.expect("queued image must use next vision model, not running text-only model");
            let state = session.state().await.unwrap();
            assert!(state.requests.iter().any(|request| request.id == id
                && request.status == api::RequestStatus::Queued));
            let mut completed = controller.observe_request_completion(&id);
            fixture.factory.release.add_permits(1);
            active.completion.outcome().await.unwrap().unwrap();
            let request = fixture.requests.recv().await.unwrap();
            assert_eq!(request.model, "vision");
            assert!(request.messages.iter().flat_map(mimir_types::Message::content_blocks)
                .any(|block| matches!(block, mimir_types::ContentBlock::Image { .. })));
            fixture.factory.release.add_permits(1);
            completed.outcome().await.unwrap().unwrap();
        }
        if initial_vision {
            fixture.factory.release.add_permits(1);
            active.completion.outcome().await.unwrap().unwrap();
        }
        assert!(fixture.requests.try_recv().is_err());
        drop(session);
        fixture.attachment.release().await.unwrap();
        fixture.registration.retire().await.unwrap();
        fixture.runtime.shutdown().await.unwrap();
    }).await.unwrap();
}

#[tokio::test]
async fn queued_image_is_accepted_after_selecting_vision_during_text_only_run() {
    queued_image_admission(false).await;
}

#[tokio::test]
async fn queued_image_is_rejected_after_selecting_text_only_during_vision_run() {
    queued_image_admission(true).await;
}

#[tokio::test]
async fn withdrawal_during_active_request_preserves_running_model_and_fails_queued_without_fallback()
 {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let temp = tempfile::tempdir().unwrap();
        let mut fixture = fixture(temp.path()).await;
        let controller = &fixture.attachment.controller;
        let session = fixture.runtime.current(&fixture.config.id).unwrap();
        let mut active = controller
            .submit(RunInput::new("running"), super::super::InputDelivery::Start)
            .await
            .unwrap();
        assert_eq!(fixture.requests.recv().await.unwrap().model, "old");
        let mut queued = controller
            .submit(
                RunInput::new("queued"),
                super::super::InputDelivery::FollowUp,
            )
            .await
            .unwrap();
        *fixture.factory.models.lock().unwrap() = Ok(vec![model("replacement")]);
        session.refresh_models().await.unwrap();
        let state = session.state().await.unwrap();
        assert_eq!(state.configuration.model.as_deref(), Some("old"));
        assert_eq!(
            state.running_configuration.unwrap().model.as_deref(),
            Some("old")
        );
        assert!(state.selection_unavailable.is_some());
        fixture.factory.release.add_permits(1);
        active.completion.outcome().await.unwrap().unwrap();
        let error = queued.completion.outcome().await.unwrap().unwrap_err();
        assert!(matches!(
            error,
            super::super::PromptError::Configuration(config::ConfigurationError::InvalidSelection(
                _
            ))
        ));
        assert!(
            fixture.requests.try_recv().is_err(),
            "withdrawn queued request cannot use a default/replacement"
        );
        session
            .configure(api::ConfigurationChange {
                preserve_thinking: None,
                provider: None,
                model: Some("replacement".into()),
                reasoning: None,
                mode: None,
            })
            .await
            .unwrap();
        let mut replacement = controller
            .submit(
                RunInput::new("explicit replacement"),
                super::super::InputDelivery::Start,
            )
            .await
            .unwrap();
        assert_eq!(fixture.requests.recv().await.unwrap().model, "replacement");
        fixture.factory.release.add_permits(1);
        replacement.completion.outcome().await.unwrap().unwrap();
        drop(session);
        fixture.attachment.release().await.unwrap();
        fixture.registration.retire().await.unwrap();
        fixture.runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn unavailable_saved_identity_reopens_readable_history_and_requires_explicit_recovery() {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let temp = tempfile::tempdir().unwrap();
        let mut fixture = fixture(temp.path()).await;
        let mut completed = fixture
            .attachment
            .controller
            .submit(
                RunInput::new("history survives"),
                super::super::InputDelivery::Start,
            )
            .await
            .unwrap();
        fixture.requests.recv().await.unwrap();
        fixture.factory.release.add_permits(1);
        completed.completion.outcome().await.unwrap().unwrap();
        let journal = fixture
            .attachment
            .controller
            .memory
            .session_path(&fixture.config.id);
        fixture.attachment.release().await.unwrap();
        let saved = std::fs::read(&journal).unwrap();
        *fixture.factory.models.lock().unwrap() = Ok(vec![model("other")]);
        fixture.registration.refresh().await.unwrap();
        let mut different_default = fixture.config.clone();
        different_default.default_model = Some("other".into());
        let (reopened, _) = fixture
            .runtime
            .open_controller(request(different_default), true)
            .await
            .unwrap();
        let session = fixture.runtime.current(&fixture.config.id).unwrap();
        let state = session.state().await.unwrap();
        assert_eq!(
            state.configuration.provider.as_deref(),
            Some("external-fixture")
        );
        assert_eq!(state.configuration.model.as_deref(), Some("old"));
        assert!(state.selection_unavailable.is_some());
        assert_eq!(
            std::fs::read(&journal).unwrap(),
            saved,
            "reopening an unavailable selection must not rewrite saved history"
        );
        assert!(fixture.requests.try_recv().is_err(), "open must not infer");
        assert!(
            reopened
                .controller
                .host
                .lock()
                .await
                .as_ref()
                .unwrap()
                .session()
                .agent()
                .is_none()
        );
        let context = session
            .context_snapshot(api::ContextSelection {
                max_messages: 64,
                max_bytes: 1024 * 1024,
            })
            .await
            .unwrap();
        assert!(
            serde_json::to_string(&context.messages)
                .unwrap()
                .contains("Readable saved answer")
        );
        let mut unavailable = reopened
            .controller
            .submit(
                RunInput::new("do not run another default"),
                super::super::InputDelivery::Start,
            )
            .await
            .unwrap();
        assert!(unavailable.completion.outcome().await.unwrap().is_err());
        assert!(fixture.requests.try_recv().is_err());
        session
            .configure(api::ConfigurationChange {
                preserve_thinking: None,
                provider: None,
                model: Some("other".into()),
                reasoning: None,
                mode: None,
            })
            .await
            .unwrap();
        assert!(
            session
                .state()
                .await
                .unwrap()
                .selection_unavailable
                .is_none()
        );
        let recovered = session
            .context_snapshot(api::ContextSelection {
                max_messages: 64,
                max_bytes: 1024 * 1024,
            })
            .await
            .unwrap();
        assert!(
            serde_json::to_string(&recovered.messages)
                .unwrap()
                .contains("Readable saved answer")
        );
        assert!(
            fixture.requests.try_recv().is_err(),
            "configure must not infer"
        );
        let mut recovered_request = reopened
            .controller
            .submit(
                RunInput::new("use explicit replacement"),
                super::super::InputDelivery::Start,
            )
            .await
            .unwrap();
        assert_eq!(fixture.requests.recv().await.unwrap().model, "other");
        fixture.factory.release.add_permits(1);
        recovered_request
            .completion
            .outcome()
            .await
            .unwrap()
            .unwrap();
        drop(session);
        reopened.release().await.unwrap();
        fixture.registration.retire().await.unwrap();
        fixture.runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test(start_paused = true)]
async fn timed_out_or_cancelled_refresh_retains_inventory_and_can_be_retried() {
    let temp = tempfile::tempdir().unwrap();
    let fixture = fixture(temp.path()).await;
    let session = fixture.runtime.current(&fixture.config.id).unwrap();
    let before = format!("{:?}", session.models().await.unwrap());
    let gate = Arc::new(tokio::sync::Semaphore::new(0));
    *fixture.factory.discovery_gate.lock().unwrap() = Some(gate.clone());
    *fixture.factory.models.lock().unwrap() = Ok(vec![model("new")]);
    {
        let refresh = session.refresh_models();
        tokio::pin!(refresh);
        assert!(futures::poll!(refresh.as_mut()).is_pending());
        // Dropping a cancelled caller before publication is safe and releases
        // the controller's serialization boundary, without a detached task.
    }
    assert_eq!(format!("{:?}", session.models().await.unwrap()), before);
    {
        let refresh = session.refresh_models();
        tokio::pin!(refresh);
        assert!(futures::poll!(refresh.as_mut()).is_pending());
        tokio::time::advance(std::time::Duration::from_secs(16)).await;
        assert!(
            matches!(refresh.await, Err(SessionError::Failed(message)) if message.contains("timed out"))
        );
    }
    assert_eq!(format!("{:?}", session.models().await.unwrap()), before);
    gate.add_permits(1);
    session.refresh_models().await.unwrap();
    assert!(
        session
            .state()
            .await
            .unwrap()
            .selection_unavailable
            .is_some()
    );
    drop(session);
    fixture.attachment.release().await.unwrap();
    fixture.registration.retire().await.unwrap();
    fixture.runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn closing_during_refresh_drains_admitted_discovery_without_reviving_the_session() {
    let temp = tempfile::tempdir().unwrap();
    let fixture = fixture(temp.path()).await;
    let session = fixture.runtime.current(&fixture.config.id).unwrap();
    let gate = Arc::new(tokio::sync::Semaphore::new(0));
    *fixture.factory.discovery_gate.lock().unwrap() = Some(gate.clone());
    let refresh = session.refresh_models();
    tokio::pin!(refresh);
    assert!(futures::poll!(refresh.as_mut()).is_pending());
    let controller = fixture.attachment.controller.clone();
    // Release the last owning attachment, not a temporary clone that leaves
    // admission open. The ambient session handle is deliberately non-owning.
    let closing = fixture.attachment.release();
    tokio::pin!(closing);
    assert!(futures::poll!(closing.as_mut()).is_pending());
    assert!(controller.lifecycle.lock().unwrap().retiring);
    gate.add_permits(1);
    assert!(matches!(refresh.await, Err(SessionError::Closed)));
    closing.await.unwrap();
    assert!(matches!(session.models().await, Err(SessionError::Closed)));
    assert!(
        fixture
            .runtime
            .model_catalog()
            .model("external-fixture/old")
            .is_some(),
        "session close does not retire the independent external engine"
    );
    fixture.registration.retire().await.unwrap();
    fixture.runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn shared_catalog_refresh_rebuilds_each_controllers_committed_snapshot() {
    tokio::time::timeout(std::time::Duration::from_secs(15), async {
        let temp = tempfile::tempdir().unwrap();
        let mut fixture = fixture(temp.path()).await;
        let mut other_config = fixture.config.clone();
        other_config.id = "shared-catalog-other".into();
        let (other, _) = fixture
            .runtime
            .open_controller(request(other_config.clone()), false)
            .await
            .unwrap();
        let a = fixture.runtime.current(&fixture.config.id).unwrap();
        let b = fixture.runtime.current(&other_config.id).unwrap();
        let mut changed = model("old");
        changed.max_output_tokens = Some(123);
        *fixture.factory.models.lock().unwrap() = Ok(vec![changed]);
        a.refresh_models().await.unwrap();
        b.refresh_models().await.unwrap();
        let mut accepted = other
            .controller
            .submit(
                RunInput::new("use latest shared metadata"),
                super::super::InputDelivery::Start,
            )
            .await
            .unwrap();
        let request = fixture.requests.recv().await.unwrap();
        fixture.factory.release.add_permits(1);
        assert!(accepted.completion.outcome().await.unwrap().is_ok());
        assert_eq!(
            request.max_tokens, 123,
            "B must compare against its committed agent, not A's already-published inventory"
        );
        drop(a);
        drop(b);
        other.release().await.unwrap();
        fixture.attachment.release().await.unwrap();
        fixture.registration.retire().await.unwrap();
        fixture.runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn exact_retry_rebuilds_an_already_published_catalog_snapshot() {
    let temp = tempfile::tempdir().unwrap();
    let fixture = fixture(temp.path()).await;
    let session = fixture.runtime.current(&fixture.config.id).unwrap();
    let controller = &fixture.attachment.controller;
    let original = controller
        .host
        .lock()
        .await
        .as_ref()
        .unwrap()
        .session()
        .agent()
        .unwrap();
    let mut changed = model("old");
    changed.max_output_tokens = Some(123);
    *fixture.factory.models.lock().unwrap() = Ok(vec![changed]);
    fixture.registration.refresh().await.unwrap();
    // Exact retry without a discovery delta must not short-circuit on identity/settings.
    session
        .configure(api::ConfigurationChange {
            preserve_thinking: None,
            provider: None,
            model: None,
            reasoning: None,
            mode: None,
        })
        .await
        .unwrap();
    let rebuilt = controller
        .host
        .lock()
        .await
        .as_ref()
        .unwrap()
        .session()
        .agent()
        .unwrap();
    assert!(
        !Arc::ptr_eq(&original, &rebuilt),
        "exact retry must replace a stale committed model pin"
    );
    assert_eq!(
        controller
            .presentation()
            .connection
            .as_ref()
            .unwrap()
            .max_output_tokens(),
        Some(123)
    );
    drop(session);
    fixture.attachment.release().await.unwrap();
    fixture.registration.retire().await.unwrap();
    fixture.runtime.shutdown().await.unwrap();
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn separate_summary_provider_changes_reconcile_on_retry_and_next_request() {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let temp = tempfile::tempdir().unwrap();
        let mut fixture = fixture(temp.path()).await;
        let (requests, _summary_requests) = tokio::sync::mpsc::unbounded_channel();
        let summary = Arc::new(Factory {
            models: Mutex::new(Ok(vec![model("summary")])),
            requests,
            release: Arc::new(tokio::sync::Semaphore::new(0)),
            discovery_gate: Mutex::new(None),
        });
        let registration = fixture
            .runtime
            .model_catalog()
            .register("summary-owner", "summary-provider", summary.clone())
            .await
            .unwrap();
        let mut config = fixture.config.clone();
        config.id = "separate-summary-refresh".into();
        config.summary_model = Some(crate::session::SummaryModelSettings {
            provider: "summary-provider".into(),
            model: "summary".into(),
            thinking_effort: None,
        });
        let (attachment, _) = fixture
            .runtime
            .open_controller(request(config.clone()), false)
            .await
            .unwrap();
        let session = fixture.runtime.current(&config.id).unwrap();
        let coding_snapshot = fixture
            .runtime
            .model_catalog()
            .model("external-fixture/old")
            .unwrap();
        let original = attachment
            .controller
            .host
            .lock()
            .await
            .as_ref()
            .unwrap()
            .session()
            .agent()
            .unwrap();
        assert!(original.execution_models_are_current());
        let mut changed = model("summary");
        changed.max_output_tokens = Some(123);
        *summary.models.lock().unwrap() = Ok(vec![changed]);
        session.refresh_models().await.unwrap();
        assert_eq!(
            fixture
                .runtime
                .model_catalog()
                .model("external-fixture/old")
                .unwrap(),
            coding_snapshot
        );
        assert!(
            !original.execution_models_are_current(),
            "summary-only metadata changes must invalidate the committed execution snapshot"
        );
        session
            .configure(api::ConfigurationChange {
                preserve_thinking: None,
                provider: None,
                model: None,
                reasoning: None,
                mode: None,
            })
            .await
            .unwrap();
        let retried = attachment
            .controller
            .host
            .lock()
            .await
            .as_ref()
            .unwrap()
            .session()
            .agent()
            .unwrap();
        assert!(!Arc::ptr_eq(&original, &retried));
        assert!(retried.execution_models_are_current());
        // A genuine summary executable replacement, already published without
        // another session refresh, must also force next-request reconciliation.
        registration
            .replace_factory(Arc::new(Factory {
                models: Mutex::new(Ok(vec![model("summary")])),
                requests: summary.requests.clone(),
                release: summary.release.clone(),
                discovery_gate: Mutex::new(None),
            }))
            .await
            .unwrap();
        assert!(!retried.execution_models_are_current());
        let mut accepted = attachment
            .controller
            .submit(
                RunInput::new("coding remains on its exact provider"),
                super::super::InputDelivery::Start,
            )
            .await
            .unwrap();
        let coding_request = fixture.requests.recv().await.unwrap();
        fixture.factory.release.add_permits(1);
        assert!(accepted.completion.outcome().await.unwrap().is_ok());
        assert_eq!(coding_request.model, "old");
        assert_eq!(coding_request.max_tokens, 512);
        let next = attachment
            .controller
            .host
            .lock()
            .await
            .as_ref()
            .unwrap()
            .session()
            .agent()
            .unwrap();
        assert!(!Arc::ptr_eq(&retried, &next));
        assert!(next.execution_models_are_current());
        drop(session);
        attachment.release().await.unwrap();
        fixture.attachment.release().await.unwrap();
        registration.retire().await.unwrap();
        fixture.registration.retire().await.unwrap();
        fixture.runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn withdrawn_active_selection_uses_pending_native_replacement_and_latest_api_mapping() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let temp = tempfile::tempdir().unwrap();
        let mut fixture = fixture(temp.path()).await;
        let controller = &fixture.attachment.controller;
        let session = fixture.runtime.current(&fixture.config.id).unwrap();
        let mut active = controller.submit(RunInput::new("pinned old request"), super::super::InputDelivery::Start).await.unwrap();
        assert_eq!(fixture.requests.recv().await.unwrap().model, "old");
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let path = fixture.config.agent_dir.join("models.json");
        std::fs::create_dir_all(&fixture.config.agent_dir).unwrap();
        let settings = |mapping: &str| serde_json::json!({"providers":{"native-live":{
            "name":"Native replacement", "api":"openai-chat-completions", "baseUrl":url, "auth":"none", "defaultModel":"replacement",
            "models":{"replacement":{"apiModel":mapping,"input":["text"],"limit":{"context":32768}}}
        }}}).to_string();
        *fixture.factory.models.lock().unwrap() = Ok(vec![]);
        std::fs::write(&path, settings("wire-v1")).unwrap();
        session.refresh_models().await.unwrap();
        assert!(session.state().await.unwrap().selection_unavailable.is_some());
        session.configure(api::ConfigurationChange { preserve_thinking: None,
            provider: Some("native-live".into()), model: Some("replacement".into()), reasoning: None, mode: None,
        }).await.unwrap();
        std::fs::write(&path, settings("wire-v2")).unwrap();
        session.refresh_models().await.unwrap();
        let state = session.state().await.unwrap();
        assert_eq!(state.configuration.model.as_deref(), Some("replacement"));
        assert!(state.selection_unavailable.is_none());
        assert_eq!(state.running_configuration.as_ref().unwrap().model.as_deref(), Some("old"));
        fixture.factory.release.add_permits(1);
        assert!(active.completion.outcome().await.unwrap().is_ok());
        let server = tokio::spawn(async move {
            let (mut stream, _) = mimir_test_support::accept_request(&listener).await;
            let mut request = Vec::new();
            let body = loop {
                let mut buffer = [0; 4096];
                let count = stream.read(&mut buffer).await.unwrap();
                assert!(count > 0, "native request must send its complete body");
                request.extend_from_slice(&buffer[..count]);
                if let Some(end) = request.windows(4).position(|bytes| bytes == b"\r\n\r\n") {
                    let headers = std::str::from_utf8(&request[..end]).unwrap();
                    let length: usize = headers.lines().find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        name.eq_ignore_ascii_case("content-length").then(|| value.trim().parse().unwrap())
                    }).unwrap();
                    if request.len() >= end + 4 + length {
                        break serde_json::from_slice::<serde_json::Value>(&request[end + 4..end + 4 + length]).unwrap();
                    }
                }
            };
            assert_eq!(body["model"], "wire-v2", "latest API mapping must win at native execution");
            let events = "data: {\"id\":\"replacement\",\"model\":\"wire-v2\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Replaced\"},\"finish_reason\":null}]}\n\ndata: {\"id\":\"replacement\",\"model\":\"wire-v2\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
            stream.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{events}",events.len()).as_bytes()).await.unwrap();
        });
        let completion = controller.acquire_prompt().unwrap().run(RunInput::new("use the explicit replacement")).await.unwrap();
        assert!(completion.outcome.is_ok(), "{:?}", completion.outcome);
        drop(completion);
        server.await.unwrap();
        assert!(fixture.requests.try_recv().is_err(), "the withdrawn factory cannot receive another request");
        drop(session);
        fixture.attachment.release().await.unwrap();
        fixture.registration.retire().await.unwrap();
        fixture.runtime.shutdown().await.unwrap();
    }).await.unwrap();
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn native_settings_refresh_preserves_history_owner_and_applies_latest_api_mapping_at_boundary()
 {
    let temp = tempfile::tempdir().unwrap();
    let fixture = fixture(temp.path()).await;
    let controller = &fixture.attachment.controller;
    let session = fixture.runtime.current(&fixture.config.id).unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let path = fixture.config.agent_dir.join("models.json");
    std::fs::create_dir_all(&fixture.config.agent_dir).unwrap();
    let settings = |mapping: &str, new_present: bool| {
        let mut models =
            serde_json::json!({"old":{"name":"Old", "input":["text"], "limit":{"context":32768}}});
        if new_present {
            models["new"] = serde_json::json!({"name":"New", "apiModel":mapping, "input":["text"], "limit":{"context":32768}});
        }
        serde_json::json!({"providers":{"native-live":{
            "name":"Native live", "api":"openai-chat-completions", "baseUrl":url,
            "auth":"none", "defaultModel":"old", "models":models
        }, "external-fixture":{
            "name":"Must not replace the external engine", "api":"openai-chat-completions", "baseUrl":url,
            "auth":"none", "defaultModel":"phantom", "models":{"phantom":{"input":["text"]}}
        }}}).to_string()
    };
    std::fs::write(&path, settings("wire-v1", true)).unwrap();
    let choices = session.refresh_models().await.unwrap();
    let external = choices
        .iter()
        .find(|provider| provider.id == "external-fixture")
        .unwrap();
    assert_eq!(external.models.len(), 1);
    assert_eq!(
        external.models[0].id, "old",
        "an external registration owns identity and metadata even when native settings use the same provider name"
    );
    let new = choices
        .iter()
        .find(|provider| provider.id == "native-live")
        .unwrap()
        .models
        .iter()
        .find(|model| model.id == "new")
        .unwrap();
    assert_eq!(new.api_model, "wire-v1");
    assert_eq!(new.context_window, Some(32768));
    assert_eq!(new.max_output_tokens, None);
    assert!(!new.supports_images);
    session
        .configure(api::ConfigurationChange {
            preserve_thinking: None,
            provider: Some("native-live".into()),
            model: Some("new".into()),
            reasoning: None,
            mode: None,
        })
        .await
        .unwrap();
    let host_agent = controller
        .host
        .lock()
        .await
        .as_ref()
        .unwrap()
        .session()
        .agent()
        .unwrap();
    let native_generation = controller
        .configuration()
        .settings
        .model_catalog
        .0
        .model("native-live/new")
        .unwrap()
        .generation;
    std::fs::write(&path, settings("wire-v2", true)).unwrap();
    session.refresh_models().await.unwrap();
    assert!(Arc::ptr_eq(
        &host_agent,
        &controller
            .host
            .lock()
            .await
            .as_ref()
            .unwrap()
            .session()
            .agent()
            .unwrap()
    ));
    assert_eq!(
        controller
            .configuration()
            .settings
            .model_catalog
            .0
            .model("native-live/new")
            .unwrap()
            .generation,
        native_generation
    );
    // A second discovery wins before execution, not at queue/admission time.
    std::fs::write(&path, settings("wire-v3", true)).unwrap();
    session.refresh_models().await.unwrap();
    let boundary = controller
        .prepare_execution(&tokio_util::sync::CancellationToken::new(), None)
        .await
        .unwrap();
    assert_eq!(
        boundary.configuration.settings.custom_providers["native-live"]
            .model("new")
            .unwrap()
            .api_model_id
            .as_deref(),
        Some("wire-v3")
    );
    drop(boundary);
    let before = format!("{:?}", session.models().await.unwrap());
    std::fs::write(&path, "{broken private-token").unwrap();
    assert!(
        matches!(session.refresh_models().await.unwrap_err(), SessionError::Failed(ref message) if !message.contains("private-token"))
    );
    assert_eq!(format!("{:?}", session.models().await.unwrap()), before);
    std::fs::write(&path, settings("unused", false)).unwrap();
    session.refresh_models().await.unwrap();
    let state = session.state().await.unwrap();
    assert_eq!(state.configuration.model.as_deref(), Some("new"));
    assert!(state.selection_unavailable.is_some());
    assert!(
        !session
            .models()
            .await
            .unwrap()
            .iter()
            .find(|provider| provider.id == "native-live")
            .unwrap()
            .models
            .iter()
            .any(|model| model.id == "new"),
        "retained native execution registrations cannot resurrect a removed inventory model"
    );
    *fixture.factory.models.lock().unwrap() = Ok(vec![]);
    session.refresh_models().await.unwrap();
    assert!(
        !session
            .models()
            .await
            .unwrap()
            .iter()
            .any(|provider| provider.id == "external-fixture")
    );
    assert!(
        crate::llm::connection::connection_for_saved_model(
            "external-fixture",
            "phantom",
            &controller.configuration().settings,
            &std::collections::HashMap::new()
        )
        .is_err()
    );
    session
        .configure(api::ConfigurationChange {
            preserve_thinking: None,
            provider: None,
            model: Some("old".into()),
            reasoning: None,
            mode: None,
        })
        .await
        .unwrap();
    assert_eq!(
        controller
            .configuration()
            .settings
            .model_catalog
            .0
            .provider_owner("external-fixture")
            .as_deref(),
        Some("external-owner")
    );
    drop(session);
    fixture.attachment.release().await.unwrap();
    fixture.registration.retire().await.unwrap();
    fixture.runtime.shutdown().await.unwrap();
}
