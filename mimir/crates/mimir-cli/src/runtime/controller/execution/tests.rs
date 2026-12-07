use super::*;
use crate::runtime::{RuntimeHost, SessionFrontend, SessionHostOpen, controller::InputDelivery};
use mimir_agent::RunInput;
use mimir_provider::{
    CompletionRequest, CompletionStream,
    catalog::{InvocationContext, ModelDescriptor, ProviderFactory},
    registry::{ModelSpec, ThinkingLevelMap},
};
use std::sync::Arc;

struct GatedFactory {
    entered: tokio::sync::mpsc::UnboundedSender<CompletionRequest>,
    release: Arc<tokio::sync::Semaphore>,
}

#[async_trait::async_trait]
impl ProviderFactory for GatedFactory {
    async fn discover(&self) -> mimir_types::Result<Vec<ModelDescriptor>> {
        Ok(["first", "second"]
            .into_iter()
            .map(|id| ModelDescriptor {
                id: id.into(),
                name: Some("Same label".into()),
                context_window: Some(32_768),
                max_output_tokens: Some(512),
                capabilities: mimir_provider::ProviderCapabilities {
                    thinking: true,
                    streaming: true,
                    ..Default::default()
                },
                thinking_level_map: Some(ThinkingLevelMap::from_effort_values(["low", "high"])),
                thinking_toggle: false,
                cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
            })
            .collect())
    }
    async fn start(
        &self,
        request: CompletionRequest,
        _: InvocationContext,
    ) -> mimir_types::Result<CompletionStream> {
        self.entered.send(request.clone()).unwrap();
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
                text: "Done".into(),
            },
            mimir_types::StreamEvent::ContentBlockStop { index: 0 },
            mimir_types::StreamEvent::MessageDelta {
                stop_reason: Some(mimir_types::StopReason::EndTurn),
                usage: Some(mimir_types::Usage::default()),
            },
            mimir_types::StreamEvent::MessageStop,
        ] {
            sender.send(event).await.unwrap();
        }
        Ok(CompletionStream::new(receiver))
    }
}

async fn fixture(
    directory: &std::path::Path,
) -> (
    RuntimeHost,
    Arc<crate::runtime::session_registry::SessionAttachment>,
    mimir_provider::catalog::ProviderRegistration,
    tokio::sync::mpsc::UnboundedReceiver<CompletionRequest>,
    Arc<tokio::sync::Semaphore>,
) {
    let mut config = crate::session::SessionConfig::with_id(directory, "execution-choice");
    config.dir = directory.join("sessions");
    config.agent_dir = directory.join("agent");
    config.default_provider = Some("fixture".into());
    config.default_model = Some("first".into());
    let mut missing = crate::llm::connection::registry_for_session(&config).providers()[0].clone();
    missing.id = "missing-credentials".into();
    missing.base_url = "http://127.0.0.1:1/v1".into();
    missing.auth = mimir_provider::registry::AuthRequirement::Required;
    missing.env_keys.clear();
    missing.default_model = "private".into();
    missing.models = vec![ModelSpec::new("private")].into();
    config.custom_providers.insert(missing.id.clone(), missing);
    let runtime = RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
        SessionFrontend::Headless,
    );
    let (entered, requests) = tokio::sync::mpsc::unbounded_channel();
    let release = Arc::new(tokio::sync::Semaphore::new(0));
    let registration = runtime
        .model_catalog()
        .register(
            "test",
            "fixture",
            Arc::new(GatedFactory {
                entered,
                release: release.clone(),
            }),
        )
        .await
        .unwrap();
    config.model_catalog.0 = runtime.model_catalog().clone();
    let (attachment, _) = runtime
        .open_controller(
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
            },
            false,
        )
        .await
        .unwrap();
    (runtime, attachment, registration, requests, release)
}

#[tokio::test]
async fn queued_request_resolves_latest_choice_and_running_selection_is_pinned() {
    tokio::time::timeout(
        std::time::Duration::from_secs(15),
        Box::pin(async {
            let temp = tempfile::tempdir().unwrap();
            let (runtime, attachment, _registration, mut requests, release) =
                fixture(temp.path()).await;
            let controller = attachment.controller.clone();
            let admission_fence = controller.host_operation.lock().await;
            let mut first = controller
                .submit(RunInput::new("first"), InputDelivery::Start)
                .await
                .unwrap();
            let admitted = controller.view_state().await.unwrap();
            assert_eq!(admitted.active_request.as_deref(), Some(first.id.as_str()));
            assert!(
                admitted.running_configuration.is_none(),
                "admission is not execution"
            );
            drop(admission_fence);
            let request = requests.recv().await.unwrap();
            assert_eq!(request.model, "first");
            assert_eq!(
                request.options.reasoning_effort,
                Some(mimir_provider::registry::ReasoningEffort::High)
            );
            let mut queued = controller
                .submit(RunInput::new("already queued"), InputDelivery::FollowUp)
                .await
                .unwrap();
            controller
                .configure(crate::runtime::config::SessionConfigChange {
                    model: Some("second".into()),
                    reasoning: Some(crate::session::ThinkingEffort::Low),
                    ..Default::default()
                })
                .await
                .unwrap();
            let state = controller.view_state().await.unwrap();
            assert_eq!(state.configuration.model.as_deref(), Some("second"));
            assert_eq!(state.configuration.reasoning.as_deref(), Some("low"));
            assert_eq!(
                state.running_configuration.unwrap().model.as_deref(),
                Some("first")
            );
            // Put a configuration call ahead of dequeue on the same boundary lock.
            let fence = controller.host_operation.lock().await;
            let change = controller.configure(crate::runtime::config::SessionConfigChange {
                reasoning: Some(crate::session::ThinkingEffort::High),
                ..Default::default()
            });
            tokio::pin!(change);
            assert!(futures::poll!(change.as_mut()).is_pending());
            release.add_permits(1);
            first.completion.outcome().await.unwrap().unwrap();
            drop(fence);
            change.await.unwrap();
            let request = requests.recv().await.unwrap();
            assert_eq!(request.model, "second");
            assert_eq!(
                request.options.reasoning_effort,
                Some(mimir_provider::registry::ReasoningEffort::High)
            );
            // A post-boundary selection is for the successor, never the held provider call.
            controller
                .configure(crate::runtime::config::SessionConfigChange {
                    model: Some("first".into()),
                    ..Default::default()
                })
                .await
                .unwrap();
            let state = controller.view_state().await.unwrap();
            assert_eq!(state.configuration.model.as_deref(), Some("first"));
            let running = state.running_configuration.unwrap();
            assert_eq!(running.model.as_deref(), Some("second"));
            assert_eq!(running.reasoning.as_deref(), Some("high"));
            release.add_permits(1);
            queued.completion.outcome().await.unwrap().unwrap();
            assert!(
                controller
                    .view_state()
                    .await
                    .unwrap()
                    .running_configuration
                    .is_none()
            );
            attachment.release().await.unwrap();
            runtime.shutdown().await.unwrap();
        }),
    )
    .await
    .unwrap();
}

#[tokio::test]
async fn queued_mode_command_merges_pending_selection_for_the_next_prompt() {
    tokio::time::timeout(std::time::Duration::from_secs(15), async {
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment, _registration, mut requests, release) =
            fixture(temp.path()).await;
        let controller = attachment.controller.clone();
        let mut active = controller
            .submit(RunInput::new("active A"), InputDelivery::Start)
            .await
            .unwrap();
        let request = requests.recv().await.unwrap();
        assert_eq!(request.model, "first");
        let user = request
            .messages
            .iter()
            .rev()
            .find(|message| matches!(message, mimir_types::Message::User(_)))
            .unwrap();
        assert!(!user.model_text().contains("mode=\"plan\""));
        controller
            .configure(crate::runtime::config::SessionConfigChange {
                model: Some("second".into()),
                reasoning: Some(crate::session::ThinkingEffort::Low),
                mode: Some(SessionMode::Build),
                ..Default::default()
            })
            .await
            .unwrap();
        let mut mode_command = controller
            .submit(RunInput::new("/plan"), InputDelivery::FollowUp)
            .await
            .unwrap();
        let mut ordinary = controller
            .submit(
                RunInput::new("ordinary after mode command"),
                InputDelivery::FollowUp,
            )
            .await
            .unwrap();
        let state = controller.view_state().await.unwrap();
        assert_eq!(state.configuration.model.as_deref(), Some("second"));
        assert_eq!(
            state.configuration.mode,
            mimir_plugin::session_control::Mode::Build
        );
        let running = state.running_configuration.unwrap();
        assert_eq!(running.model.as_deref(), Some("first"));
        assert_eq!(running.mode, mimir_plugin::session_control::Mode::Build);
        release.add_permits(1);
        active.completion.outcome().await.unwrap().unwrap();
        mode_command.completion.outcome().await.unwrap().unwrap();
        let request = requests.recv().await.unwrap();
        assert_eq!(request.model, "second");
        assert_eq!(
            request.options.reasoning_effort,
            Some(mimir_provider::registry::ReasoningEffort::Low)
        );
        let user = request
            .messages
            .iter()
            .rev()
            .find(|message| matches!(message, mimir_types::Message::User(_)))
            .unwrap();
        assert!(user.model_text().contains("ordinary after mode command"));
        assert!(
            user.model_text().contains("mode=\"plan\""),
            "the ordinary provider request must use the command's Plan mode"
        );
        let state = controller.view_state().await.unwrap();
        assert_eq!(
            state.configuration.mode,
            mimir_plugin::session_control::Mode::Plan
        );
        assert_eq!(
            state.running_configuration.unwrap().mode,
            mimir_plugin::session_control::Mode::Plan
        );
        release.add_permits(1);
        ordinary.completion.outcome().await.unwrap().unwrap();
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn invalid_selection_and_deferred_native_setup_failure_do_not_mutate_active_work() {
    tokio::time::timeout(std::time::Duration::from_secs(15), async {
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment, _registration, mut requests, release) =
            fixture(temp.path()).await;
        let controller = attachment.controller.clone();
        let mut first = controller
            .submit(RunInput::new("first"), InputDelivery::Start)
            .await
            .unwrap();
        requests.recv().await.unwrap();
        let before = controller.configuration().effective();
        let error = controller
            .configure(crate::runtime::config::SessionConfigChange {
                model: Some("second".into()),
                reasoning: Some(crate::session::ThinkingEffort::Max),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert!(matches!(error, ConfigurationError::InvalidSelection(_)));
        assert_eq!(controller.configuration().effective(), before);
        let mut queued = controller
            .submit(RunInput::new("will fail setup"), InputDelivery::FollowUp)
            .await
            .unwrap();
        controller
            .configure(crate::runtime::config::SessionConfigChange {
                provider: Some("missing-credentials".into()),
                model: Some("private".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        let state = controller.view_state().await.unwrap();
        assert_eq!(
            state.running_configuration.unwrap().model.as_deref(),
            Some("first")
        );
        assert_eq!(
            state.configuration.provider.as_deref(),
            Some("missing-credentials")
        );
        release.add_permits(1);
        first.completion.outcome().await.unwrap().unwrap();
        let error = queued.completion.outcome().await.unwrap().unwrap_err();
        assert!(matches!(
            error,
            crate::runtime::controller::PromptError::Configuration(ConfigurationError::Setup(_))
        ));
        assert!(
            requests.try_recv().is_err(),
            "no fallback provider invocation"
        );
        let state = controller.view_state().await.unwrap();
        assert!(state.running_configuration.is_none());
        assert_eq!(
            state.configuration.provider.as_deref(),
            Some("missing-credentials")
        );
        assert_eq!(
            state
                .requests
                .iter()
                .find(|request| request.id == queued.id)
                .unwrap()
                .status,
            mimir_plugin::session_control::RequestStatus::Failed
        );
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}
