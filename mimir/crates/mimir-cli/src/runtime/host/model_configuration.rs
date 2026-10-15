use super::RuntimeHost;

pub(super) fn attach(
    service: mimir_plugin::ModelRuntimeService,
    runtime: RuntimeHost,
) -> mimir_plugin::ModelRuntimeService {
    let store = runtime.config_store().clone();
    service.with_native_configuration(
        move || {
            store
                .native_model_settings()?
                .into_iter()
                .map(guest_settings)
                .collect()
        },
        move |provider, model, patch, remove, _context| {
            let runtime = runtime.clone();
            async move {
                let patch = crate::agent::guest_interception_codec::json_from_wit(patch)?;
                let saved = runtime
                    .save_native_model_settings(&provider, &model, &patch, &remove)
                    .await?;
                guest_settings(saved)
            }
        },
    )
}

impl RuntimeHost {
    pub(crate) async fn save_native_model_settings(
        &self,
        provider: &str,
        model: &str,
        patch: &serde_json::Value,
        remove: &[String],
    ) -> Result<crate::config::NativeModelSettings, String> {
        let saved = self
            .config_store()
            .save_native_model_settings(provider, model, patch, remove)?;
        for controller in self.sessions.live() {
            controller
                .reload_native_model_settings()
                .await
                .map_err(|error| {
                    format!("Model settings were saved, but session refresh failed: {error}")
                })?;
        }
        Ok(saved)
    }
}

fn guest_settings(
    settings: crate::config::NativeModelSettings,
) -> Result<mimir_plugin::NativeModelSettings, String> {
    Ok(mimir_plugin::NativeModelSettings {
        provider_id: settings.provider_id,
        model_id: settings.model_id,
        name: settings.name,
        effective: crate::agent::guest_interception_codec::json_to_wit(&settings.effective)?,
        overrides: crate::agent::guest_interception_codec::json_to_wit(&settings.overrides)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        config::ConfigStore,
        runtime::{SessionFrontend, SessionHostOpen},
        session::{SessionConfig, ThinkingEffort},
    };
    use mimir_agent::{RunInput, SessionMode};
    use serde_json::json;

    async fn open_native_session(
        directory: &std::path::Path,
        connected: bool,
    ) -> (
        RuntimeHost,
        std::sync::Arc<crate::runtime::session_registry::SessionAttachment>,
    ) {
        let mut config = SessionConfig::with_id(directory, "native-settings-refresh");
        config.dir = directory.join("sessions");
        config.agent_dir = directory.join("agent");
        let store = ConfigStore::from_agent_dir(&config.agent_dir);
        std::fs::create_dir_all(store.agent_dir()).unwrap();
        std::fs::write(store.models_path(), json!({"providers": {"fixture": {
            "baseUrl": "http://127.0.0.1:1/v1", "api": "openai-chat-completions", "auth": "required", "defaultModel": "model",
            "models": {"model": {"limit": {"context": 32_768, "output": 8192}, "input": ["text"], "reasoning": true, "thinkingLevelMap": {"low": "low", "high": "high"}}}
        }}}).to_string()).unwrap();
        store
            .save_provider_credential(
                "fixture",
                &mimir_provider::registry::ProviderCredential::api_key("test-key"),
            )
            .unwrap();
        config.apply_settings(store.load_global_settings().0);
        config.thinking_effort = ThinkingEffort::High;
        let connection = crate::llm::connection::connection_for_saved_model(
            "fixture",
            "model",
            &config,
            &store.load_auth().0,
        )
        .unwrap();
        let runtime = RuntimeHost::new(store, SessionFrontend::Headless);
        let (attachment, _) = runtime
            .open_controller(
                SessionHostOpen {
                    session_config: config,
                    mode: SessionMode::Plan,
                    frontend: SessionFrontend::Headless,
                    interactive: false,
                    connection: connected.then_some(connection),
                    resolve_default: false,
                    mcp_servers: Vec::new(),
                    require_trace: false,
                    tool_extensions: mimir_tools::Extensions::default(),
                },
                false,
            )
            .await
            .unwrap();
        (runtime, attachment)
    }

    #[tokio::test]
    async fn native_save_refreshes_model_runtime_catalog_without_connecting_session() {
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = open_native_session(temp.path(), false).await;
        let controller = &attachment.controller;
        let service = controller.host_for_test().model_runtime_service.clone();
        let initial = service
            .catalog()
            .into_iter()
            .find(|model| model.id == "fixture/model")
            .unwrap();
        assert_eq!(initial.context_window, Some(32_768));
        assert!(!initial.capabilities.vision);
        assert!(controller.presentation().connection.is_none());
        let selected = controller.configuration().selected;
        assert!(selected.provider.is_none() && selected.model.is_none());

        runtime
            .save_native_model_settings(
                "fixture",
                "model",
                &json!({"limit": {"context": 65_536, "output": 4096}, "input": ["text", "image"]}),
                &[],
            )
            .await
            .unwrap();
        let effective = crate::agent::guest_interception_codec::json_from_wit(
            service
                .list_native()
                .unwrap()
                .into_iter()
                .find(|model| model.provider_id == "fixture" && model.model_id == "model")
                .unwrap()
                .effective,
        )
        .unwrap();
        assert_eq!(effective["limit"]["context"], 65_536);
        let updated = service
            .catalog()
            .into_iter()
            .find(|model| model.id == "fixture/model")
            .unwrap();
        assert_eq!(updated.context_window, Some(65_536));
        assert_eq!(updated.max_output_tokens, Some(4096));
        assert!(updated.capabilities.vision);
        assert!(controller.presentation().connection.is_none());
        let current = controller.configuration().selected;
        assert!(current.provider.is_none() && current.model.is_none());
        assert_eq!(current.mode, selected.mode);
        assert_eq!(current.reasoning, selected.reasoning);
        attachment.release().await.unwrap();
    }

    #[tokio::test]
    async fn native_save_refreshes_connection_and_defers_busy_session_until_next_request() {
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = open_native_session(temp.path(), true).await;
        let controller = &attachment.controller;
        let service = controller.host_for_test().model_runtime_service.clone();
        assert!(
            service
                .list_native()
                .unwrap()
                .iter()
                .any(|row| row.provider_id == "fixture" && row.model_id == "model")
        );
        runtime
            .save_native_model_settings(
                "fixture",
                "model",
                &json!({"limit": {"context": 65_536}, "input": ["text", "image"]}),
                &[],
            )
            .await
            .unwrap();
        assert_eq!(
            controller
                .presentation()
                .connection
                .as_ref()
                .unwrap()
                .context_window(),
            65_536
        );
        assert!(controller.input_context().unwrap().1);
        let current = controller.configuration();
        assert_eq!(current.selected.provider.as_deref(), Some("fixture"));
        assert_eq!(current.selected.model.as_deref(), Some("model"));
        assert_eq!(current.selected.mode, SessionMode::Plan);
        assert_eq!(current.selected.reasoning, ThinkingEffort::High);

        let admitted = controller.acquire_prompt().unwrap();
        runtime
            .save_native_model_settings(
                "fixture",
                "model",
                &json!({"limit": {"context": 131_072}, "input": ["text"]}),
                &["/thinkingLevelMap/high".into()],
            )
            .await
            .unwrap();
        assert_eq!(
            controller
                .presentation()
                .connection
                .as_ref()
                .unwrap()
                .context_window(),
            65_536
        );
        assert!(
            controller
                .presentation()
                .connection
                .as_ref()
                .unwrap()
                .model_supports_image_input(),
            "the running generation retains its original capabilities"
        );
        assert!(
            !controller.input_context().unwrap().1,
            "new input uses the pending text-only configuration"
        );
        assert_eq!(
            controller.configuration().settings.custom_providers["fixture"]
                .model("model")
                .unwrap()
                .context_window,
            Some(131_072)
        );
        let completion = admitted.run(RunInput::new("/goal")).await.unwrap();
        assert!(completion.outcome.is_ok());
        drop(completion);
        assert_eq!(
            controller
                .presentation()
                .connection
                .as_ref()
                .unwrap()
                .context_window(),
            131_072
        );
        assert!(!controller.input_context().unwrap().1);
        assert_eq!(controller.configuration().selected.mode, SessionMode::Plan);
        assert_eq!(
            controller.configuration().selected.reasoning,
            ThinkingEffort::Low
        );
        attachment.release().await.unwrap();
    }
}
