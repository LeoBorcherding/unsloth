use super::super::*;

use super::support::*;
use crate::session::ThinkingEffort;

#[tokio::test]
async fn connected_provider_initializes_context_window_before_first_turn() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.set_connected_provider(text_only_connection(), false);

    assert_eq!(app.state.stats.context_usage.used_prompt_tokens, 0);
    assert_eq!(app.state.stats.context_window, 128_000);
}

#[tokio::test]
async fn web_search_setting_replaces_the_live_generation_without_retargeting_pins() {
    static ENV_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
    struct EnvRestore {
        name: &'static str,
        previous: Option<std::ffi::OsString>,
    }
    impl EnvRestore {
        fn set(name: &'static str, value: &str) -> Self {
            let previous = std::env::var_os(name);
            // SAFETY: this test holds ENV_LOCK until every mutation is restored.
            unsafe { std::env::set_var(name, value) };
            Self { name, previous }
        }
    }
    impl Drop for EnvRestore {
        fn drop(&mut self) {
            // SAFETY: this test holds ENV_LOCK until every mutation is restored.
            unsafe {
                match &self.previous {
                    Some(value) => std::env::set_var(self.name, value),
                    None => std::env::remove_var(self.name),
                }
            }
        }
    }

    let _lock = ENV_LOCK.lock().await;
    let _exa = EnvRestore::set("EXA_API_KEY", "exa-test-key");
    let _firecrawl = EnvRestore::set("FIRECRAWL_API_KEY", "firecrawl-test-key");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let mut session_config = SessionConfig::with_id(tempdir.path(), "web-search-generation");
    session_config.web_search_provider = mimir_tools::web_search::WebSearchProvider::Exa;
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);

    let old_snapshot = app
        .controller()
        .host_for_test()
        .tool_catalog
        .view()
        .snapshot();
    let old = old_snapshot
        .get(mimir_tools::tool_names::WEB_SEARCH)
        .expect("configured Exa generation should be advertised");
    let old_generation = old.generation();

    app.set_web_search_provider(mimir_tools::web_search::WebSearchProvider::Firecrawl);
    finish_loading(&mut app).await;

    let fresh_snapshot = app
        .controller()
        .host_for_test()
        .tool_catalog
        .view()
        .snapshot();
    let fresh = fresh_snapshot
        .get(mimir_tools::tool_names::WEB_SEARCH)
        .expect("configured Firecrawl generation should be advertised");
    assert_ne!(fresh.generation(), old_generation);
    assert_eq!(
        app.session.config.web_search_provider,
        mimir_tools::web_search::WebSearchProvider::Firecrawl
    );

    // Make each pinned implementation report its own provider without network I/O.
    // SAFETY: this test holds ENV_LOCK until every mutation is restored.
    unsafe {
        std::env::remove_var("EXA_API_KEY");
        std::env::remove_var("FIRECRAWL_API_KEY");
    }
    let context = mimir_tools::ToolContext {
        working_dir: tempdir.path().to_path_buf(),
        session_id: "web-search-generation".to_string(),
        cancel_token: tokio_util::sync::CancellationToken::new(),
        tool_call_id: None,
        invocation_id: None,
        invocation_deadline: None,
        session_mode: mimir_agent::SessionMode::Build,
        tool_runtime: mimir_tools::ToolRuntimeState::new(),
        extensions: mimir_tools::Extensions::default(),
    };
    let input = json!({"queries": ["catalog generation"]});
    let old_result = old.tool().execute(input.clone(), &context).await;
    let fresh_result = fresh.tool().execute(input, &context).await;
    assert!(old_result.is_error);
    assert!(
        old_result
            .content
            .contains("web_search provider exa requires EXA_API_KEY")
    );
    assert!(fresh_result.is_error);
    assert!(
        fresh_result
            .content
            .contains("web_search provider firecrawl requires FIRECRAWL_API_KEY")
    );
}

#[tokio::test]
async fn slash_effort_cycles_thinking_effort_with_transcript_feedback() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let mut session_config = SessionConfig::with_id(tempdir.path(), "session-a");
    session_config.thinking_effort = crate::session::ThinkingEffort::High;
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);

    app.submit_prompt(prompt_submission("/effort")).await;
    finish_loading(&mut app).await;

    assert_eq!(
        app.session.config.thinking_effort,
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

    app.submit_prompt(prompt_submission("/effort max")).await;
    finish_loading(&mut app).await;

    assert_eq!(
        app.session.config.thinking_effort,
        crate::session::ThinkingEffort::Max
    );
    assert_eq!(app.state.view.status, "Thinking effort switched to max");
}

#[tokio::test]
async fn slash_effort_maps_explicit_value_to_current_model_capability() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig::with_id(tempdir.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    app.session.connection = Some(reasoning_connection(Some(
        mimir_provider::registry::ThinkingLevelMap::from_effort_values(["high", "max"]),
    )));
    app.session.supports_thinking = true;

    app.submit_prompt(prompt_submission("/effort low")).await;
    finish_loading(&mut app).await;

    assert_eq!(
        app.session.config.thinking_effort,
        crate::session::ThinkingEffort::High
    );
    assert_eq!(
        app.state.view.status,
        "Thinking effort switched to high (mapped from low)"
    );
}

#[tokio::test]
async fn model_selector_opens_without_credentials_ui() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.open_model_settings();

    let Overlay::Model(model) = &app.state.view.overlay else {
        panic!("expected model overlay");
    };
    assert_eq!(model.filter.text(), "");
    assert_eq!(app.state.view.status, "Select model");
}

#[tokio::test]
async fn model_selector_lists_builtin_provider_from_auth_file() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    seed_openrouter_catalog(app.config_store(), "anthropic/claude-sonnet-4.5");
    app.config_store()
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
    std::fs::create_dir_all(app.config_store().agent_dir())
        .expect("agent config dir should be created");
    std::fs::write(
        app.config_store().models_path(),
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

#[tokio::test]
async fn model_selector_excludes_hidden_models() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let hidden_model = "anthropic/claude-sonnet-4.5";
    seed_openrouter_catalog(app.config_store(), hidden_model);
    app.config_store()
        .save_provider_api_key("openrouter", "sk-test")
        .expect("auth should save");
    app.config_store()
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

#[tokio::test]
async fn manage_models_toggles_visibility() {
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
        .config_store()
        .load_settings_with_project(&app.session.config.cwd, true);
    assert!(warnings.is_empty());
    assert_eq!(
        settings.hidden_models.get("openrouter"),
        Some(&vec!["anthropic/claude-sonnet-4.5".to_string()])
    );
}

#[tokio::test]
async fn manage_models_reports_project_visibility_override() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    std::fs::create_dir_all(cwd.join(".mimir")).expect("project config dir should be created");
    std::fs::write(
        cwd.join(".mimir").join("settings.json"),
        r#"{"hiddenModels":{}}"#,
    )
    .expect("project settings should be written");
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.session.config.cwd = cwd;
    app.session.config.project_trusted = true;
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
    assert!(app.session.config.hidden_models.is_empty());
    let Overlay::Model(model) = &app.state.view.overlay else {
        panic!("expected model overlay");
    };
    assert!(!model.is_hidden(&choice));
}

#[tokio::test]
async fn trusted_project_default_override_is_detected() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    std::fs::create_dir_all(cwd.join(".mimir")).expect("project config dir should be created");
    std::fs::write(
        cwd.join(".mimir").join("settings.json"),
        r#"{"defaultProvider":"ollama","defaultModel":"project-model"}"#,
    )
    .expect("project settings should be written");
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.session.config.cwd = cwd;
    app.session.config.project_trusted = true;
    app.config_store()
        .save_global_default_model("ollama", "global-model")
        .expect("global default should save");

    assert!(app.trusted_project_overrides_default_model("ollama", "global-model"));
    assert!(!app.trusted_project_overrides_default_model("ollama", "project-model"));
}

#[tokio::test]
async fn model_selector_uses_models_json_and_persists_default() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    std::fs::create_dir_all(app.config_store().agent_dir())
        .expect("agent config dir should be created");
    std::fs::write(
        app.config_store().models_path(),
        r#"{"providers":{"ollama":{"name":"Ollama","baseUrl":"http://localhost:11434/v1","api":"openai-chat-completions","auth":"required","env":["OLLAMA_API_KEY"],"models":{"qwen2.5-coder:7b":{"name":"Qwen 2.5 Coder","limit":{"context":128000}}}}}}"#,
    )
    .expect("models config should be written");
    app.config_store()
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

    app.connect_model_choice(&choice);
    finish_loading(&mut app).await;

    let (settings, warnings) = app
        .config_store()
        .load_settings_with_project(&app.session.config.cwd, true);
    assert!(warnings.is_empty());
    assert_eq!(
        app.session
            .connection
            .as_ref()
            .map(crate::llm::connection::Connection::display_label)
            .as_deref(),
        Some("ollama/qwen2.5-coder:7b")
    );
    assert_eq!(settings.default_provider.as_deref(), Some("ollama"));
    assert_eq!(settings.default_model.as_deref(), Some("qwen2.5-coder:7b"));
}

#[tokio::test]
async fn provider_model_refresh_caches_new_rows_without_mutating_models_json() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    std::fs::create_dir_all(app.config_store().agent_dir())
        .expect("agent config dir should be created");
    std::fs::write(
        app.config_store().models_path(),
        r#"{"providers":{"custom-gateway-test":{"name":"Gateway","baseUrl":"https://gateway.test/v1","api":"openai-responses","auth":"required","models":{"model-old":{}}}}}"#,
    )
    .expect("models config should be written");
    let original_models = std::fs::read_to_string(app.config_store().models_path()).unwrap();
    app.config_store()
        .save_provider_api_key("custom-gateway-test", "sk-test")
        .expect("provider key should be saved");
    app.open_model_settings();
    let request_id = 42;
    let Overlay::Model(overlay) = &mut app.state.view.overlay else {
        panic!("expected model overlay");
    };
    assert!(matches!(
        overlay.selected_action(),
        crate::state::ModelOverlayAction::SelectModel(choice)
            if choice.provider_id == "custom-gateway-test" && choice.model == "model-old"
    ));

    overlay.begin_provider_refresh(request_id, 1);

    let queried_provider = crate::llm::connection::registry_for_session(&app.session.config)
        .provider("custom-gateway-test")
        .expect("provider should be configured")
        .clone();

    app.handle_provider_models_refreshed(
        request_id,
        vec![(
            queried_provider.clone(),
            Ok(vec!["model-old".to_string(), "model-new".to_string()]),
        )],
    );

    let Overlay::Model(overlay) = &app.state.view.overlay else {
        panic!("expected model overlay");
    };
    assert!(matches!(
        overlay.selected_action(),
        crate::state::ModelOverlayAction::SelectModel(choice)
            if choice.provider_id == "custom-gateway-test" && choice.model == "model-old"
    ));

    assert!(overlay.choices.iter().any(|choice| {
        choice.provider_id == "custom-gateway-test" && choice.model == "model-new"
    }));
    assert_eq!(
        overlay.message.as_deref(),
        Some("Provider models updated (1 refreshed)")
    );
    assert_eq!(
        std::fs::read_to_string(app.config_store().models_path()).unwrap(),
        original_models,
        "managed discovery must not write generated rows to models.json"
    );
    let discovery = std::fs::read_to_string(app.config_store().provider_discovery_cache_path())
        .expect("discovery cache should be readable");
    assert!(discovery.contains("model-new"));
    assert!(!discovery.contains("sk-test"));

    app.session
        .config
        .custom_providers
        .get_mut("custom-gateway-test")
        .expect("provider should remain configured")
        .base_url = "https://changed-gateway.test/v1".to_string();
    app.handle_provider_models_refreshed(
        request_id + 1,
        vec![(
            queried_provider,
            Ok(vec!["stale-endpoint-model".to_string()]),
        )],
    );
    let discovery = std::fs::read_to_string(app.config_store().provider_discovery_cache_path())
        .expect("discovery cache should remain readable");
    assert!(!discovery.contains("stale-endpoint-model"));
}

#[tokio::test(start_paused = true)]
async fn catalog_refresh_task_runs_hourly_and_cancels_cleanly() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.schedule_models_dev_refresh();

    let first = app
        .events
        .next()
        .await
        .expect("initial catalog refresh should publish an event");
    assert!(matches!(
        first,
        crate::app::events::Event::App(
            crate::app::events::AppEvent::ModelsDevCatalogRefreshed { .. }
        )
    ));

    tokio::time::advance(Duration::from_hours(1)).await;
    tokio::task::yield_now().await;
    let second = app
        .events
        .next()
        .await
        .expect("hourly catalog refresh should publish another event");
    assert!(matches!(
        second,
        crate::app::events::Event::App(
            crate::app::events::AppEvent::ModelsDevCatalogRefreshed { .. }
        )
    ));

    let task = app
        .catalog_refresh
        .take()
        .expect("catalog refresh task should remain active");
    task.cancellation.cancel();
    task.handle
        .await
        .expect("catalog refresh task should stop without panicking");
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

    app.connect_model("model-a").unwrap();
    finish_loading(&mut app).await;

    let (settings, warnings) = app
        .config_store()
        .load_settings_with_project(&app.session.config.cwd, true);
    let (auth, auth_warnings) = app.config_store().load_auth();
    assert!(warnings.is_empty());
    assert!(auth_warnings.is_empty());
    assert_eq!(settings.default_provider.as_deref(), Some("custom-local"));
    assert_eq!(settings.default_model.as_deref(), Some("model-a"));
    assert!(matches!(
        auth.get("custom-local"),
        Some(mimir_provider::registry::ProviderCredential::ApiKey(key))
            if key.key() == "sk-test"
    ));
    assert!(
        !std::fs::read_to_string(app.config_store().models_path())
            .unwrap()
            .contains("apiKey")
    );
}

#[tokio::test]
async fn stale_login_model_fetch_result_after_reopen_is_ignored() {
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

    app.handle_login_models_fetched(
        stale_request_id,
        Ok(crate::llm::connection::FetchedModels {
            models: vec!["stale-model".to_string()],
            live: false,
        }),
    );

    let Overlay::Login(login) = &app.state.view.overlay else {
        panic!("login overlay should remain open");
    };
    assert_eq!(login.stage, crate::state::LoginStage::Validating);
    assert!(login.models.is_empty());
}

#[tokio::test]
async fn stale_chatgpt_oauth_completion_is_ignored() {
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
        Ok(mimir_provider::registry::ProviderCredential::oauth(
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
        Ok(mimir_provider::registry::ProviderCredential::oauth(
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
    let models = crate::llm::connection::fetch_models_detailed(draft)
        .await
        .expect("ChatGPT should use its projected catalog models")
        .models;
    assert_eq!(
        models,
        vec![
            "gpt-5.5".to_string(),
            "gpt-5.6-luna".to_string(),
            "gpt-5.6-sol".to_string(),
            "gpt-5.6-terra".to_string(),
            "gpt-6-astra".to_string(),
            "gpt-6-luna".to_string(),
            "gpt-6-sol".to_string(),
        ]
    );
    let selectable = crate::llm::connection::selectable_model_rows(
        &app.session.config,
        &app.provider_credentials,
    );
    assert!(selectable.iter().any(|row| {
        row.provider_id == "chatgpt"
            && row.model_id == "gpt-6-luna"
            && row.model_name.as_deref() == Some("GPT-6 Luna")
    }));

    app.handle_login_models_fetched(
        validation_request_id,
        Ok(crate::llm::connection::FetchedModels {
            models,
            live: false,
        }),
    );
    let Overlay::Login(login) = &app.state.view.overlay else {
        panic!("provider connector should remain open");
    };
    assert_eq!(login.stage, crate::state::LoginStage::ModelPicker);
    let connection = login
        .connection_for_model("gpt-5.6-sol")
        .expect("a projected ChatGPT model should resolve");
    assert_eq!(
        connection.resolved().unwrap().api_format,
        mimir_provider::registry::ApiFormat::ChatGptResponses
    );
}

#[tokio::test]
async fn new_session_event_resets_ui_state_and_preserves_model_config() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let old_id = app.session.config.id.clone();
    let old_cwd = app.session.config.cwd.clone();
    app.session.config.default_provider = Some("openai".to_string());
    app.session.config.default_model = Some("gpt-test".to_string());
    app.state.push_user("old prompt");
    app.state.insert_str("draft prompt");
    app.state.view.overlay = Overlay::Commands(Box::new(crate::commands::CommandPalette::dialog(
        crate::commands::test_command_snapshot(),
    )));

    app.handle_event(Event::App(AppEvent::NewSession))
        .await
        .unwrap();
    finish_loading(&mut app).await;

    assert_ne!(app.session.config.id, old_id);
    assert_eq!(app.session.config.cwd, old_cwd);
    assert_eq!(
        app.session.config.default_provider.as_deref(),
        Some("openai")
    );
    assert_eq!(
        app.session.config.default_model.as_deref(),
        Some("gpt-test")
    );
    assert!(app.state.transcript.turns.is_empty());
    assert_eq!(app.state.prompt.text(), "draft prompt");
    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert!(app.pending_transition.is_none());
    assert_eq!(app.state.view.status, "New session · connect a model");
}

#[tokio::test]
async fn new_session_with_saved_provider_replaces_host_with_attached_model() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let old_id = app.session.config.id.clone();
    app.session.connection = Some(text_only_connection());
    app.state.push_user("old prompt");
    app.state.insert_str("draft prompt");

    app.handle_event(Event::App(AppEvent::NewSession))
        .await
        .unwrap();
    finish_loading(&mut app).await;

    assert_ne!(app.session.config.id, old_id);
    assert!(app.state.transcript.turns.is_empty());
    assert_eq!(app.state.prompt.text(), "draft prompt");
    assert!(app.controller().host_for_test().session.has_agent());
    assert_eq!(app.state.view.status, "New session");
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

    finish_loading(&mut app).await;
    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert_eq!(
        app.session.config.thinking_effort,
        crate::session::ThinkingEffort::Low
    );
    assert_eq!(app.state.view.status, "Thinking effort switched to low");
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

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();
    assert!(matches!(app.state.view.overlay, Overlay::None));
}

#[tokio::test]
async fn full_command_palette_hides_model_while_streaming() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);
    app.submit_prompt(prompt_submission("keep streaming")).await;
    assert!(app.controller().is_busy());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('k'), KeyModifiers::CONTROL))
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

    let Overlay::Commands(commands) = &app.state.view.overlay else {
        panic!("unavailable model command must not open an overlay");
    };
    assert!(commands.filtered_commands().is_empty());
    assert!(app.controller().is_busy());
    app.controller().cancel();
}

#[tokio::test]
async fn command_palette_model_escape_returns_to_palette() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig::with_id(tempdir.path(), "fresh-session");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);

    app.handle_key_events(KeyEvent::new(KeyCode::Char('k'), KeyModifiers::CONTROL))
        .await
        .unwrap();
    assert!(matches!(app.state.view.overlay, Overlay::Commands(_)));

    for character in ['m', 'o', 'd', 'e', 'l'] {
        app.handle_key_events(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE))
            .await
            .unwrap();
    }

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();
    assert!(matches!(app.state.view.overlay, Overlay::Model(_)));

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();
    let Overlay::Commands(commands) = &app.state.view.overlay else {
        panic!("expected command palette");
    };
    assert_eq!(commands.filter.text(), "model");

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();
    assert!(matches!(app.state.view.overlay, Overlay::None));
}

#[tokio::test]
async fn image_submit_blocks_non_vision_model_and_preserves_draft() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent(&mut app);
    app.session.connection = Some(text_only_connection());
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
async fn effort_changed_during_streaming_survives_state_updates_and_cancellation() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);
    app.submit_prompt(prompt_submission("keep working")).await;
    wait_for_active_session_entry(&mut app).await;
    app.set_thinking_effort(ThinkingEffort::High, None);
    finish_loading(&mut app).await;
    assert!(app.controller().is_busy());
    assert_eq!(
        app.controller().configuration().selected.reasoning,
        ThinkingEffort::High
    );
    app.handle_session_update(Ok((None, crate::runtime::controller::SessionUpdate::State)))
        .await;
    assert_eq!(app.session.config.thinking_effort, ThinkingEffort::High);
    app.controller().cancel();
    drain_until_idle(&mut app).await;
    let completion = app
        .controller()
        .acquire_prompt()
        .unwrap()
        .run(mimir_agent::RunInput::new("/goal"))
        .await
        .unwrap();
    assert!(completion.outcome.is_ok());
    drop(completion);
    assert_eq!(
        app.controller().presentation().config.thinking_effort,
        ThinkingEffort::High
    );
}

#[tokio::test]
async fn tui_settings_preserve_a_plugins_pending_model_and_subagent_preferences() {
    use crate::runtime::config::SessionConfigChange;
    let temp = tempfile::tempdir().unwrap();
    let mut config = SessionConfig::with_id(temp.path(), "settings-composition");
    let mut model = mimir_provider::registry::ModelSpec::new("pending-model");
    model.capabilities.thinking = true;
    let provider = mimir_provider::registry::ProviderSpec {
        id: "pending".into(),
        name: "Pending".into(),
        base_url: "http://localhost".into(),
        api_format: mimir_provider::registry::ApiFormat::OpenAiChatCompletions,
        credential_kind: mimir_provider::registry::CredentialKind::ApiKey,
        auth: mimir_provider::registry::AuthRequirement::None,
        env_keys: Vec::new(),
        headers: Vec::new(),
        cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
        cache_hints_configured: false,
        default_model: model.id.clone(),
        models: vec![model],
    };
    config
        .custom_providers
        .insert(provider.id.clone(), provider.clone());
    let active = text_only_connection();
    let pending = crate::llm::connection::ConnectionDraft::new(
        provider,
        mimir_provider::registry::AuthStore::no_credentials(),
    )
    .with_model("pending-model")
    .unwrap();
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), config);
    app.session.connection = Some(active);
    let occupied = app.controller().acquire_prompt().unwrap();
    app.controller()
        .configure(SessionConfigChange {
            provider: Some(pending.provider_id().into()),
            model: Some(pending.model().into()),
            ..Default::default()
        })
        .await
        .unwrap();
    app.set_thinking_effort(ThinkingEffort::High, None);
    finish_loading(&mut app).await;
    let mut subagents = app.session.config.subagents.clone();
    subagents.max_concurrent = 2;
    app.set_subagent_settings(subagents, crate::state::SubagentSetting::MaxConcurrent);
    finish_loading(&mut app).await;
    let selection = app.controller().configuration();
    assert_eq!(selection.selected.model.as_deref(), Some(pending.model()));
    assert_eq!(selection.selected.reasoning, ThinkingEffort::High);
    assert_eq!(selection.settings.subagents.max_concurrent, 2);
    drop(occupied);
    let completion = app
        .controller()
        .acquire_prompt()
        .unwrap()
        .run(mimir_agent::RunInput::new("/goal"))
        .await
        .unwrap();
    assert!(completion.outcome.is_ok());
    drop(completion);
    app.handle_session_update(Ok((None, crate::runtime::controller::SessionUpdate::State)))
        .await;
    assert_eq!(
        app.session.connection.as_ref().unwrap().model(),
        pending.model()
    );
    assert_eq!(app.session.config.subagents.max_concurrent, 2);
    assert_eq!(
        app.controller()
            .host_for_test()
            .config()
            .subagents
            .max_concurrent,
        2
    );
}

#[tokio::test]
async fn loading_keeps_input_live_and_preserves_draft_on_failure() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let old_id = app.session.config.id.clone();
    let (finish, wait) = tokio::sync::oneshot::channel();
    app.start_transition("Updating settings…", async move {
        wait.await.unwrap();
        Err("deliberately delayed failure".into())
    });
    app.handle_key_events(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(app.state.prompt.text(), "x");
    assert!(!app.controller().is_busy());
    app.start_new_session();
    assert_eq!(app.session.config.id, old_id);
    finish.send(()).unwrap();
    finish_loading(&mut app).await;
    assert_eq!(app.state.prompt.text(), "x");
    assert_eq!(app.session.config.id, old_id);
    assert!(app.state.view.status.contains("draft retained"));
}
