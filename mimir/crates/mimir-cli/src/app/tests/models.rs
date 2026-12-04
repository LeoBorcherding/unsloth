use super::super::*;

use super::support::*;
use crate::session::ThinkingEffort;

#[tokio::test]
async fn connected_provider_initializes_context_window_before_first_turn() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.set_connected_provider(text_only_connection());

    assert_eq!(app.state.stats.context_usage.used_prompt_tokens, 0);
    assert_eq!(app.state.stats.context_window, 128_000);
}

#[tokio::test]
async fn web_search_setting_switches_the_registered_tool_in_place() {
    struct EnvRestore {
        name: &'static str,
        previous: Option<std::ffi::OsString>,
    }
    impl EnvRestore {
        fn remove(name: &'static str) -> Self {
            let previous = std::env::var_os(name);
            // SAFETY: no other test in this binary reads or writes this variable.
            unsafe { std::env::remove_var(name) };
            Self { name, previous }
        }
    }
    impl Drop for EnvRestore {
        fn drop(&mut self) {
            if let Some(value) = &self.previous {
                // SAFETY: no other test in this binary reads or writes this variable.
                unsafe { std::env::set_var(self.name, value) };
            }
        }
    }

    let _firecrawl = EnvRestore::remove("FIRECRAWL_API_KEY");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig::with_id(tempdir.path(), "web-search-provider");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    let registered_snapshot = app
        .controller()
        .host_for_test()
        .tool_catalog
        .view()
        .snapshot();
    let registered = registered_snapshot
        .get(mimir_tools::tool_names::WEB_SEARCH)
        .expect("web search is always advertised");

    app.set_web_search_provider(mimir_tools::web_search::WebSearchProvider::Firecrawl);
    finish_loading(&mut app).await;

    let current = app
        .controller()
        .host_for_test()
        .tool_catalog
        .view()
        .snapshot()
        .get(mimir_tools::tool_names::WEB_SEARCH)
        .expect("web search stays advertised")
        .generation();
    // Switching providers leaves the tool definition and its catalog entry alone.
    assert_eq!(current, registered.generation());
    assert_eq!(
        app.session.config.web_search_provider,
        mimir_tools::web_search::WebSearchProvider::Firecrawl
    );
    let context = mimir_tools::ToolContext {
        working_dir: tempdir.path().to_path_buf(),
        session_id: "web-search-provider".to_string(),
        cancel_token: tokio_util::sync::CancellationToken::new(),
        tool_call_id: None,
        invocation_id: None,
        invocation_deadline: None,
        session_mode: mimir_agent::SessionMode::Build,
        tool_runtime: mimir_tools::ToolRuntimeState::new(),
        extensions: mimir_tools::Extensions::default(),
    };
    // The key check runs before any network I/O.
    let result = registered
        .tool()
        .execute(
            json!({"objective": "catalog", "queries": ["catalog"]}),
            &context,
        )
        .await;
    assert!(result.is_error);
    assert!(
        result
            .content
            .contains("set to firecrawl, which needs FIRECRAWL_API_KEY"),
        "{}",
        result.content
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
    assert!(app.state.transcript.turns.iter().any(|turn| {
        turn.text_content()
            .contains("Thinking effort switched to max")
    }));
}

#[tokio::test]
async fn slash_effort_maps_explicit_value_to_current_model_capability() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig::with_id(tempdir.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    app.session.connection = Some(reasoning_connection(Some(
        mimir_provider::registry::ThinkingLevelMap::from_effort_values(["high", "max"]),
    )));

    app.submit_prompt(prompt_submission("/effort low")).await;
    finish_loading(&mut app).await;

    assert_eq!(
        app.session.config.thinking_effort,
        crate::session::ThinkingEffort::High
    );
    assert!(app.state.transcript.turns.iter().any(|turn| {
        turn.text_content()
            .contains("Thinking effort switched to high (mapped from low)")
    }));
}
#[tokio::test]
async fn unknown_reasoning_controls_are_default_and_not_selectable() {
    let tempdir = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tempdir.path(), "unknown-controls");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    app.session.connection = Some(reasoning_connection(None));
    assert_eq!(app.footer_thinking_effort_label(), "default");
    app.submit_prompt(prompt_submission("/effort off")).await;
    assert_eq!(
        app.session.config.thinking_effort,
        crate::session::ThinkingEffort::High
    );
    assert!(app.state.transcript.turns.iter().any(|turn| {
        turn.text_content()
            .contains("no declared reasoning controls")
    }));
    for (width, height) in [(80, 24), (120, 40)] {
        let area = ratatui::layout::Rect::new(0, 0, width, height);
        let mut buffer = ratatui::buffer::Buffer::empty(area);
        crate::ui::render_app_for_test(&mut app, area, &mut buffer);
        let rendered: String = buffer
            .content
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect();
        assert!(rendered.contains("default"), "{width}x{height}: {rendered}");
    }
}

#[tokio::test]
async fn model_selector_opens_without_credentials_ui() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.open_model_settings();

    let Overlay::Model(model) = &app.state.view.overlay else {
        panic!("expected model overlay");
    };
    assert_eq!(model.query.text(), "");
    assert!(matches!(model.phase, crate::state::ModelPhase::Browse));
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
            .inventory()
            .models
            .iter()
            .any(|choice| choice.provider_id == "openrouter")
    );
    let openrouter = model
        .inventory()
        .providers
        .iter()
        .find(|provider| provider.id == "openrouter")
        .expect("openrouter is listed");
    assert_eq!(openrouter.status, crate::state::ProviderStatus::Configured);
}

#[tokio::test]
async fn unconfigured_provider_is_a_setup_row_without_models() {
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
            .inventory()
            .models
            .iter()
            .all(|choice| choice.provider_id != "cortecs-test")
    );
    let cortecs = model
        .inventory()
        .providers
        .iter()
        .find(|provider| provider.id == "cortecs-test")
        .expect("setup candidates stay in the inventory");
    assert_eq!(cortecs.status, crate::state::ProviderStatus::Unconfigured);
    assert!(
        cortecs.search_only,
        "providers nobody set up are left to search"
    );
    let builtin = model
        .inventory()
        .providers
        .iter()
        .find(|provider| provider.id == "anthropic")
        .expect("built-in providers are listed");
    assert!(
        !builtin.search_only,
        "built-in providers stay listed without a key"
    );
}

#[tokio::test]
async fn model_selector_filters_hidden_models_until_shown() {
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

    let Overlay::Model(model) = &mut app.state.view.overlay else {
        panic!("expected model overlay");
    };
    let listed = |model: &crate::state::ModelOverlay| {
        model
            .provider_rows()
            .iter()
            .flat_map(|row| row.models.iter().map(|choice| choice.model.clone()))
            .collect::<Vec<_>>()
    };
    assert!(!listed(model).iter().any(|model| model == hidden_model));
    model.toggle_show_hidden();
    assert!(listed(model).iter().any(|model| model == hidden_model));
}

#[tokio::test]
async fn model_selector_keeps_each_provider_model_order() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    std::fs::create_dir_all(app.config_store().agent_dir())
        .expect("agent config dir should be created");
    std::fs::write(
        app.config_store().models_path(),
        r#"{"providers":{"ordered-test":{"name":"Ordered Test","baseUrl":"https://api.ordered.test/v1","api":"openai-chat-completions","auth":"required","models":{"model-2":{},"model-10":{},"model-1":{}}}}}"#,
    )
    .expect("models config should be written");
    app.config_store()
        .save_provider_api_key("ordered-test", "sk-test")
        .expect("auth should save");

    app.open_model_settings();
    let Overlay::Model(model) = &app.state.view.overlay else {
        panic!("expected model overlay");
    };
    assert!(
        model
            .inventory()
            .providers
            .iter()
            .any(|provider| provider.id == "ordered-test" && !provider.search_only),
        "a configured provider stays listed"
    );

    let Overlay::Model(model) = &app.state.view.overlay else {
        panic!("expected model overlay");
    };
    let listed = model
        .provider_rows()
        .iter()
        .filter(|row| row.id == "ordered-test")
        .flat_map(|row| row.models.iter().map(|choice| choice.model.clone()))
        .collect::<Vec<_>>();
    assert_eq!(listed, ["model-2", "model-10", "model-1"]);
}

#[tokio::test]
async fn model_selector_keeps_provider_order_when_one_is_configured() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.config_store()
        .save_provider_api_key("anthropic", "sk-test")
        .expect("auth should save");

    app.open_model_settings();

    let Overlay::Model(model) = &app.state.view.overlay else {
        panic!("expected model overlay");
    };
    let listed = model
        .inventory()
        .providers
        .iter()
        .map(|provider| provider.id.as_str())
        .collect::<Vec<_>>();
    let registry = mimir_provider::registry::ProviderRegistry::builtin();
    let builtin = registry
        .providers()
        .iter()
        .map(|provider| provider.id.as_str())
        .collect::<Vec<_>>();
    assert_eq!(listed[..builtin.len()], builtin[..]);
    let position = |id: &str| listed.iter().position(|listed| *listed == id).unwrap();
    assert_eq!(position("openai"), position("chatgpt") + 1);
    assert!(
        position("anthropic") > position("openai"),
        "configured providers stay in place"
    );
}

fn openrouter_overlay(choice: &crate::state::ModelChoice) -> Overlay {
    Overlay::Model(Box::new(crate::state::ModelOverlay::new(
        crate::state::ModelInventory {
            providers: vec![crate::state::ProviderEntry {
                id: choice.provider_id.clone(),
                name: choice.provider_name.clone(),
                status: crate::state::ProviderStatus::Configured,
                eligible: true,
                search_only: false,
                spec: None,
            }],
            models: vec![choice.clone()],
            ..Default::default()
        },
        1,
    )))
}

fn openrouter_choice() -> crate::state::ModelChoice {
    crate::state::ModelChoice::new(
        "openrouter".to_string(),
        "OpenRouter".to_string(),
        "anthropic/claude-sonnet-4.5".to_string(),
    )
}

fn model_notice(app: &App) -> Option<crate::state::ModelNotice> {
    let Overlay::Model(model) = &app.state.view.overlay else {
        panic!("expected model overlay");
    };
    model.notice.clone()
}

#[tokio::test]
async fn inline_visibility_toggle_saves_globally_and_reports_the_effect() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let choice = openrouter_choice();
    app.state.view.overlay = openrouter_overlay(&choice);

    app.toggle_model_visibility(&choice);

    let (settings, warnings) = app
        .config_store()
        .load_settings_with_project(&app.session.config.cwd, true);
    assert!(warnings.is_empty());
    assert_eq!(
        settings.hidden_models.get("openrouter"),
        Some(&vec!["anthropic/claude-sonnet-4.5".to_string()])
    );
    assert_eq!(
        model_notice(&app),
        Some(crate::state::ModelNotice::Info(
            "Hidden from selection.".to_string()
        ))
    );

    app.toggle_model_visibility(&choice);
    assert_eq!(
        model_notice(&app),
        Some(crate::state::ModelNotice::Info(
            "Visible in selection again.".to_string()
        ))
    );
}

#[tokio::test]
async fn project_visibility_override_is_reported_not_claimed() {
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
    let choice = openrouter_choice();
    app.state.view.overlay = openrouter_overlay(&choice);

    app.toggle_model_visibility(&choice);

    assert!(app.session.config.hidden_models.is_empty());
    let Overlay::Model(model) = &app.state.view.overlay else {
        panic!("expected model overlay");
    };
    assert!(!model.is_hidden(&choice));
    assert!(model.inventory().project_controls_visibility);
    assert_eq!(
        model.notice,
        Some(crate::state::ModelNotice::Info(
            "Saved globally; project visibility is unchanged.".to_string()
        ))
    );
}

#[tokio::test]
async fn hiding_the_saved_default_keeps_it_and_says_so() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let model_id = "anthropic/claude-sonnet-4.5";
    seed_openrouter_catalog(app.config_store(), model_id);
    app.config_store()
        .save_provider_api_key("openrouter", "sk-test")
        .expect("auth should save");
    app.config_store()
        .save_global_default_model("openrouter", model_id)
        .expect("default should save");
    app.open_model_settings();
    let choice = {
        let Overlay::Model(model) = &app.state.view.overlay else {
            panic!("expected model overlay");
        };
        model
            .selected_model()
            .expect("the saved default is highlighted")
    };
    assert_eq!(choice.qualified_id(), format!("openrouter/{model_id}"));

    app.toggle_model_visibility(&choice);

    let (settings, _) = app
        .config_store()
        .load_settings_with_project(&app.session.config.cwd, true);
    assert_eq!(settings.default_provider.as_deref(), Some("openrouter"));
    assert_eq!(settings.default_model.as_deref(), Some(model_id));
    let Overlay::Model(model) = &app.state.view.overlay else {
        panic!("expected model overlay");
    };
    assert!(model.is_hidden(&choice) && model.is_default(&choice));
    assert_eq!(
        model.notice,
        Some(crate::state::ModelNotice::Info(
            "Hidden from selection. Your saved default is unchanged.".to_string()
        ))
    );
}

fn write_ollama_models(app: &App) {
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
}

fn ollama_choice(app: &App) -> crate::state::ModelChoice {
    let Overlay::Model(model) = &app.state.view.overlay else {
        panic!("expected model overlay");
    };
    let choice = model
        .inventory()
        .models
        .iter()
        .find(|choice| choice.provider_id == "ollama" && choice.model == "qwen2.5-coder:7b")
        .expect("custom ollama model should be listed")
        .clone();
    assert_eq!(choice.display_label(), "Ollama/Qwen 2.5 Coder");
    choice
}

#[tokio::test]
async fn model_selector_uses_models_json_and_persists_default() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    write_ollama_models(&app);
    app.open_model_settings();
    let choice = ollama_choice(&app);

    app.select_model(&choice);
    assert!(
        matches!(&app.state.view.overlay, Overlay::Model(model) if matches!(model.phase, crate::state::ModelPhase::Pending { .. })),
        "the picker waits for the configuration outcome"
    );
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
    assert!(matches!(app.state.view.overlay, Overlay::None));
}

#[tokio::test]
async fn default_save_failure_keeps_the_active_model_and_reports_it() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    write_ollama_models(&app);
    app.open_model_settings();
    let choice = ollama_choice(&app);
    std::fs::create_dir_all(app.config_store().settings_path())
        .expect("a directory in place of settings.json makes the save fail");

    app.select_model(&choice);
    finish_loading(&mut app).await;

    assert_eq!(
        app.session
            .connection
            .as_ref()
            .map(crate::llm::connection::Connection::display_label)
            .as_deref(),
        Some("ollama/qwen2.5-coder:7b")
    );
    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert!(app.state.transcript.turns.iter().any(|turn| {
        turn.text_content()
            .contains("Using ollama/qwen2.5-coder:7b; default could not be saved")
    }));
}

#[tokio::test]
async fn unresolvable_model_keeps_the_picker_query_and_highlight() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let choice = openrouter_choice();
    app.state.view.overlay = openrouter_overlay(&choice);
    if let Overlay::Model(model) = &mut app.state.view.overlay {
        model.query.insert_str("claude");
    }

    app.select_model(&choice);

    let Overlay::Model(model) = &app.state.view.overlay else {
        panic!("a resolution failure keeps the picker");
    };
    assert!(matches!(model.phase, crate::state::ModelPhase::Browse));
    assert_eq!(model.query.text(), "claude");
    assert_eq!(model.selected_model(), Some(choice));
    assert!(matches!(
        &model.notice,
        Some(crate::state::ModelNotice::Error(message))
            if message.starts_with("Could not use OpenRouter/anthropic/claude-sonnet-4.5:")
    ));
    assert!(app.pending_transition.is_none());
}

#[tokio::test]
async fn configuration_failure_restores_the_retained_picker() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let choice = openrouter_choice();
    app.state.view.overlay = openrouter_overlay(&choice);
    let transition = app
        .start_transition(async { Err("provider rejected the model".to_string()) })
        .expect("no other transition is pending");
    if let Overlay::Model(model) = &mut app.state.view.overlay {
        model.query.insert_str("sonnet");
        model.begin_pending(transition);
    }

    finish_loading(&mut app).await;

    let Overlay::Model(model) = &app.state.view.overlay else {
        panic!("the failed configuration returns to the picker");
    };
    assert!(matches!(model.phase, crate::state::ModelPhase::Browse));
    assert_eq!(model.query.text(), "sonnet");
    assert_eq!(
        model.notice,
        Some(crate::state::ModelNotice::Error(
            "Could not use this model: provider rejected the model".to_string()
        ))
    );
    assert!(
        !app.state
            .transcript
            .turns
            .iter()
            .any(|turn| turn.text_content().contains("Could not finish loading"))
    );
}

#[tokio::test]
async fn late_configuration_result_does_not_reopen_a_closed_picker() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let choice = openrouter_choice();
    app.state.view.overlay = openrouter_overlay(&choice);
    let transition = app
        .start_transition(async { Err("too late".to_string()) })
        .expect("no other transition is pending");
    if let Overlay::Model(model) = &mut app.state.view.overlay {
        model.begin_pending(transition);
    }
    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();
    assert!(matches!(app.state.view.overlay, Overlay::None));

    finish_loading(&mut app).await;

    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert!(app.state.transcript.turns.iter().any(|turn| {
        turn.text_content()
            .contains("Could not finish loading: too late")
    }));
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
    assert_eq!(
        overlay.selected_model().map(|choice| choice.qualified_id()),
        Some("custom-gateway-test/model-old".to_string())
    );
    overlay.refresh_request = Some(request_id);

    let queried_provider = crate::llm::connection::registry_for_session(&app.session.config)
        .provider("custom-gateway-test")
        .expect("provider should be configured")
        .clone();

    app.handle_provider_models_refreshed(
        request_id,
        vec![(
            queried_provider.clone(),
            Ok(vec![
                mimir_provider::DiscoveredModel {
                    id: "model-old".into(),
                    metadata: mimir_provider::DiscoveredModelMetadata::default(),
                },
                mimir_provider::DiscoveredModel {
                    id: "model-new".into(),
                    metadata: mimir_provider::DiscoveredModelMetadata::default(),
                },
            ]),
        )],
    );

    let Overlay::Model(overlay) = &app.state.view.overlay else {
        panic!("expected model overlay");
    };
    assert_eq!(
        overlay.selected_model().map(|choice| choice.qualified_id()),
        Some("custom-gateway-test/model-old".to_string()),
        "refresh keeps the highlighted identity"
    );
    assert!(overlay.inventory().models.iter().any(|choice| {
        choice.provider_id == "custom-gateway-test" && choice.model == "model-new"
    }));
    assert_eq!(
        overlay.notice,
        Some(crate::state::ModelNotice::Info(
            "Provider models updated (1 refreshed)".to_string()
        ))
    );
    assert_eq!(overlay.refresh_request, None);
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
            Ok(vec![mimir_provider::DiscoveredModel {
                id: "stale-endpoint-model".into(),
                metadata: mimir_provider::DiscoveredModelMetadata::default(),
            }]),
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

fn custom_setup_overlay(request_id: u64) -> Overlay {
    let mut login = crate::state::LoginOverlay::custom();
    login.name.insert_str("Local");
    login.base_url.insert_str("http://localhost:11434");
    login.api_key.insert_str("sk-test");
    let draft = login.custom_connection_draft(None).unwrap();
    login.begin_validating(request_id, draft);
    let mut model =
        crate::state::ModelOverlay::new(crate::state::ModelInventory::default(), request_id);
    model.begin_setup(login);
    Overlay::Model(Box::new(model))
}

#[tokio::test]
async fn custom_draft_is_browsable_and_saved_only_on_model_selection() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.view.overlay = custom_setup_overlay(2);
    let cache_before = std::fs::read(app.config_store().provider_discovery_cache_path()).ok();

    app.handle_login_models_fetched(
        2,
        Ok(crate::llm::connection::FetchedModels {
            models: vec![
                mimir_provider::DiscoveredModel {
                    id: "model-a".into(),
                    metadata: mimir_provider::DiscoveredModelMetadata::default(),
                },
                mimir_provider::DiscoveredModel {
                    id: "model-b".into(),
                    metadata: mimir_provider::DiscoveredModelMetadata::default(),
                },
            ],
            live: true,
        }),
    );

    let choice = {
        let Overlay::Model(model) = &app.state.view.overlay else {
            panic!("expected model overlay");
        };
        assert!(matches!(model.phase, crate::state::ModelPhase::Browse));
        model
            .selected_model()
            .expect("the staged model is highlighted")
    };
    assert_eq!(choice.qualified_id(), "custom-local/model-a");
    assert!(
        !app.config_store()
            .load_auth()
            .0
            .contains_key("custom-local")
    );
    assert!(
        !std::fs::read_to_string(app.config_store().models_path())
            .unwrap_or_default()
            .contains("custom-local"),
        "a validated draft is not saved before selection"
    );
    assert_eq!(
        std::fs::read(app.config_store().provider_discovery_cache_path()).ok(),
        cache_before,
        "a live listing stays unsaved with its custom draft"
    );
    app.select_model(&choice);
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
    let cache: serde_json::Value = serde_json::from_slice(
        &std::fs::read(app.config_store().provider_discovery_cache_path()).unwrap(),
    )
    .unwrap();
    assert_eq!(
        cache["providers"][0]["models"],
        serde_json::to_value(fetched(&["model-a", "model-b"]).models).unwrap(),
        "selection persists the validated listing with its provider"
    );
}

#[tokio::test]
async fn native_key_saves_before_discovery_and_failure_returns_to_browsing() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    std::fs::create_dir_all(app.config_store().agent_dir())
        .expect("agent config dir should be created");
    std::fs::write(
        app.config_store().models_path(),
        r#"{"providers":{"gateway-test":{"name":"Gateway","baseUrl":"http://127.0.0.1:9/v1","api":"openai-chat-completions","auth":"required","models":{"model-a":{}}}}}"#,
    )
    .expect("models config should be written");
    app.open_model_settings();
    let spec = crate::llm::connection::registry_for_session(&app.session.config)
        .provider("gateway-test")
        .cloned()
        .expect("gateway provider is configured");
    if let Overlay::Model(model) = &mut app.state.view.overlay {
        model.query.insert_str("gate");
        let mut login = crate::state::LoginOverlay::for_provider(spec);
        login.api_key.insert_str("sk-gateway");
        model.begin_setup(login);
    }

    app.submit_setup();

    assert!(
        matches!(
            app.config_store().load_auth().0.get("gateway-test"),
            Some(mimir_provider::registry::ProviderCredential::ApiKey(key))
                if key.key() == "sk-gateway"
        ),
        "the key is saved before discovery finishes"
    );
    let request_id = {
        let Overlay::Model(model) = &app.state.view.overlay else {
            panic!("expected model overlay");
        };
        let crate::state::ModelPhase::Setup(login) = &model.phase else {
            panic!("discovery runs inside setup");
        };
        assert_eq!(login.stage, crate::state::LoginStage::Validating);
        login.request_id
    };
    app.handle_login_models_fetched(request_id + 100, Err("stale".to_string()));
    assert!(matches!(
        &app.state.view.overlay,
        Overlay::Model(model) if matches!(model.phase, crate::state::ModelPhase::Setup(_))
    ));

    app.handle_login_models_fetched(request_id, Err("connection refused".to_string()));

    let Overlay::Model(model) = &app.state.view.overlay else {
        panic!("expected model overlay");
    };
    assert!(matches!(model.phase, crate::state::ModelPhase::Browse));
    assert_eq!(model.query.text(), "gate");
    assert_eq!(
        model.notice,
        Some(crate::state::ModelNotice::Error(
            "Key saved; model discovery failed: connection refused".to_string()
        ))
    );
    assert_eq!(
        model.selected_model().map(|choice| choice.qualified_id()),
        Some("gateway-test/model-a".to_string())
    );
    app.model_work.drain().await;
    assert_eq!(app.model_work.retained(), 0);
}

#[tokio::test]
async fn stale_login_model_fetch_result_after_reopen_is_ignored() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.view.overlay = custom_setup_overlay(1);
    let stale_request_id = app.next_background_request_id();
    let fresh_request_id = app.next_background_request_id();
    app.state.view.overlay = custom_setup_overlay(fresh_request_id);
    assert_ne!(stale_request_id, fresh_request_id);

    app.handle_login_models_fetched(
        stale_request_id,
        Ok(crate::llm::connection::FetchedModels {
            models: vec![mimir_provider::DiscoveredModel {
                id: "stale-model".into(),
                metadata: mimir_provider::DiscoveredModelMetadata::default(),
            }],
            live: false,
        }),
    );

    let Overlay::Model(model) = &app.state.view.overlay else {
        panic!("model overlay should remain open");
    };
    let crate::state::ModelPhase::Setup(login) = &model.phase else {
        panic!("setup should remain open");
    };
    assert_eq!(login.stage, crate::state::LoginStage::Validating);
    assert!(login.models.is_empty());
}

/// Serves one ChatGPT model listing locally, so discovery stays offline, and returns
/// the lowercased request it received.
async fn serve_chatgpt_listing() -> (std::net::SocketAddr, tokio::task::JoinHandle<String>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let (mut stream, _) = mimir_test_support::accept_request(&listener).await;
        let mut request = vec![0_u8; 4096];
        let read = stream.read(&mut request).await.unwrap();
        let body = r#"{"models":[
            {"slug":"gpt-6.1-sol","display_name":"GPT-6.1-Sol","visibility":"list","priority":3},
            {"slug":"gpt-reserve","visibility":"hide","priority":2},
            {"slug":"gpt-6.2-sol","display_name":"GPT-6.2-Sol","visibility":"list","priority":1}
        ]}"#;
        let response = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(response.as_bytes()).await.unwrap();
        String::from_utf8_lossy(&request[..read]).to_lowercase()
    });
    (address, server)
}

fn chatgpt_setup(app: &mut App, oauth_request_id: u64) {
    let provider = crate::llm::connection::registry_for_session(&app.session.config)
        .provider("chatgpt")
        .cloned()
        .expect("ChatGPT should be listed");
    let mut login = crate::state::LoginOverlay::for_provider(provider);
    login.begin_oauth_device_login(oauth_request_id);
    let mut model = crate::state::ModelOverlay::new(crate::state::ModelInventory::default(), 1);
    model.begin_setup(login);
    app.state.view.overlay = Overlay::Model(Box::new(model));
}

#[tokio::test]
async fn stale_chatgpt_oauth_completion_is_ignored() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let stale_request_id = app.next_background_request_id();
    let fresh_request_id = app.next_background_request_id();
    assert_ne!(stale_request_id, fresh_request_id);
    chatgpt_setup(&mut app, fresh_request_id);

    app.handle_chatgpt_oauth_finished(
        stale_request_id,
        Ok(mimir_provider::registry::ProviderCredential::oauth(
            "access",
            "refresh",
            1_900_000_000_000,
            Some("acct-1".to_string()),
        )),
    );

    let Overlay::Model(model) = &app.state.view.overlay else {
        panic!("model overlay should remain open");
    };
    let crate::state::ModelPhase::Setup(login) = &model.phase else {
        panic!("setup should remain open");
    };
    assert_eq!(login.stage, crate::state::LoginStage::OAuthDeviceCode);
    assert!(!app.provider_credentials.contains_key("chatgpt"));
}

#[tokio::test]
async fn chatgpt_oauth_completion_returns_to_its_resolvable_models() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let oauth_request_id = app.next_background_request_id();
    chatgpt_setup(&mut app, oauth_request_id);

    app.handle_chatgpt_oauth_finished(
        oauth_request_id,
        Ok(mimir_provider::registry::ProviderCredential::oauth(
            "access",
            "refresh",
            1_900_000_000_000,
            Some("acct-1".to_string()),
        )),
    );

    let (validation_request_id, draft) = {
        let Overlay::Model(model) = &app.state.view.overlay else {
            panic!("model overlay should remain open");
        };
        let crate::state::ModelPhase::Setup(login) = &model.phase else {
            panic!("discovery runs inside setup");
        };
        assert_eq!(login.stage, crate::state::LoginStage::Validating);
        (
            login.request_id,
            login
                .pending_connection
                .clone()
                .expect("ChatGPT validation should have a connection draft"),
        )
    };
    assert!(
        app.config_store().load_auth().0.contains_key("chatgpt"),
        "the OAuth credential is saved before discovery"
    );
    let (address, server) = serve_chatgpt_listing().await;
    let mut provider = draft.provider().clone();
    provider.base_url = format!("http://{address}/backend-api");
    let draft = crate::llm::connection::ConnectionDraft::new(
        provider,
        mimir_provider::registry::AuthStore::with_credentials(&app.config_store().load_auth().0),
    );
    let fetched = crate::llm::connection::fetch_models_detailed(draft)
        .await
        .expect("ChatGPT should list its models after sign-in");
    let request = server.await.unwrap();
    assert!(fetched.live);
    assert!(request.starts_with("get /backend-api/codex/models?client_version="));
    assert!(request.contains("chatgpt-account-id: acct-1"));
    let models = fetched.models;
    assert_eq!(
        models
            .iter()
            .map(|model| model.id.clone())
            .collect::<Vec<_>>(),
        ["gpt-6.2-sol", "gpt-6.1-sol"],
        "selectable models in ChatGPT's ranking"
    );

    app.handle_login_models_fetched(
        validation_request_id,
        Ok(crate::llm::connection::FetchedModels {
            models,
            live: false,
        }),
    );

    let Overlay::Model(model) = &app.state.view.overlay else {
        panic!("model overlay should remain open");
    };
    assert!(matches!(model.phase, crate::state::ModelPhase::Browse));
    assert_eq!(model.focus, crate::state::ModelFocus::Models);
    let row = model.selected_row().expect("ChatGPT is previewed");
    assert_eq!(row.id, "chatgpt");
    assert!(row.models.iter().any(|choice| {
        choice.model == "gpt-6.1-sol" && choice.model_name.as_deref() == Some("GPT-6.1 Sol")
    }));
    let connection = crate::llm::connection::connection_for_saved_model(
        "chatgpt",
        "gpt-6.1-sol",
        &app.session.config,
        &app.provider_credentials,
    )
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
    assert!(app.state.transcript.turns.iter().any(|turn| {
        turn.text_content()
            .contains("Thinking effort switched to low")
    }));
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
    assert_eq!(model.query.text(), "");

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
        models: vec![model].into(),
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
    app.start_transition(async move {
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
}

fn provider_status(app: &App, provider_id: &str) -> Option<crate::state::ProviderStatus> {
    let Overlay::Model(model) = &app.state.view.overlay else {
        panic!("expected model overlay");
    };
    model
        .inventory()
        .providers
        .iter()
        .find(|provider| provider.id == provider_id)
        .map(|provider| provider.status)
}

fn write_models_json(app: &App, json: &str) {
    std::fs::create_dir_all(app.config_store().agent_dir())
        .expect("agent config dir should be created");
    std::fs::write(app.config_store().models_path(), json)
        .expect("models config should be written");
}

#[tokio::test]
async fn back_during_saved_key_discovery_still_shows_the_provider_configured() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    write_models_json(
        &app,
        r#"{"providers":{"gateway-test":{"name":"Gateway","baseUrl":"http://127.0.0.1:9/v1","api":"openai-chat-completions","auth":"required","models":{"model-a":{}}}}}"#,
    );
    app.open_model_settings();
    assert_eq!(
        provider_status(&app, "gateway-test"),
        Some(crate::state::ProviderStatus::Unconfigured)
    );
    let spec = crate::llm::connection::registry_for_session(&app.session.config)
        .provider("gateway-test")
        .cloned()
        .expect("gateway provider is configured");
    if let Overlay::Model(model) = &mut app.state.view.overlay {
        model.query.insert_str("gate");
        let mut login = crate::state::LoginOverlay::for_provider(spec);
        login.api_key.insert_str("sk-gateway");
        model.begin_setup(login);
    }

    app.submit_setup();
    let request_id = {
        let Overlay::Model(model) = &app.state.view.overlay else {
            panic!("expected model overlay");
        };
        let crate::state::ModelPhase::Setup(login) = &model.phase else {
            panic!("discovery runs inside setup");
        };
        login.request_id
    };
    assert_eq!(
        provider_status(&app, "gateway-test"),
        Some(crate::state::ProviderStatus::Configured),
        "the saved key configures the provider before discovery finishes"
    );
    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_login_models_fetched(
        request_id,
        Ok(crate::llm::connection::FetchedModels {
            models: vec![mimir_provider::DiscoveredModel {
                id: "late-model".into(),
                metadata: mimir_provider::DiscoveredModelMetadata::default(),
            }],
            live: false,
        }),
    );

    let Overlay::Model(model) = &app.state.view.overlay else {
        panic!("Escape from validation returns to browsing");
    };
    assert!(matches!(model.phase, crate::state::ModelPhase::Browse));
    assert_eq!(model.query.text(), "gate");
    assert_ne!(
        model.notice,
        Some(crate::state::ModelNotice::Info(
            "Key saved. Choose a model.".to_string()
        )),
        "the dismissed discovery result is ignored"
    );
    let rows = model.provider_rows();
    let gateway = rows
        .iter()
        .find(|row| row.id == "gateway-test")
        .expect("gateway stays listed");
    assert_eq!(
        gateway.status,
        Some(crate::state::ProviderStatus::Configured)
    );
    assert_eq!(
        gateway
            .models
            .iter()
            .map(|choice| choice.model.as_str())
            .collect::<Vec<_>>(),
        vec!["model-a"]
    );
    app.model_work.drain().await;
}

#[tokio::test]
async fn reopened_models_dialog_shows_markers_from_the_finished_transition() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    write_ollama_models(&app);
    app.open_model_settings();
    let choice = ollama_choice(&app);
    app.select_model(&choice);
    assert!(app.pending_transition.is_some());

    app.open_model_settings();
    if let Overlay::Model(model) = &mut app.state.view.overlay {
        model.query.insert_str("qwen");
        assert!(!model.is_current(&choice));
        assert!(!model.is_default(&choice));
    }
    finish_loading(&mut app).await;

    let Overlay::Model(model) = &app.state.view.overlay else {
        panic!("a finished transition does not close the replacement dialog");
    };
    assert!(matches!(model.phase, crate::state::ModelPhase::Browse));
    assert_eq!(model.query.text(), "qwen");
    assert!(
        model.is_current(&choice),
        "current follows the live connection"
    );
    assert!(
        model.is_default(&choice),
        "default follows the saved settings"
    );
    assert_eq!(model.selected_model(), Some(choice));
}

#[tokio::test]
async fn reachability_from_a_replaced_endpoint_is_ignored() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let models = |port: u16| {
        format!(
            r#"{{"providers":{{"local-test":{{"name":"Local Test","baseUrl":"http://127.0.0.1:{port}/v1","api":"openai-chat-completions","auth":"none","models":{{"local-model":{{}}}}}}}}}}"#
        )
    };
    write_models_json(&app, &models(9));
    app.open_model_settings();
    let registry_spec = |app: &App| {
        crate::llm::connection::registry_for_session(&app.session.config)
            .provider("local-test")
            .cloned()
            .expect("local provider is configured")
    };
    let old_endpoint = registry_spec(&app);
    let generation = {
        let Overlay::Model(model) = &mut app.state.view.overlay else {
            panic!("expected model overlay");
        };
        model.refresh_request = Some(77);
        model.generation
    };
    assert_eq!(
        provider_status(&app, "local-test"),
        Some(crate::state::ProviderStatus::Checking)
    );

    write_models_json(&app, &models(10));
    app.handle_provider_models_refreshed(77, Vec::new());
    let new_endpoint = registry_spec(&app);
    assert_ne!(old_endpoint.base_url, new_endpoint.base_url);

    app.handle_provider_reachability_resolved(generation, &old_endpoint, true);
    assert_eq!(
        provider_status(&app, "local-test"),
        Some(crate::state::ProviderStatus::Checking),
        "a probe of the old endpoint does not describe the new one"
    );
    app.handle_provider_reachability_resolved(generation, &new_endpoint, false);
    assert_eq!(
        provider_status(&app, "local-test"),
        Some(crate::state::ProviderStatus::Unreachable)
    );
    app.model_work.drain().await;
}

const EDITABLE_PROVIDERS: &str = r#"{"providers":{"custom-local":{"name":"Local","baseUrl":"http://127.0.0.1:9/v1","api":"openai-chat-completions","auth":"required","defaultModel":"model-a","models":{"model-a":{}}},"custom-other":{"name":"Other","baseUrl":"http://127.0.0.1:8/v1","api":"openai-chat-completions","auth":"required","models":{"model-x":{}}},"gateway-test":{"name":"Gateway","baseUrl":"http://127.0.0.1:7/v1","api":"openai-chat-completions","auth":"required","models":{"model-g":{}}}}}"#;
const PROJECT_SETTINGS: &str = r#"{"defaultProvider":"custom-local","defaultModel":"model-a","hiddenModels":{"custom-local":["model-b"]}}"#;

/// Saved custom and native providers under a trusted project that controls the default and
/// visibility, with the custom provider live and the Models dialog open at 120x32.
fn reconfigurable_app(project: &std::path::Path) -> App {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    write_models_json(&app, EDITABLE_PROVIDERS);
    for (provider, key) in [
        ("custom-local", "sk-saved"),
        ("custom-other", "sk-other"),
        ("gateway-test", "sk-old"),
    ] {
        app.config_store()
            .save_provider_api_key(provider, key)
            .expect("auth should save");
    }
    std::fs::create_dir_all(project.join(".mimir")).expect("project config dir");
    std::fs::write(
        project.join(".mimir").join("settings.json"),
        PROJECT_SETTINGS,
    )
    .expect("project settings should be written");
    app.session.config.cwd = project.to_path_buf();
    app.session.config.project_trusted = true;
    app.state.view.root_area = Some(ratatui::layout::Rect::new(0, 0, 120, 32));
    app.open_model_settings();
    app.session.connection = Some(
        crate::llm::connection::connection_for_saved_model(
            "custom-local",
            "model-a",
            &app.session.config,
            &app.provider_credentials,
        )
        .expect("the custom model resolves"),
    );
    app.sync_model_dialog_connection();
    app
}

fn persisted(app: &App, project: &std::path::Path) -> [String; 3] {
    [
        std::fs::read_to_string(app.config_store().models_path()).unwrap(),
        std::fs::read_to_string(app.config_store().auth_path()).unwrap(),
        std::fs::read_to_string(project.join(".mimir").join("settings.json")).unwrap(),
    ]
}

fn model_dialog(app: &mut App) -> &mut crate::state::ModelOverlay {
    let Overlay::Model(model) = &mut app.state.view.overlay else {
        panic!("expected model overlay");
    };
    model
}

fn setup_login(app: &mut App) -> &mut crate::state::LoginOverlay {
    model_dialog(app)
        .setup_mut()
        .expect("the dialog should be in setup")
}

async fn press(app: &mut App, code: KeyCode) {
    app.handle_key_events(KeyEvent::new(code, KeyModifiers::NONE))
        .await
        .unwrap();
}

/// Previews `provider` in the Providers list and presses F6.
async fn reconfigure(app: &mut App, provider: &str) {
    let model = model_dialog(app);
    model.focus_provider(provider);
    model.toggle_focus();
    press(app, KeyCode::Function(6)).await;
}

/// Opens the custom edit form, moves the endpoint and renames it, then submits it.
async fn submit_custom_edit(app: &mut App) -> u64 {
    reconfigure(app, "custom-local").await;
    let login = setup_login(app);
    assert_eq!(login.name.text(), "Local");
    assert_eq!(login.base_url.text(), "http://127.0.0.1:9/v1");
    assert_eq!(login.api_key.text(), "", "the saved key is never shown");
    login.name.clear();
    login.name.insert_str("Local box");
    login.base_url.clear();
    login.base_url.insert_str("http://127.0.0.1:10/v1");
    press(app, KeyCode::Enter).await;
    let login = setup_login(app);
    assert_eq!(login.stage, crate::state::LoginStage::Validating);
    login.request_id
}

fn fetched(models: &[&str]) -> crate::llm::connection::FetchedModels {
    crate::llm::connection::FetchedModels {
        models: models
            .iter()
            .map(|id| mimir_provider::DiscoveredModel {
                id: (*id).into(),
                metadata: mimir_provider::DiscoveredModelMetadata::default(),
            })
            .collect(),
        live: false,
    }
}

fn cached_provider_models(app: &App, provider_id: &str) -> serde_json::Value {
    let cache: serde_json::Value = serde_json::from_slice(
        &std::fs::read(app.config_store().provider_discovery_cache_path()).unwrap(),
    )
    .unwrap();
    cache["providers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["providerId"] == provider_id)
        .unwrap()["models"]
        .clone()
}

#[tokio::test]
async fn custom_edit_saves_after_validation_under_the_same_identity() {
    let project = tempfile::tempdir().expect("tempdir");
    let mut app = reconfigurable_app(project.path());
    let [_, _, project_before] = persisted(&app, project.path());
    let request_id = submit_custom_edit(&mut app).await;
    let unsaved = persisted(&app, project.path());

    let mut listing = fetched(&["model-a", "model-c"]);
    listing.live = true;
    app.handle_login_models_fetched(request_id, Ok(listing));

    let models: serde_json::Value =
        serde_json::from_str(&persisted(&app, project.path())[0]).unwrap();
    assert_eq!(
        models["providers"]["custom-local"],
        serde_json::json!({
            "name": "Local box",
            "baseUrl": "http://127.0.0.1:10/v1",
            "api": "openai-chat-completions",
            "auth": "required",
            "defaultModel": "model-a",
            "models": {"model-a": {}}
        }),
        "the edit keeps the provider's ID and default model"
    );
    let original: serde_json::Value = serde_json::from_str(EDITABLE_PROVIDERS).unwrap();
    assert_eq!(
        models["providers"]["custom-other"],
        original["providers"]["custom-other"]
    );
    let (auth, _) = app.config_store().load_auth();
    let keys =
        ["custom-local", "custom-other", "gateway-test"].map(|provider| match auth.get(provider) {
            Some(mimir_provider::registry::ProviderCredential::ApiKey(key)) => {
                key.key().to_string()
            }
            other => panic!("{provider}: {other:?}"),
        });
    assert_eq!(
        keys,
        ["sk-saved", "sk-other", "sk-old"],
        "a blank key keeps every secret"
    );
    assert_eq!(persisted(&app, project.path())[2], project_before);
    assert_ne!(unsaved[0], persisted(&app, project.path())[0]);
    assert_eq!(
        cached_provider_models(&app, "custom-local"),
        serde_json::to_value(fetched(&["model-a", "model-c"]).models).unwrap()
    );

    assert_eq!(
        app.session.config.default_provider.as_deref(),
        Some("custom-local")
    );
    assert_eq!(
        app.session.config.hidden_models.get("custom-local"),
        Some(&vec!["model-b".to_string()]),
        "project visibility still names the provider"
    );
    let connection = crate::llm::connection::connection_for_saved_model(
        "custom-local",
        "model-c",
        &app.session.config,
        &app.provider_credentials,
    )
    .expect("a newly listed model resolves");
    assert_eq!(
        connection.resolved().unwrap().base_url,
        "http://127.0.0.1:10/v1"
    );
    assert!(!app.transition_pending(), "the edit never switches models");
    let model = model_dialog(&mut app);
    assert!(matches!(model.phase, crate::state::ModelPhase::Browse));
    assert_eq!(
        model.notice,
        Some(crate::state::ModelNotice::Info(
            "Provider updated. Choose a model to use the new settings.".to_string()
        ))
    );
    assert_eq!(
        model.inventory().current,
        Some(("custom-local".to_string(), "model-a".to_string())),
        "the live model stays current"
    );
    let rows = model.provider_rows();
    assert_eq!(
        rows.iter()
            .filter(|row| row.id == "custom-local")
            .map(|row| (row.name, row.key.clone()))
            .collect::<Vec<_>>(),
        vec![(
            "Local box",
            crate::state::ProviderKey::Provider("custom-local".to_string())
        )],
        "the edit replaces the saved row instead of staging a second one"
    );
    app.model_work.drain().await;
}

#[tokio::test]
async fn failed_or_abandoned_custom_edits_write_nothing() {
    let project = tempfile::tempdir().expect("tempdir");
    let mut app = reconfigurable_app(project.path());
    let before = persisted(&app, project.path());

    let request_id = submit_custom_edit(&mut app).await;
    app.handle_login_models_fetched(request_id, Err("connection refused".to_string()));
    let login = setup_login(&mut app);
    assert_eq!(login.stage, crate::state::LoginStage::CustomCredentials);
    assert_eq!(login.error.as_deref(), Some("connection refused"));
    assert_eq!(login.base_url.text(), "http://127.0.0.1:10/v1");
    assert_eq!(persisted(&app, project.path()), before);

    press(&mut app, KeyCode::Escape).await;
    assert!(matches!(
        model_dialog(&mut app).phase,
        crate::state::ModelPhase::Browse
    ));
    assert_eq!(persisted(&app, project.path()), before);

    let request_id = submit_custom_edit(&mut app).await;
    press(&mut app, KeyCode::Escape).await;
    app.handle_login_models_fetched(request_id, Ok(fetched(&["model-a"])));
    assert_eq!(
        setup_login(&mut app).stage,
        crate::state::LoginStage::CustomCredentials,
        "a result after Back is stale"
    );
    assert_eq!(persisted(&app, project.path()), before);
    app.model_work.drain().await;
}

#[tokio::test]
async fn native_key_replacement_saves_only_that_provider_before_discovery() {
    let project = tempfile::tempdir().expect("tempdir");
    let mut app = reconfigurable_app(project.path());
    let model = model_dialog(&mut app);
    model.focus_provider("gateway-test");
    press(&mut app, KeyCode::Function(6)).await;
    assert_eq!(
        model_dialog(&mut app).notice,
        Some(crate::state::ModelNotice::Info(
            "F6 changes provider setup in the Providers list. Tab moves there.".to_string()
        )),
        "the Models list keeps F6 from acting on a provider it does not focus"
    );
    assert!(model_dialog(&mut app).setup_mut().is_none());

    reconfigure(&mut app, "gateway-test").await;
    let login = setup_login(&mut app);
    assert_eq!(login.stage, crate::state::LoginStage::ProviderApiKey);
    assert_eq!(login.api_key.text(), "", "the old key is never shown");
    login.api_key.insert_str("sk-new");
    press(&mut app, KeyCode::Enter).await;

    assert_eq!(
        setup_login(&mut app).stage,
        crate::state::LoginStage::Validating
    );
    let (auth, _) = app.config_store().load_auth();
    let keys =
        ["custom-local", "custom-other", "gateway-test"].map(|provider| match auth.get(provider) {
            Some(mimir_provider::registry::ProviderCredential::ApiKey(key)) => {
                key.key().to_string()
            }
            other => panic!("{provider}: {other:?}"),
        });
    assert_eq!(keys, ["sk-saved", "sk-other", "sk-new"]);
    app.model_work.drain().await;
}

#[tokio::test]
async fn f3_opens_only_when_details_add_something() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let short = crate::state::ModelChoice::new(
        "acme".to_string(),
        "Acme".to_string(),
        "tool-model".to_string(),
    );
    app.state.view.overlay = openrouter_overlay(&short);
    app.state.view.root_area = Some(ratatui::layout::Rect::new(0, 0, 120, 32));
    press(&mut app, KeyCode::Function(3)).await;
    assert_eq!(model_dialog(&mut app).details, None, "nothing is hidden");

    let long = crate::state::ModelChoice::new(
        "acme".to_string(),
        "Acme".to_string(),
        "vendor/a-model-identity-that-cannot-fit-the-band".to_string(),
    );
    app.state.view.overlay = openrouter_overlay(&long);
    app.state.view.root_area = Some(ratatui::layout::Rect::new(0, 0, 40, 12));
    press(&mut app, KeyCode::Function(3)).await;
    assert_eq!(
        model_dialog(&mut app).details,
        Some(0),
        "a cut-off identity is shown in full"
    );
}

fn local_provider_json(port: u16) -> String {
    format!(
        r#"{{"providers":{{"local-test":{{"name":"Local Test","baseUrl":"http://127.0.0.1:{port}/v1","api":"openai-chat-completions","auth":"none","models":{{"local-model":{{}}}}}}}}}}"#
    )
}

fn local_model_listed(app: &App) -> bool {
    let Overlay::Model(model) = &app.state.view.overlay else {
        panic!("expected model overlay");
    };
    model
        .inventory()
        .models
        .iter()
        .any(|choice| choice.provider_id == "local-test" && choice.model == "local-model")
}

#[tokio::test]
async fn opening_the_dialog_probes_no_endpoint_before_yielding() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("loopback listener");
    listener
        .set_nonblocking(true)
        .expect("nonblocking listener");
    let port = listener.local_addr().expect("listener address").port();
    let mut app = App::new_with_events(EventHandler::new_for_test());
    write_models_json(&app, &local_provider_json(port));

    app.open_model_settings();

    assert_eq!(
        listener.accept().map(|_| ()).map_err(|error| error.kind()),
        Err(std::io::ErrorKind::WouldBlock),
        "opening must not dial endpoints on the UI thread"
    );
    assert_eq!(
        provider_status(&app, "local-test"),
        Some(crate::state::ProviderStatus::Checking)
    );
    assert!(
        local_model_listed(&app),
        "an unverified endpoint keeps its known models while it is checked"
    );

    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while provider_status(&app, "local-test") == Some(crate::state::ProviderStatus::Checking) {
            handle_next_app_event(&mut app).await;
        }
    })
    .await
    .expect("the owned probe reports back");
    assert_eq!(
        provider_status(&app, "local-test"),
        Some(crate::state::ProviderStatus::Reachable)
    );
    assert!(
        listener.accept().is_ok(),
        "the owned probe dialed the endpoint"
    );
    assert!(
        local_model_listed(&app),
        "a verified endpoint keeps its known models"
    );
    app.model_work.drain().await;
    assert_eq!(app.model_work.retained(), 0);
}

#[tokio::test]
async fn an_endpoint_found_unreachable_drops_its_models_from_the_open_dialog() {
    let port = {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("loopback listener");
        listener.local_addr().expect("listener address").port()
    };
    let mut app = App::new_with_events(EventHandler::new_for_test());
    write_models_json(&app, &local_provider_json(port));

    app.open_model_settings();
    assert!(local_model_listed(&app), "known models show while checking");

    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while provider_status(&app, "local-test") == Some(crate::state::ProviderStatus::Checking) {
            handle_next_app_event(&mut app).await;
        }
    })
    .await
    .expect("the owned probe reports back");
    assert_eq!(
        provider_status(&app, "local-test"),
        Some(crate::state::ProviderStatus::Unreachable)
    );
    assert!(
        !local_model_listed(&app),
        "an unreachable endpoint offers no models"
    );
    app.model_work.drain().await;
    assert_eq!(app.model_work.retained(), 0);
}

#[tokio::test]
async fn refresh_scheduling_probes_only_on_its_owned_blocking_task() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("loopback listener");
    listener
        .set_nonblocking(true)
        .expect("nonblocking listener");
    let port = listener.local_addr().expect("listener address").port();
    let mut app = App::new_with_events(EventHandler::new_for_test());
    write_models_json(
        &app,
        &local_provider_json(port).replace("openai-chat-completions", "anthropic-messages"),
    );
    app.open_model_settings();
    while provider_status(&app, "local-test") == Some(crate::state::ProviderStatus::Checking) {
        handle_next_app_event(&mut app).await;
    }
    // Opening already scheduled a refresh whose planning probe shares the listener backlog.
    while model_dialog(&mut app).refresh_request.is_some() {
        handle_next_app_event(&mut app).await;
    }
    while listener.accept().is_ok() {}

    app.force_refresh_provider_models();

    assert_eq!(
        listener.accept().map(|_| ()).map_err(|error| error.kind()),
        Err(std::io::ErrorKind::WouldBlock),
        "scheduling a refresh must not dial endpoints on the UI thread"
    );
    assert!(model_dialog(&mut app).refresh_request.is_some());

    assert_eq!(
        provider_status(&app, "local-test"),
        Some(crate::state::ProviderStatus::Checking),
        "F5 checks the keyless endpoint again"
    );
    while model_dialog(&mut app).refresh_request.is_some()
        || provider_status(&app, "local-test") == Some(crate::state::ProviderStatus::Checking)
    {
        handle_next_app_event(&mut app).await;
    }
    assert!(
        listener.accept().is_ok(),
        "the owned planning and reachability tasks probed the endpoint"
    );
    assert_eq!(
        provider_status(&app, "local-test"),
        Some(crate::state::ProviderStatus::Reachable)
    );
    assert_eq!(
        model_dialog(&mut app).notice,
        Some(crate::state::ModelNotice::Info(
            "No configured provider supports model refresh.".to_string()
        ))
    );
    app.model_work.drain().await;
}

/// A loopback port with nothing listening on it.
fn closed_port() -> u16 {
    std::net::TcpListener::bind(("127.0.0.1", 0))
        .expect("loopback port")
        .local_addr()
        .expect("bound address")
        .port()
}

async fn pump_until(app: &mut App, done: impl Fn(&mut App) -> bool) {
    tokio::time::timeout(Duration::from_secs(5), async {
        while !done(app) {
            let event = app.events.next().await.expect("an app event");
            app.handle_event(event).await.unwrap();
        }
    })
    .await
    .expect("the awaited event should arrive");
}

#[tokio::test]
async fn custom_edit_to_a_closed_endpoint_fails_through_live_discovery() {
    let project = tempfile::tempdir().expect("tempdir");
    let mut app = reconfigurable_app(project.path());
    let before = persisted(&app, project.path());
    reconfigure(&mut app, "custom-local").await;
    let login = setup_login(&mut app);
    login.base_url.clear();
    login
        .base_url
        .insert_str(&format!("http://127.0.0.1:{}/v1", closed_port()));
    press(&mut app, KeyCode::Enter).await;

    pump_until(&mut app, |app| {
        setup_login(app).stage != crate::state::LoginStage::Validating
    })
    .await;

    let login = setup_login(&mut app);
    assert_eq!(login.stage, crate::state::LoginStage::CustomCredentials);
    let error = login.error.clone().expect("the failure is reported");
    assert!(
        error.starts_with("Could not list models from Local"),
        "{error}"
    );
    assert_eq!(
        persisted(&app, project.path()),
        before,
        "saved models never validate a new endpoint"
    );
    app.model_work.drain().await;
}

#[tokio::test]
async fn failed_definition_save_keeps_the_saved_and_loaded_key() {
    let project = tempfile::tempdir().expect("tempdir");
    let mut app = reconfigurable_app(project.path());
    let provider = crate::llm::connection::registry_for_session(&app.session.config)
        .provider("custom-local")
        .unwrap()
        .clone();
    app.config_store()
        .replace_discovered_provider_models(
            &provider,
            [mimir_provider::DiscoveredModel {
                id: "original-model".into(),
                metadata: mimir_provider::DiscoveredModelMetadata::default(),
            }],
        )
        .unwrap();
    let cache_before = std::fs::read(app.config_store().provider_discovery_cache_path()).ok();
    reconfigure(&mut app, "custom-local").await;
    let login = setup_login(&mut app);
    login.api_key.insert_str("sk-new");
    login.base_url.clear();
    login.base_url.insert_str("http://127.0.0.1:10/v1");
    press(&mut app, KeyCode::Enter).await;
    let request_id = setup_login(&mut app).request_id;
    std::fs::write(app.config_store().models_path(), "{bad models").unwrap();
    let before = persisted(&app, project.path());

    app.handle_login_models_fetched(
        request_id,
        Ok(crate::llm::connection::FetchedModels {
            models: vec![mimir_provider::DiscoveredModel {
                id: "model-a".into(),
                metadata: mimir_provider::DiscoveredModelMetadata::default(),
            }],
            live: true,
        }),
    );

    assert_eq!(
        std::fs::read(app.config_store().provider_discovery_cache_path()).ok(),
        cache_before,
        "failed definition saves leave discovery for the original endpoint intact"
    );
    assert_eq!(
        persisted(&app, project.path()),
        before,
        "nothing is written"
    );
    assert!(matches!(
        app.provider_credentials.get("custom-local"),
        Some(mimir_provider::registry::ProviderCredential::ApiKey(key)) if key.key() == "sk-saved"
    ));
    let login = setup_login(&mut app);
    assert_eq!(login.stage, crate::state::LoginStage::CustomCredentials);
    let error = login.error.clone().expect("the failure is reported");
    assert!(
        error.starts_with("Could not finish saving provider:"),
        "{error}"
    );
    app.model_work.drain().await;
}

#[tokio::test]
async fn f5_notices_a_keyless_provider_that_started_after_the_dialog_opened() {
    let port = closed_port();
    let mut app = App::new_with_events(EventHandler::new_for_test());
    write_models_json(
        &app,
        &format!(
            r#"{{"providers":{{"local-test":{{"name":"Local Test","baseUrl":"http://127.0.0.1:{port}/v1","api":"openai-chat-completions","auth":"none","models":{{"model-l":{{}}}}}}}}}}"#
        ),
    );
    let listed = |app: &mut App| {
        model_dialog(app)
            .inventory()
            .models
            .iter()
            .any(|choice| choice.qualified_id() == "local-test/model-l")
    };
    app.open_model_settings();
    pump_until(&mut app, |app| {
        provider_status(app, "local-test") == Some(crate::state::ProviderStatus::Unreachable)
            && model_dialog(app).refresh_request.is_none()
    })
    .await;
    assert!(!listed(&mut app), "a stopped server offers no models");

    let _server = std::net::TcpListener::bind(("127.0.0.1", port)).expect("restart the server");
    press(&mut app, KeyCode::Function(5)).await;
    pump_until(&mut app, |app| {
        provider_status(app, "local-test") == Some(crate::state::ProviderStatus::Reachable)
    })
    .await;

    assert!(listed(&mut app), "the started server's models return");
    app.model_work.drain().await;
    assert_eq!(app.model_work.retained(), 0);
}
