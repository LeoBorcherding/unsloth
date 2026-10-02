use crate::commands::CommandPalette;

use super::{LoginOverlay, ModelOverlay, ModelPhase, Overlay};

fn chatgpt_setup() -> LoginOverlay {
    LoginOverlay::for_provider(
        mimir_provider::registry::ProviderRegistry::builtin()
            .provider("chatgpt")
            .expect("chatgpt provider")
            .clone(),
    )
}

#[test]
fn overlay_paste_updates_filter_overlays() {
    let mut overlay = Overlay::CommandMenu(Box::new(CommandPalette::inline(
        crate::commands::test_command_snapshot(),
    )));

    assert!(overlay.insert_paste_text("plan refactor"));

    let Overlay::CommandMenu(commands) = overlay else {
        panic!("expected command menu overlay");
    };
    assert_eq!(commands.filter.text(), "/plan refactor");
}

#[test]
fn overlay_paste_updates_the_model_setup_field() {
    let mut login = LoginOverlay::custom();
    login.next_field();
    let mut model = ModelOverlay::new(super::ModelInventory::default(), 1);
    model.begin_setup(login);
    let mut overlay = Overlay::Model(Box::new(model));

    assert!(overlay.insert_paste_text("http://localhost:11434"));

    let Overlay::Model(model) = overlay else {
        panic!("expected model overlay");
    };
    let ModelPhase::Setup(login) = &model.phase else {
        panic!("expected setup");
    };
    assert_eq!(login.base_url.text(), "http://localhost:11434");
    assert_eq!(model.query.text(), "");
}

#[test]
fn overlay_paste_ignores_non_editing_stage() {
    let mut overlay = Overlay::None;

    assert!(!overlay.insert_paste_text("ignored"));
}

#[test]
fn login_chatgpt_oauth_tracks_browser_flow_parts() {
    let mut login = chatgpt_setup();
    assert_eq!(login.stage, super::LoginStage::OAuthMethod);
    assert_eq!(login.oauth_method, super::OAuthLoginMethod::BrowserCode);

    let flow = crate::oauth::chatgpt::AuthorizationFlow {
        verifier: "verifier".to_string(),
        state: "state".to_string(),
        url: "https://auth.openai.com/oauth/authorize?state=state".to_string(),
    };
    login.begin_oauth_browser_login(7, flow);

    assert_eq!(login.stage, super::LoginStage::OAuthBrowserCode);
    assert_eq!(login.request_id, 7);
    assert_eq!(
        login.oauth_authorization_verifier.as_deref(),
        Some("verifier")
    );
    assert_eq!(login.oauth_authorization_state.as_deref(), Some("state"));
    assert!(login.oauth_authorization_url.is_some());
}

#[test]
fn login_chatgpt_oauth_tracks_device_flow_parts() {
    let mut login = chatgpt_setup();
    login.select_next_oauth_method();
    assert_eq!(login.oauth_method, super::OAuthLoginMethod::DeviceCode);
    login.begin_oauth_device_login(9);

    assert_eq!(login.stage, super::LoginStage::OAuthDeviceCode);
    assert_eq!(login.request_id, 9);
    assert!(login.oauth_authorization_url.is_none());
    assert!(login.oauth_authorization_verifier.is_none());
    assert!(login.oauth_authorization_state.is_none());
}
