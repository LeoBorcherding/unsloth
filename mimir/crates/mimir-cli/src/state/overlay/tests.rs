use crate::commands::CommandPalette;

use super::{LoginOverlay, Overlay};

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
fn overlay_paste_updates_login_editing_stage() {
    let mut login = LoginOverlay::new(1);
    login.open_custom_connection();
    login.next_field();
    let mut overlay = Overlay::Login(Box::new(login));

    assert!(overlay.insert_paste_text("http://localhost:11434"));

    let Overlay::Login(login) = overlay else {
        panic!("expected login overlay");
    };
    assert_eq!(login.base_url.text(), "http://localhost:11434");
}

#[test]
fn overlay_paste_ignores_non_editing_stage() {
    let mut overlay = Overlay::None;

    assert!(!overlay.insert_paste_text("ignored"));
}
#[test]
fn login_chatgpt_oauth_tracks_browser_flow_parts() {
    let mut login = LoginOverlay::new(1);
    login.open_oauth_method_picker();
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
    let mut login = LoginOverlay::new(1);
    login.open_oauth_method_picker();
    login.select_next_oauth_method();
    assert_eq!(login.oauth_method, super::OAuthLoginMethod::DeviceCode);
    login.begin_oauth_device_login(9);

    assert_eq!(login.stage, super::LoginStage::OAuthDeviceCode);
    assert_eq!(login.request_id, 9);
    assert!(login.oauth_authorization_url.is_none());
    assert!(login.oauth_authorization_verifier.is_none());
    assert!(login.oauth_authorization_state.is_none());
}
