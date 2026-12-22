use super::LoginOverlay;

fn chatgpt_setup() -> LoginOverlay {
    LoginOverlay::for_provider(
        mimir_provider::registry::ProviderRegistry::builtin()
            .provider("chatgpt")
            .expect("chatgpt provider")
            .clone(),
    )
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
