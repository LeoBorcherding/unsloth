use super::*;

fn isolated_process(settings: &Value, models: &Value) -> AcpProcess {
    let sandbox = Arc::new(tempfile::tempdir().unwrap());
    let agent = sandbox.path().join("agent");
    fs::create_dir_all(&agent).unwrap();
    fs::write(agent.join("settings.json"), settings.to_string()).unwrap();
    fs::write(agent.join("models.json"), models.to_string()).unwrap();
    AcpProcess::spawn(sandbox)
}

fn assert_selectable(options: &Value) {
    let options = options.as_array().expect("complete config options");
    assert_eq!(options.len(), 4);
    for option in options {
        assert!(
            option["options"]
                .as_array()
                .unwrap()
                .iter()
                .any(|choice| { choice["value"] == option["currentValue"] }),
            "unselectable config option: {option}"
        );
    }
}

fn assert_error(response: &Value, code: i64, guidance: &[&str]) {
    assert_eq!(response["error"]["code"], code, "{response}");
    let message = response["error"]["message"].as_str().unwrap();
    for text in guidance {
        assert!(message.contains(text), "missing {text:?}: {response}");
    }
    assert!(response["error"].get("data").is_none(), "{response}");
}

fn close(acp: &mut AcpProcess, session_id: &str) {
    acp.send(99, "session/close", json!({"sessionId": session_id}));
    let (response, _) = acp.collect_response(99, session_id);
    assert!(response["result"].is_object(), "{response}");
}

#[test]
fn disconnected_high_preference_is_selectable_and_commands_survive_setup_errors() {
    let settings = json!({"model": {"thinkingEffort": "high"}});
    let mut acp = isolated_process(&settings, &json!({"providers": {}}));
    let cwd = acp.cwd("disconnected-setup");
    let initialized = initialize(&mut acp, 1);
    assert_eq!(initialized["result"]["authMethods"], json!([]));
    acp.send(2, "session/new", json!({"cwd": cwd, "mcpServers": []}));
    let created = acp.response(2);
    let options = &created["result"]["configOptions"];
    assert_selectable(options);
    assert_eq!(options[1]["currentValue"], "mimir.disconnected");
    assert_eq!(options[2]["currentValue"], "mimir.disconnected");
    assert_eq!(options[3]["currentValue"], "off");
    let session_id = created["result"]["sessionId"].as_str().unwrap();

    send_prompt(&mut acp, 3, session_id, "hello");
    let (missing, _) = acp.collect_response(3, session_id);
    assert_error(
        &missing,
        -32600,
        &["choose a provider and model", "host running Mimir"],
    );
    acp.send(
        4,
        "session/set_config_option",
        json!({
            "sessionId": session_id, "configId": "mimir.provider", "value": "unavailable-provider"
        }),
    );
    assert_error(
        &acp.response(4),
        -32602,
        &["selected provider is unavailable"],
    );

    send_prompt(&mut acp, 5, session_id, "/plan");
    let (command, mut updates) = acp.collect_response(5, session_id);
    assert_prompt_end_turn(&command, 5);
    if !updates
        .iter()
        .any(|update| update["sessionUpdate"] == "config_option_update")
    {
        updates.push(
            acp.matching(|message| {
                message["params"]["update"]["sessionUpdate"] == "config_option_update"
            })["params"]["update"]
                .clone(),
        );
    }
    let changed = updates
        .iter()
        .find(|update| update["sessionUpdate"] == "config_option_update")
        .unwrap();
    assert_selectable(&changed["configOptions"]);
    assert_eq!(changed["configOptions"][0]["currentValue"], "mode-plan");
    assert_eq!(
        changed["configOptions"][2]["currentValue"],
        "mimir.disconnected"
    );
    assert_eq!(changed["configOptions"][3]["currentValue"], "off");
    let saved: Value =
        serde_json::from_slice(&fs::read(acp.root().join("agent/settings.json")).unwrap()).unwrap();
    assert_eq!(saved, settings, "projection must not rewrite preferences");
    close(&mut acp, session_id);
    acp.finish();
}

#[test]
fn missing_credentials_are_actionable_for_configuration_and_session_open() {
    let models = json!({"providers": {"required-fixture": {
        "name": "Required Fixture", "baseUrl": "http://127.0.0.1:1/v1",
        "api": "openai-chat-completions", "auth": "required",
        "models": {"fixture-model": {"name": "Fixture Model", "input": ["text"]}}
    }}});
    let mut acp = isolated_process(&json!({}), &models);
    let cwd = acp.cwd("credential-setup");
    initialize(&mut acp, 1);
    acp.send(2, "session/new", json!({"cwd": cwd, "mcpServers": []}));
    let created = acp.response(2);
    let session_id = created["result"]["sessionId"].as_str().unwrap();
    acp.send(
        3,
        "session/set_config_option",
        json!({
            "sessionId": session_id, "configId": "mimir.provider", "value": "required-fixture"
        }),
    );
    assert_error(
        &acp.response(3),
        -32000,
        &[
            "credentials",
            "host running Mimir",
            "restart any service",
            "environment",
        ],
    );
    close(&mut acp, session_id);
    fs::write(
        acp.root().join("agent/settings.json"),
        json!({
            "defaultProvider": "required-fixture", "defaultModel": "fixture-model"
        })
        .to_string(),
    )
    .unwrap();
    acp = acp.restart();
    initialize(&mut acp, 1);
    acp.send(2, "session/new", json!({"cwd": cwd, "mcpServers": []}));
    assert_error(
        &acp.response(2),
        -32000,
        &["credentials", "host running Mimir", "restart any service"],
    );
    acp.finish();
}

#[test]
fn provider_http_400_reports_actionable_status_without_private_diagnostics() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let cwd = acp.cwd("provider-setup-error");
    initialize(&mut acp, 1);
    let session_id = new_session(&mut acp, 2, &cwd);
    send_prompt(&mut acp, 3, &session_id, "inspect the fixture image");
    let mut request = provider.request();
    // Resolve a classifier request first if routing uses the selected provider.
    if request.body["tools"].as_array().is_none_or(Vec::is_empty) {
        request.respond(&text_completion("ABC"));
        request = provider.request();
    }
    assert_eq!(request.path, "/v1/chat/completions");
    assert!(
        request.body["tools"]
            .as_array()
            .is_some_and(|tools| !tools.is_empty()),
        "the failure must target the tool-capable agent, not its classifier"
    );
    assert!(
        request.body["messages"]
            .to_string()
            .contains("inspect the fixture image")
    );
    request.response.send(ProviderResponse {
        status: "400 Bad Request", content_type: "application/json",
        body: json!({"error": {"message": "PRIVATE_PROVIDER_DIAGNOSTIC Authorization: Bearer sk-private https://private-provider.invalid/v1?api_key=private-key", "type": "invalid_request_error"}}).to_string(),
    }).unwrap();
    let (response, updates) = acp.collect_response(3, &session_id);
    assert_error(&response, -32603, &["HTTP 400", "image", "tool"]);
    let wire = format!("{response}{updates:?}");
    for private in [
        "PRIVATE_PROVIDER_DIAGNOSTIC",
        "Authorization",
        "Bearer",
        "sk-private",
        "private-provider.invalid",
        "api_key",
        "private-key",
        provider.base_url(),
    ] {
        assert!(!wire.contains(private), "private diagnostic leaked: {wire}");
    }
    close(&mut acp, &session_id);
    acp = acp.restart();
    initialize(&mut acp, 1);
    acp.send(2, "session/load", lifecycle_params(&session_id, &cwd));
    let (loaded, replay) = acp.collect_response(2, &session_id);
    assert!(loaded["result"].is_object(), "{loaded}");
    let replay_wire = serde_json::to_string(&replay).unwrap();
    for private in [
        "PRIVATE_PROVIDER_DIAGNOSTIC",
        "Authorization",
        "Bearer",
        "sk-private",
        "private-provider.invalid",
        "api_key",
        "private-key",
        provider.base_url(),
    ] {
        assert!(
            !replay_wire.contains(private),
            "private diagnostic replayed: {replay_wire}"
        );
    }
    assert!(
        replay_wire.contains("provider request failed"),
        "{replay_wire}"
    );
    provider.assert_no_request();
    close(&mut acp, &session_id);
    acp.finish();
}

#[test]
fn mcp_setup_failure_omits_private_transport_fields() {
    let server = ProviderServer::start();
    let mut acp = AcpProcess::start();
    let cwd = acp.cwd("mcp-setup-error");
    initialize(&mut acp, 1);
    acp.send(
        2,
        "session/new",
        json!({"cwd": cwd, "mcpServers": [{
            "type": "http", "name": "private-transport",
            "url": format!("{}/mcp?token=PRIVATE_MCP_TOKEN", server.base_url()),
            "headers": [{"name": "Authorization", "value": "Bearer PRIVATE_MCP_HEADER"}]
        }]}),
    );
    let response = acp.response(2);
    assert_error(&response, -32603, &["configuration", "host running Mimir"]);
    let wire = response.to_string();
    assert!(!wire.contains("PRIVATE_MCP_TOKEN"), "{wire}");
    assert!(!wire.contains("PRIVATE_MCP_HEADER"), "{wire}");
    acp.finish();
}
