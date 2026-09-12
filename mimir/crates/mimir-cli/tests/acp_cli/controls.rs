use super::*;

#[test]
fn active_native_goal_controls_do_not_admit_a_second_model_prompt() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let cwd = acp.cwd("active-goal-controls");
    initialize(&mut acp, 1);
    let session = new_session(&mut acp, 2, &cwd);
    send_prompt(&mut acp, 3, &session, "/goal inspect the fixture");
    let held = provider.request();
    send_prompt(&mut acp, 4, &session, "/goal");
    let (response, updates) = acp.collect_response(4, &session);
    assert_prompt_end_turn(&response, 4);
    assert!(updates.iter().any(|u| u.to_string().contains("Working")));
    send_prompt(&mut acp, 5, &session, "must not run concurrently");
    assert_eq!(acp.response(5)["error"]["code"], -32600);
    send_prompt(&mut acp, 6, &session, "/goal pause");
    let (response, updates) = acp.collect_response(6, &session);
    assert_prompt_end_turn(&response, 6);
    assert!(updates.iter().any(|u| u.to_string().contains("Paused")));
    let (response, _) = acp.collect_response(3, &session);
    assert!(response["result"].is_object(), "{response}");
    drop(held);
    provider.assert_no_request();
    send_prompt(&mut acp, 7, &session, "ordinary successor");
    provider
        .request()
        .respond(&text_completion("successor complete"));
    let (response, updates) = acp.collect_response(7, &session);
    assert_prompt_end_turn(&response, 7);
    assert_answer_once(&updates, "successor complete");
    acp.finish();
}

fn initialize_extended(acp: &mut AcpProcess) {
    acp.send(
        1,
        "initialize",
        json!({"protocolVersion":1,"clientCapabilities":{
            "_meta":{"mimir.dev/session":{"version":1}}
        }}),
    );
    let response = acp.response(1);
    assert_eq!(
        response["result"]["agentCapabilities"]["_meta"]["mimir.dev/session"]["version"],
        1
    );
}

fn new_extended(acp: &mut AcpProcess, id: u64, cwd: &Path) -> String {
    acp.send(id, "session/new", json!({"cwd":cwd,"mcpServers":[]}));
    let response = acp.response(id);
    let session = response["result"]["sessionId"]
        .as_str()
        .unwrap()
        .to_string();
    assert_available_commands(acp, &session);
    session
}

fn collect_extended(acp: &AcpProcess, id: u64) -> Value {
    loop {
        let message = acp.recv();
        if message["id"] == id {
            return message;
        }
        assert!(
            message["method"] == "session/update" || message["method"] == "_mimir/session/state",
            "{message}"
        );
        assert_ne!(
            message["params"]["update"]["sessionUpdate"],
            "agent_thought_chunk"
        );
    }
}

fn close_extended(mut acp: AcpProcess, session: &str) {
    acp.send(99, "session/close", json!({"sessionId": session}));
    assert_empty_success(&acp.response(99), 99);
    acp.pending
        .borrow_mut()
        .retain(|message| message["method"] != "_mimir/session/state");
    acp.finish();
}

#[test]
fn extension_requires_negotiation_and_an_attached_parent() {
    let mut acp = AcpProcess::start();
    initialize(&mut acp, 1);
    acp.send(2, "_mimir/session/state", json!({"sessionId":"unknown"}));
    assert_eq!(acp.response(2)["error"]["code"], -32601);
    acp.send(3, "_mimir/unknown", json!({}));
    assert_eq!(acp.response(3)["error"]["code"], -32601);
    acp.finish();
    let mut acp = AcpProcess::start();
    initialize_extended(&mut acp);
    acp.send(2, "_mimir/session/state", json!({"sessionId":"unknown"}));
    assert_eq!(acp.response(2)["error"]["code"], -32600);
    acp.finish();
}

#[test]
fn extended_goal_pause_resume_cancel_and_complete_have_public_states() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let cwd = acp.cwd("extended-goal");
    initialize_extended(&mut acp);
    let session = new_extended(&mut acp, 2, &cwd);
    send_prompt(&mut acp, 3, &session, "/goal inspect the fixture");
    let held = provider.request();
    acp.send(
        4,
        "_mimir/session/goal",
        json!({"sessionId":session,"command":"show"}),
    );
    assert_eq!(acp.response(4)["result"]["goal"]["phase"], "active");
    acp.send(
        5,
        "_mimir/session/goal",
        json!({"sessionId":session,"command":"pause"}),
    );
    assert_eq!(acp.response(5)["result"]["goal"]["phase"], "paused");
    assert!(collect_extended(&acp, 3)["result"].is_object());
    drop(held);
    acp.send(
        6,
        "_mimir/session/goal",
        json!({"sessionId":session,"command":"resume"}),
    );
    assert_eq!(acp.response(6)["error"]["code"], -32602);
    send_prompt(&mut acp, 7, &session, "/goal resume");
    let held = provider.request();
    acp.send(
        8,
        "_mimir/session/goal",
        json!({"sessionId":session,"command":"show"}),
    );
    assert_eq!(acp.response(8)["result"]["goal"]["phase"], "active");
    // Both controls may race, but neither owns a future successor's token.
    acp.send_raw(
        &json!({"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId":session}})
            .to_string(),
    );
    acp.send(
        9,
        "_mimir/session/goal",
        json!({"sessionId":session,"command":"pause"}),
    );
    let response = acp.response(9);
    assert!(
        response["result"]["goal"]["phase"] == "paused" || response["error"]["code"] == -32600,
        "{response}"
    );
    assert!(collect_extended(&acp, 7)["result"].is_object());
    drop(held);
    acp.send(10, "_mimir/session/state", json!({"sessionId":session}));
    assert_eq!(acp.response(10)["result"]["goal"]["phase"], "paused");
    send_prompt(&mut acp, 11, &session, "/goal resume");
    provider.request().respond(&tool_completion(
        "finish",
        "finish_goal",
        json!({"outcome":"Fixture healthy","verification":"Checked fixture"}),
    ));
    provider.request().respond(&text_completion(
        r#"{"verdict":"accept","reason":"verified"}"#,
    ));
    provider
        .request()
        .respond(&text_completion("Goal finished"));
    let completed = acp.matching(|message| {
        message["method"] == "_mimir/session/state"
            && message["params"]["goal"]["phase"] == "complete"
    });
    assert_eq!(
        completed["params"]["goal"]["completion"]["outcome"],
        "Fixture healthy"
    );
    let wire = completed.to_string();
    assert!(
        !wire.contains("workRounds")
            && !wire.contains("controller")
            && !wire.contains("checkFeedback")
    );
    assert_prompt_end_turn(&collect_extended(&acp, 11), 11);
    close_extended(acp, &session);
}

#[test]
fn child_transcript_is_public_normalized_and_parent_scoped() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let cwd = acp.cwd("public-child");
    fs::write(cwd.join("child.txt"), "PUBLIC_CHILD_OUTPUT\n").unwrap();
    initialize_extended(&mut acp);
    let session = new_extended(&mut acp, 2, &cwd);
    let other = new_extended(&mut acp, 20, &cwd);
    send_prompt(&mut acp, 3, &session, "Delegate inspection");
    provider.request().respond(&tool_completion(
        "launch",
        "agent",
        json!({
            "operation":{"kind":"launch","agent":"explore"},
            "brief":{"objective":"PRIVATE_DELEGATION_SENTINEL inspect file"},
            "description":"Inspect file", "run_in_background":false
        }),
    ));
    provider.request().respond(&tool_completion(
        "read",
        "read_file",
        json!({"paths":["child.txt"],"include_anchors":false}),
    ));
    let held = provider.request();
    acp.send(4, "_mimir/session/state", json!({"sessionId":session}));
    let state = acp.response(4);
    let child = state["result"]["children"][0]["childId"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(state["result"]["children"][0]["toolCallId"].is_string());
    let original_tool_id = state["result"]["children"][0]["toolCallId"].clone();
    acp.send(
        5,
        "_mimir/session/child",
        json!({"sessionId":session,"childId":child}),
    );
    let response = acp.response(5);
    let initial_revision = response["result"]["revision"].clone();
    let updates = response["result"]["updates"]
        .as_array()
        .expect("public updates");
    assert!(updates.iter().any(|u| u["sessionUpdate"] == "tool_call"));
    assert!(response.to_string().contains("PUBLIC_CHILD_OUTPUT"));
    assert!(!response.to_string().contains("PRIVATE_DELEGATION_SENTINEL"));
    assert!(!response.to_string().contains("parent_runtime"));
    assert!(
        updates
            .iter()
            .all(|u| u["sessionUpdate"] != "user_message_chunk"
                && u["sessionUpdate"] != "agent_thought_chunk")
    );
    acp.send(
        6,
        "_mimir/session/child",
        json!({"sessionId":other,"childId":child}),
    );
    assert_eq!(acp.response(6)["error"]["code"], -32600);
    acp.send(
        7,
        "_mimir/session/child",
        json!({"sessionId":session,"childId":"../../outside"}),
    );
    assert_eq!(acp.response(7)["error"]["code"], -32600);
    acp.send(
        8,
        "_mimir/session/child",
        json!({"sessionId":session,"childId":child,"cursor":1,"revision":"stale"}),
    );
    assert_eq!(acp.response(8)["error"]["code"], -32600);
    held.respond(&tool_completion("report", "report_subagent_result", json!({
        "role":"explore", "summary":"Inspection done", "payload":{"kind":"investigation","data":{"findings":[{
            "claim":"Read file", "evidence":[{"path":"child.txt","symbol":"text","detail":"Read"}],"confidence":"high"
        }]}}
    })));
    provider
        .request()
        .respond(&text_completion("Child integrated"));
    let response = collect_extended(&acp, 3);
    assert_prompt_end_turn(&response, 3);
    acp.send(
        9,
        "_mimir/session/child",
        json!({"sessionId":session,"childId":child}),
    );
    let completed = acp.response(9);
    assert!(completed["result"]["updates"].is_array());
    assert_ne!(completed["result"]["revision"], initial_revision);
    acp.send(12, "session/close", json!({"sessionId":session}));
    assert_empty_success(&acp.response(12), 12);
    acp.send(13, "session/resume", lifecycle_params(&session, &cwd));
    assert!(acp.response(13)["result"].is_object());
    assert_available_commands(&acp, &session);
    acp.send(
        14,
        "_mimir/session/child",
        json!({"sessionId":session,"childId":child}),
    );
    assert_eq!(
        acp.response(14)["result"],
        completed["result"],
        "durable child projection and identities survive parent reattachment"
    );
    acp.send(15, "_mimir/session/state", json!({"sessionId":session}));
    assert_eq!(
        acp.response(15)["result"]["children"][0]["toolCallId"],
        original_tool_id
    );
    send_prompt(&mut acp, 30, &session, "Continue the same child");
    provider.request().respond(&tool_completion(
        "continued-launch",
        "agent",
        json!({
            "operation":{"kind":"continue","handle":child},
            "brief":{"objective":"Continue read-only inspection"},
            "description":"Second inspection", "run_in_background":false
        }),
    ));
    let continued = provider.request();
    acp.send(31, "_mimir/session/state", json!({"sessionId":session}));
    let current = acp.response(31)["result"]["children"][0].clone();
    assert_eq!(current["childId"], child);
    assert!(current["toolCallId"].is_string());
    assert_ne!(current["toolCallId"], original_tool_id);
    let actual = acp.matching(|message| {
        message["params"]["update"]["sessionUpdate"] == "tool_call"
            && message["params"]["update"]["toolCallId"] == current["toolCallId"]
    });
    assert_eq!(
        actual["params"]["update"]["toolCallId"],
        current["toolCallId"]
    );
    continued.respond(&tool_completion("continued-report", "report_subagent_result", json!({
        "role":"explore", "summary":"Second inspection done", "payload":{"kind":"investigation","data":{"findings":[{
            "claim":"Inspection complete", "evidence":[{"path":"child.txt","symbol":"text","detail":"Previously read"}],"confidence":"high"
        }]}}
    })));
    provider
        .request()
        .respond(&text_completion("Continuation integrated"));
    assert_prompt_end_turn(&collect_extended(&acp, 30), 30);
    acp.send(32, "session/close", json!({"sessionId":session}));
    assert_empty_success(&acp.response(32), 32);
    acp.send(33, "session/resume", lifecycle_params(&session, &cwd));
    assert!(acp.response(33)["result"].is_object());
    assert_available_commands(&acp, &session);
    acp.send(34, "_mimir/session/state", json!({"sessionId":session}));
    assert_eq!(
        acp.response(34)["result"]["children"][0]["toolCallId"],
        current["toolCallId"]
    );

    acp.send(21, "session/close", json!({"sessionId":other}));
    assert_empty_success(&acp.response(21), 21);
    close_extended(acp, &session);
}
