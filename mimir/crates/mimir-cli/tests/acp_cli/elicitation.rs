use super::*;

fn initialize_forms(acp: &mut AcpProcess, forms: Value) {
    acp.send(1, "initialize", json!({"protocolVersion":1,"clientCapabilities":{"elicitation":forms},"clientInfo":{"name":"form-fixture","version":"1"}}));
    assert!(acp.response(1).get("result").is_some());
}

fn question_input() -> Value {
    json!({"questions":[
        {"id":"name","prompt":"What name should the example use?"},
        {"id":"single","prompt":"Which implementation?","options":[{"label":"Same","description":"First"},{"label":"Same","description":"Second"}]},
        {"id":"multiple","prompt":"Which checks?","allow_multiple":true,"options":[{"label":"Unit","description":"Fast"},{"label":"Process","description":"Wire"}]}
    ]})
}

fn has_question_tool(body: &Value) -> bool {
    body["tools"]
        .as_array()
        .unwrap()
        .iter()
        .any(|tool| tool["function"]["name"] == "ask_user")
}

#[test]
fn elicitation_answers_are_exact_and_replay_does_not_ask_again() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let cwd = acp.cwd("forms");
    initialize_forms(&mut acp, json!({"form":{}}));
    let session = new_session(&mut acp, 2, &cwd);
    send_prompt(&mut acp, 3, &session, "Ask for the example choices");
    let request = provider.request();
    assert!(has_question_tool(&request.body));
    request.respond(&tool_completion(
        "reusable-provider-id",
        "ask_user",
        question_input(),
    ));
    let start = tool_start(&acp);
    let invocation = start["params"]["update"]["toolCallId"].as_str().unwrap();
    let form = acp.matching(|message| message["method"] == "elicitation/create");
    assert_eq!(form["params"]["mode"], "form");
    assert_eq!(form["params"]["sessionId"], session);
    assert_eq!(form["params"]["toolCallId"], invocation);
    assert_ne!(invocation, "reusable-provider-id");
    assert_eq!(
        form["params"]["requestedSchema"]["required"],
        json!(["q0", "q1", "q2"])
    );
    acp.send_raw(&json!({"jsonrpc":"2.0","id":form["id"],"result":{"action":"accept","content":{"q0":"  Casey api_key=example  ","q1":"o1","q1_note":"preserve notes","q2":["o0","o1"]}}}).to_string());
    let next = provider.request();
    let messages = next.body["messages"].to_string();
    for text in [
        "  Casey api_key=example  ",
        "Same",
        "preserve notes",
        "Unit",
        "Process",
    ] {
        assert!(messages.contains(text), "{messages}");
    }
    next.respond(&text_completion("Choices accepted."));
    assert_agent_chunk(&acp, &session, "Choices accepted.");
    assert_prompt_end_turn(&acp.response(3), 3);
    assert_eq!(
        tool_finished(&acp, invocation)["params"]["update"]["status"],
        "completed"
    );
    acp.send(4, "session/close", json!({"sessionId":session}));
    assert_empty_success(&acp.response(4), 4);
    acp.send(5, "session/load", lifecycle_params(&session, &cwd));
    let (response, updates) = acp.collect_response(5, &session);
    assert!(response.get("result").is_some(), "{response}");
    assert!(
        updates
            .iter()
            .any(|update| update["toolCallId"] == invocation)
    );
    assert_available_commands(&acp, &session);
    // A rebuilt root still sees form support; replay itself made no provider request.
    provider.assert_no_request();
    send_prompt(&mut acp, 6, &session, "Continue without asking");
    let request = provider.request();
    assert!(has_question_tool(&request.body));
    request.respond(&text_completion("Continued."));
    assert_agent_chunk(&acp, &session, "Continued.");
    assert_prompt_end_turn(&acp.response(6), 6);
    acp.finish();
}

#[test]
fn elicitation_requires_explicit_non_null_form_support() {
    for capability in [json!({}), json!({"form":null}), json!({"url":{}})] {
        let provider = ProviderServer::start();
        let mut acp = AcpProcess::start_with_provider(provider.base_url());
        let cwd = acp.cwd("no-forms");
        initialize_forms(&mut acp, capability);
        let session = new_session(&mut acp, 2, &cwd);
        send_prompt(&mut acp, 3, &session, "What do you need?");
        let request = provider.request();
        assert!(!has_question_tool(&request.body));
        assert!(
            request.body["messages"]
                .to_string()
                .contains("ask in ordinary text")
        );
        request.respond(&text_completion("Which approach do you prefer?"));
        assert_agent_chunk(&acp, &session, "Which approach do you prefer?");
        assert_prompt_end_turn(&acp.response(3), 3);
        acp.finish();
    }
}

#[test]
fn elicitation_decline_malformed_and_transport_errors_do_not_invent_answers() {
    for response in [
        json!({"result":{"action":"decline"}}),
        json!({"result":{"action":"cancel"}}),
        json!({"result":{"action":"accept","content":{"q0":42}}}),
        json!({"error":{"code":-32603,"message":"private diagnostic api_key=do-not-display"}}),
    ] {
        let provider = ProviderServer::start();
        let mut acp = AcpProcess::start_with_provider(provider.base_url());
        let cwd = acp.cwd("declined-forms");
        initialize_forms(&mut acp, json!({"form":{}}));
        let session = new_session(&mut acp, 2, &cwd);
        send_prompt(&mut acp, 3, &session, "Ask one question");
        provider.request().respond(&tool_completion(
            "ask",
            "ask_user",
            json!({"questions":[{"id":"name","prompt":"Which example name?"}]}),
        ));
        let start = tool_start(&acp);
        let id = start["params"]["update"]["toolCallId"].as_str().unwrap();
        let form = acp.matching(|message| message["method"] == "elicitation/create");
        let mut response = response;
        response["jsonrpc"] = json!("2.0");
        response["id"] = form["id"].clone();
        acp.send_raw(&response.to_string());
        let next = provider.request();
        let messages = next.body["messages"].to_string();
        assert!(!messages.contains("User replied:"), "{messages}");
        assert!(!messages.contains("do-not-display"), "{messages}");
        next.respond(&text_completion("No answer supplied."));
        assert_agent_chunk(&acp, &session, "No answer supplied.");
        assert_prompt_end_turn(&acp.response(3), 3);
        let finished = tool_finished(&acp, id);
        assert_eq!(finished["params"]["update"]["status"], "failed");
        assert!(!finished.to_string().contains("do-not-display"));
        acp.finish();
    }
}

#[test]
fn elicitation_cancelled_rpc_cannot_settle_successor_question() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let cwd = acp.cwd("cancelled-forms");
    initialize_forms(&mut acp, json!({"form":{}}));
    let session = new_session(&mut acp, 2, &cwd);
    let question = json!({"questions":[{"id":"name","prompt":"Which example name?"}]});
    send_prompt(&mut acp, 3, &session, "Ask one question");
    provider.request().respond(&tool_completion(
        "same-provider-id",
        "ask_user",
        question.clone(),
    ));
    let old = acp.matching(|message| message["method"] == "elicitation/create");
    acp.send_raw(
        &json!({"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId":session}})
            .to_string(),
    );
    assert_eq!(acp.response(3)["result"]["stopReason"], "cancelled");
    let cancelled = acp.matching(|message| message["method"] == "$/cancel_request");
    assert_eq!(cancelled["params"]["requestId"], old["id"]);
    send_prompt(&mut acp, 4, &session, "Ask a fresh question");
    provider
        .request()
        .respond(&tool_completion("same-provider-id", "ask_user", question));
    let new = acp.matching(|message| message["method"] == "elicitation/create");
    assert_ne!(old["id"], new["id"]);
    assert_ne!(old["params"]["toolCallId"], new["params"]["toolCallId"]);
    acp.send_raw(&json!({"jsonrpc":"2.0","id":old["id"],"result":{"action":"accept","content":{"q0":"stale answer"}}}).to_string());
    acp.send_raw(&json!({"jsonrpc":"2.0","id":new["id"],"result":{"action":"accept","content":{"q0":"fresh answer"}}}).to_string());
    let next = provider.request();
    let messages = next.body["messages"].to_string();
    assert!(messages.contains("fresh answer"));
    assert!(!messages.contains("stale answer"));
    next.respond(&text_completion("Fresh answer accepted."));
    assert_agent_chunk(&acp, &session, "Fresh answer accepted.");
    assert_prompt_end_turn(&acp.response(4), 4);
    acp.finish();
}

#[test]
fn elicitation_close_and_eof_cancel_held_forms() {
    for explicit_close in [true, false] {
        let provider = ProviderServer::start();
        let mut acp = AcpProcess::start_with_provider(provider.base_url());
        let cwd = acp.cwd("closed-form");
        initialize_forms(&mut acp, json!({"form":{}}));
        let session = new_session(&mut acp, 2, &cwd);
        send_prompt(&mut acp, 3, &session, "Ask one question");
        provider.request().respond(&tool_completion(
            "ask",
            "ask_user",
            json!({"questions":[{"id":"name","prompt":"Which example name?"}]}),
        ));
        let form = acp.matching(|message| message["method"] == "elicitation/create");
        let started = tool_start(&acp);
        assert_eq!(
            started["params"]["update"]["toolCallId"],
            form["params"]["toolCallId"]
        );
        if explicit_close {
            acp.send(4, "session/close", json!({"sessionId":session}));
            assert_empty_success(&acp.response(4), 4);
            assert_eq!(acp.response(3)["result"]["stopReason"], "cancelled");
            let cancelled = acp.matching(|message| message["method"] == "$/cancel_request");
            assert_eq!(cancelled["params"]["requestId"], form["id"]);
        }
        // EOF closes delivery, but metadata already queued on stdout can still
        // arrive. Collect it here explicitly; ordinary finish() stays strict.
        let mut eof_metadata = Vec::new();
        if !explicit_close {
            drop(acp.stdin.take());
            loop {
                let line = match acp.stdout.recv_timeout(IO_DEADLINE) {
                    Ok(line) => line,
                    Err(RecvTimeoutError::Disconnected) => break,
                    Err(error) => panic!("EOF did not finish delivery: {error}"),
                };
                let frame: Value = serde_json::from_str(&line).expect("protocol stdout");
                assert!(
                    frame.get("id").is_none(),
                    "no RPC response/request after EOF: {frame}"
                );
                assert_eq!(frame["method"], "session/update", "{frame}");
                assert_eq!(frame["params"]["sessionId"], session, "{frame}");
                let update = frame["params"]["update"].clone();
                assert!(
                    matches!(
                        update["sessionUpdate"].as_str(),
                        Some("session_info_update" | "usage_update")
                    ),
                    "unexpected final output: {frame}"
                );
                eof_metadata.push(update);
            }
        }
        let sandbox = acp.sandbox.clone();
        let stderr = acp.finish();
        assert!(!stderr.contains("cleanup warning"), "{stderr}");
        let mut reopened = AcpProcess::spawn(sandbox);
        initialize_forms(&mut reopened, json!({"form":{}}));
        reopened.send(2, "session/load", lifecycle_params(&session, &cwd));
        let (response, updates) = reopened.collect_response(2, &session);
        assert!(response["result"].is_object(), "{response}");
        assert_cards(&updates, &["failed"]);
        assert!(
            updates
                .iter()
                .all(|update| update["sessionUpdate"] != "agent_message_chunk"),
            "cancelled form cannot manufacture a public answer"
        );
        let saved = updates
            .iter()
            .find(|update| update["sessionUpdate"] == "session_info_update")
            .expect("load metadata from durable history");
        for update in eof_metadata {
            if update["sessionUpdate"] == "usage_update" {
                assert!(
                    update["used"].is_u64() && update["size"].is_u64(),
                    "{update}"
                );
                continue;
            }
            if let Some(title) = update.get("title") {
                assert_eq!(title, &saved["title"]);
            }
            if let Some(updated_at) = update.get("updatedAt") {
                let observed =
                    chrono::DateTime::parse_from_rfc3339(updated_at.as_str().unwrap()).unwrap();
                let durable =
                    chrono::DateTime::parse_from_rfc3339(saved["updatedAt"].as_str().unwrap())
                        .unwrap();
                assert!(
                    observed <= durable,
                    "EOF metadata must describe committed activity"
                );
            }
        }
        assert!(
            !serde_json::to_string(&updates)
                .unwrap()
                .contains("User replied:")
        );
        assert_available_commands(&reopened, &session);
        provider.assert_no_request();
        reopened.finish();
    }
}

#[test]
fn elicitation_capability_is_root_only() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let cwd = acp.cwd("root-only-forms");
    initialize_forms(&mut acp, json!({"form":{}}));
    let session = new_session(&mut acp, 2, &cwd);
    send_prompt(&mut acp, 3, &session, "Delegate a read-only check");
    let root = provider.request();
    assert!(has_question_tool(&root.body));
    root.respond(&tool_completion(
        "delegate",
        "agent",
        json!({
            "operation":{"kind":"launch","agent":"explore"},
            "brief":{"objective":"Return one sentence without asking questions."},
            "description":"Read-only check","run_in_background":false
        }),
    ));
    let child = provider.request();
    assert!(!has_question_tool(&child.body));
    child.respond(&tool_completion("report", "report_subagent_result", json!({
        "role":"explore", "summary":"Child checked.",
        "payload":{"kind":"investigation","data":{"findings":[{"claim":"No question needed", "evidence":[{"path":"Cargo.toml","symbol":"workspace","detail":"Read-only fixture"}],"confidence":"high"}]}}
    })));
    let root = provider.request();
    assert!(has_question_tool(&root.body));
    root.respond(&text_completion("Root finished."));
    assert_agent_chunk(&acp, &session, "Root finished.");
    assert_prompt_end_turn(&acp.response(3), 3);
    acp.finish();
}
