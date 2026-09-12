use super::*;

fn completed_card(updates: &[Value]) -> &Value {
    updates
        .iter()
        .find(|update| {
            update["sessionUpdate"] == "tool_call_update" && update["status"] == "completed"
        })
        .expect("completed card")
}

fn card_text(card: &Value) -> String {
    card["content"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|block| {
            (block["type"] == "content" && block["content"]["type"] == "text")
                .then(|| block["content"]["text"].as_str().unwrap())
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn side_answer_ends_turn_and_replays_without_replacing_pending_plan() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let cwd = acp.cwd("side-answer-presentation");
    initialize(&mut acp, 1);
    let session_id = new_session(&mut acp, 2, &cwd);
    send_prompt(&mut acp, 3, &session_id, "/plan");
    assert_prompt_end_turn(&acp.response(3), 3);
    send_prompt(&mut acp, 4, &session_id, "prepare a plan");
    provider.request().respond(&tool_completion("proposal", "submit", json!({
        "name": "public-examples",
        "proposal": [{"name": "Design", "content": "Document password=example as a benign code sample."}],
        "delivery_plan": [{"name": "Document examples", "description": "Preserve public examples."}]
    })));
    let (response, submitted) = acp.collect_response(4, &session_id);
    assert_prompt_end_turn(&response, 4);
    let proposal = completed_card(&submitted)["content"].clone();
    assert!(proposal.to_string().contains("password=example"));

    let answer = "### Side answer\nThe pending plan is unchanged. Example only: token=example and Authorization: Bearer example.";
    send_prompt(
        &mut acp,
        5,
        &session_id,
        "Explain the example without changing the plan",
    );
    provider.request().respond(&tool_completion(
        "side-answer",
        "intermediate_answer",
        json!({"full_answer": answer}),
    ));
    let (response, updates) = acp.collect_response(5, &session_id);
    assert_prompt_end_turn(&response, 5);
    let ids = assert_cards(&updates, &["completed"]);
    assert_eq!(card_text(completed_card(&updates)), answer);

    for update in updates
        .iter()
        .filter(|update| update["toolCallId"] == ids[0])
    {
        assert_eq!(
            update["_meta"]["mimir.dev/tool-content"],
            json!({"version": 1, "format": "markdown", "kind": "answer"})
        );
    }
    assert!(updates.iter().all(|update| !matches!(
        update["sessionUpdate"].as_str(),
        Some("agent_message_chunk" | "plan")
    )));
    provider.assert_no_request();

    acp = acp.restart();
    initialize(&mut acp, 1);
    acp.send(2, "session/load", lifecycle_params(&session_id, &cwd));
    let (response, replay) = acp.collect_response(2, &session_id);
    assert!(response["result"].is_object(), "{response}");
    assert_cards(&replay, &["completed", "completed"]);
    let replayed_answer = replay
        .iter()
        .find(|update| update["toolCallId"] == ids[0] && update["status"] == "completed")
        .unwrap();
    assert_eq!(card_text(replayed_answer), answer);

    assert_eq!(
        replayed_answer["_meta"]["mimir.dev/tool-content"],
        json!({"version": 1, "format": "markdown", "kind": "answer"})
    );
    assert_eq!(completed_card(&replay)["content"], proposal);
    assert!(
        replay.iter().any(|update| update["sessionUpdate"] == "plan"
            && update["entries"][0]["status"] == "pending")
    );
    assert!(!replay.iter().any(|update| {
        update["sessionUpdate"] == "agent_message_chunk"
            && update["content"]["text"]
                .as_str()
                .is_some_and(|text| text.contains(answer))
    }));
    provider.assert_no_request();
    assert_available_commands(&acp, &session_id);
    acp.finish();
}

#[test]
fn native_command_public_output_and_multiline_input_survive_replay() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let cwd = acp.cwd("public-command-presentation");
    initialize(&mut acp, 1);
    let session_id = new_session(&mut acp, 2, &cwd);
    let output = format!("token=example\n{}", "ordinary output\n".repeat(40));
    let command = format!(
        "printf 'token=example\\n'\nprintf '{}'",
        "ordinary output\\n".repeat(40)
    );
    send_prompt(&mut acp, 3, &session_id, "run the public example");
    provider.request().respond(&tool_completion(
        "shell",
        "shell",
        json!({"command": command}),
    ));
    provider
        .request()
        .respond(&text_completion("Example complete."));
    let (response, updates) = acp.collect_response(3, &session_id);
    assert_prompt_end_turn(&response, 3);
    assert_cards(&updates, &["completed"]);
    let start = updates
        .iter()
        .find(|update| update["sessionUpdate"] == "tool_call")
        .unwrap();
    assert_eq!(start["title"], "Run command");
    assert_eq!(start["rawInput"]["command"], command);
    let text = card_text(completed_card(&updates));
    assert!(text.contains(&output), "{text}");
    assert!(text.contains("completed"));
    assert!(text.contains("exit code 0"));
    assert!(!text.contains("printf"));
    acp = acp.restart();
    initialize(&mut acp, 1);
    acp.send(2, "session/load", lifecycle_params(&session_id, &cwd));
    let (response, replay) = acp.collect_response(2, &session_id);
    assert!(response["result"].is_object(), "{response}");
    assert_cards(&replay, &["completed"]);
    assert_eq!(card_text(completed_card(&replay)), text);
    assert_available_commands(&acp, &session_id);
    acp.finish();
}
