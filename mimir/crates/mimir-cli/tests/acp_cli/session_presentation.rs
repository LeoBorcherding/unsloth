use super::*;

fn messages(updates: &[Value], kind: &str) -> BTreeMap<String, String> {
    let mut messages = BTreeMap::<String, String>::new();
    for update in updates
        .iter()
        .filter(|update| update["sessionUpdate"] == kind)
    {
        let id = update["messageId"].as_str().expect("standard messageId");
        assert!(!id.is_empty());
        messages
            .entry(id.into())
            .or_default()
            .push_str(update["content"]["text"].as_str().expect("public text"));
    }
    messages
}

fn listed_metadata(acp: &mut AcpProcess, id: u64, session_id: &str, cwd: &Path) -> Value {
    acp.send(id, "session/list", json!({"cwd": cwd}));
    let response = acp.response(id);
    let listed = response["result"]["sessions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|session| session["sessionId"] == session_id)
        .expect("listed session");
    json!({"title": listed["title"], "updatedAt": listed["updatedAt"]})
}

fn apply_metadata(metadata: &mut Value, updates: &[Value]) -> usize {
    let mut count = 0;
    for update in updates
        .iter()
        .filter(|update| update["sessionUpdate"] == "session_info_update")
    {
        let previous = metadata.clone();
        for field in ["title", "updatedAt"] {
            if let Some(value) = update.get(field) {
                metadata[field] = value.clone();
            }
        }
        assert_ne!(*metadata, previous, "redundant metadata notification");
        count += 1;
    }
    count
}

#[test]
fn message_ids_and_pushed_metadata_match_durable_replay_and_listing() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let package = acp.root().join("agent/plugins/dev.mimir.commands");
    fs::create_dir_all(&package).unwrap();
    fs::write(package.join("mimir-plugin.toml"),
        "manifest_version = 1\nid = \"dev.mimir.commands\"\nversion = \"0.0.0\"\nartifact = \"plugin.wasm\"\n").unwrap();
    fs::write(
        package.join("plugin.wasm"),
        include_bytes!("../../../mimir-plugin/src/human_command_guest.wasm"),
    )
    .unwrap();
    let cwd = acp.cwd("session-presentation");
    initialize(&mut acp, 1);
    let session_id = new_session_with_commands(&mut acp, 2, &cwd, HUMAN_COMMAND_FIXTURE_COMMANDS);
    let mut metadata = listed_metadata(&mut acp, 3, &session_id, &cwd);
    // Use the existing guest command's genuinely transient Display path.
    send_prompt(&mut acp, 8, &session_id, "/echo Transient notice");
    let (response, updates) = acp.collect_response(8, &session_id);
    assert_prompt_end_turn(&response, 8);
    let notices = messages(&updates, "agent_message_chunk");
    assert!(!notices.is_empty());
    assert!(notices.keys().all(|id| id.starts_with("notice:")));
    assert_eq!(
        apply_metadata(&mut metadata, &updates),
        0,
        "model-free notice is not durable activity"
    );
    provider.assert_no_request();
    acp.assert_silent();

    let answer = "same public answer é\n".repeat(4000);
    let mut live_messages = BTreeMap::new();
    for (prompt_id, list_id) in [(4, 5), (6, 7)] {
        send_prompt(&mut acp, prompt_id, &session_id, "Stable public title");
        provider.request().respond(&text_completion(&answer));
        let (response, updates) = acp.collect_response(prompt_id, &session_id);
        assert_prompt_end_turn(&response, prompt_id);
        assert!(
            updates
                .iter()
                .filter(|update| update["sessionUpdate"] == "agent_message_chunk")
                .count()
                > 1,
            "large durable answer should span bounded frames"
        );
        let answers = messages(&updates, "agent_message_chunk");
        assert_eq!(answers.len(), 1, "all parts share one messageId");
        for (id, text) in answers {
            assert_eq!(text, answer);
            assert!(!id.starts_with("notice:"));
            assert!(
                live_messages.insert(id, text).is_none(),
                "equal text is not equal identity"
            );
        }
        assert!(
            messages(&updates, "user_message_chunk").is_empty(),
            "live prompts are not echoed"
        );
        assert!(apply_metadata(&mut metadata, &updates) > 0);
        assert_eq!(
            metadata,
            listed_metadata(&mut acp, list_id, &session_id, &cwd)
        );
        assert_eq!(metadata["title"], "Stable public title");
    }

    assert!(notices.keys().all(|id| !live_messages.contains_key(id)));
    provider.assert_no_request();
    acp.assert_silent();

    acp = acp.restart();
    initialize(&mut acp, 1);
    acp.send(2, "session/load", lifecycle_params(&session_id, &cwd));
    let (response, replay) = acp.collect_response(2, &session_id);
    assert!(response["result"].is_object(), "{response}");
    assert_eq!(messages(&replay, "agent_message_chunk"), live_messages);
    let users = messages(&replay, "user_message_chunk");
    assert_eq!(users.len(), 2);
    assert!(
        users
            .iter()
            .all(|(id, text)| !live_messages.contains_key(id) && text == "Stable public title")
    );
    let mut loaded_metadata = json!({});
    assert!(apply_metadata(&mut loaded_metadata, &replay) > 0);
    assert_eq!(loaded_metadata, metadata);
    assert_eq!(
        loaded_metadata,
        listed_metadata(&mut acp, 3, &session_id, &cwd)
    );
    assert_command_catalog(&acp, &session_id, HUMAN_COMMAND_FIXTURE_COMMANDS);
    acp.send(4, "session/close", json!({"sessionId": session_id}));
    assert_empty_success(&acp.response(4), 4);
    acp.send(5, "session/resume", lifecycle_params(&session_id, &cwd));
    let (response, resumed) = acp.collect_response(5, &session_id);
    assert!(response["result"].is_object(), "{response}");
    assert!(
        resumed.is_empty(),
        "resume must not replay messages or metadata"
    );
    assert_command_catalog(&acp, &session_id, HUMAN_COMMAND_FIXTURE_COMMANDS);
    acp.assert_silent();
    provider.assert_no_request();
    acp.finish();
}
