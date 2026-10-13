use super::*;

fn waiting() -> api::ViewState {
    let mut state = native_state();
    state.user_request = Some(serde_json::from_value(json!({"id":"question", "questions":[
        {"id":"path","prompt":"Which path?","allow_multiple":true,"options":[{"label":"src","description":"Sources"},{"label":"tests","description":"Tests"}]}]})).unwrap());
    state
}
#[test]
fn question_controls_and_view_target_follow_native_state_and_terminal_cleanup() {
    let mut projection = Projection::default();
    let state = waiting();
    let event = projection
        .event(&api::ViewEvent {
            position: 1,
            item: api::ViewItem::State(state.clone()),
        })
        .unwrap();
    assert_eq!(event["state"]["pending_user_request"], true);
    assert_eq!(
        event["state"]["user_request"]["questions"][0]["prompt"],
        "Which path?"
    );
    assert_eq!(
        event["state"]["user_request"]["questions"][0]["allow_multiple"],
        true
    );
    assert_eq!(
        event["state"]["user_request"]["questions"][0]["options"][0]["description"],
        "Sources"
    );
    assert!(projection.matches_answer("conversation", "request", "question"));
    for (conversation, request, question) in [
        ("other", "request", "question"),
        ("conversation", "other", "question"),
        ("conversation", "request", "other"),
    ] {
        assert!(!projection.matches_answer(conversation, request, question));
    }
    let mut replaced = state.clone();
    replaced.user_request.as_mut().unwrap().id = "replacement".into();
    projection.event(&api::ViewEvent {
        position: 2,
        item: api::ViewItem::Reset(api::ViewStart {
            state: replaced,
            children: vec![],
            recovering: true,
            root: api::ViewCheckpoint {
                cut: api::JournalCut {
                    journal: api::JournalRef::Root,
                    leaf: None,
                },
                live_invocations: vec![],
            },
        }),
    });
    assert!(!projection.matches_answer("conversation", "request", "question"));
    assert!(projection.matches_answer("conversation", "request", "replacement"));
    projection.event(&api::ViewEvent {
        position: 3,
        item: api::ViewItem::Completed(api::Completion {
            request_id: "request".into(),
            stop_reason: "cancelled".into(),
            error: None,
        }),
    });
    assert!(!projection.matches_answer("conversation", "request", "replacement"));
    projection.event(&api::ViewEvent {
        position: 4,
        item: api::ViewItem::State(native_state()),
    });
    assert!(projection.answer_target.is_none());
    assert_eq!(
        super::super::state(&native_state())["user_request"],
        Value::Null
    );
}

#[test]
fn saved_answer_metadata_is_typed_lossless_and_does_not_decode_private_details() {
    let answer = api::AcceptedAnswer {
        request_id: "request".into(),
        user_request_id: "question".into(),
        answers: vec![api::Answer {
            question_id: "path".into(),
            selected_options: vec!["src".into()],
            freeform_text: Some(format!("  {}  ", "exact\n".repeat(1800))),
            none_of_above: false,
        }],
    };
    let saved = api::DisplayEntry {
        id: "native-entry".into(),
        answer: Some(answer.clone()),
        item: api::DisplayItem::Message(agent::Message::ToolResult(agent::ToolResultMessage {
            invocation_id: Some("invocation".into()),
            presentation: None,
            display_content: vec![],
            tool_call_id: "call".into(),
            tool_name: "ask_user".into(),
            content: agent::ToolResultContent::Text("User replied".into()),
            is_error: false,
            details: mimir_plugin_sdk::json::encode(
                json!({"secret":"PRIVATE_SECRET", "ask_user_response":{"answers":[]}}),
            ),
        })),
    };
    let rows = entry(&saved);
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["kind"], "tool");
    assert!(rows[0].get("answer").is_none());
    assert_eq!(rows[1]["kind"], "user");
    assert_eq!(rows[1]["id"], "answer:native-entry");
    assert_eq!(rows[1]["answer"], json!(answer));
    assert_eq!(rows[1]["entry_id"], "native-entry");
    assert_eq!(rows[1]["request_id"], "request");
    assert!(rows[1]["text"].as_str().unwrap().contains("src"));
    assert!(rows[1]["text"].as_str().unwrap().contains("exact\n"));
    assert!(!json!(rows).to_string().contains("PRIVATE_SECRET"));
    assert!(crate::protocol::encode(&json!({"id":1,"result":{"rows":rows}})).is_ok());
    let mut private_only = saved;
    private_only.answer = None;
    assert_eq!(entry(&private_only).len(), 1);
    assert!(entry(&private_only)[0].get("answer").is_none());
}

#[test]
fn live_accepted_user_row_keeps_tool_failure_separate_and_checkpoint_is_native() {
    let answer = api::AcceptedAnswer {
        request_id: "request".into(),
        user_request_id: "question".into(),
        answers: vec![api::Answer {
            question_id: "path".into(),
            selected_options: vec!["src".into()],
            freeform_text: Some("  exact answer  ".into()),
            none_of_above: false,
        }],
    };
    let event = observed::Event::ToolFinished(observed::ToolFinished {
        name: "ask_user".into(),
        id: "call".into(),
        invocation_id: "invocation".into(),
        input_json: "PRIVATE_INPUT".into(),
        output: "cancelled in post-execution".into(),
        model_output: "PRIVATE_MODEL".into(),
        is_error: true,
        details_json: "PRIVATE_DETAILS".into(),
        output_profile: observed::ToolOutputProfile::Generic,
        presentation: style(),
        display_content: vec![],
        duration_ms: 1,
    });
    let mut event = live(event, 15);
    let api::ViewItem::Observation(value) = &mut event.item else {
        unreachable!()
    };
    value.answer = Some(answer.clone());
    let mut projection = Projection::default();
    let public = projection.event(&event).unwrap();
    let rows = public["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["kind"], "tool");
    assert_eq!(rows[0]["tool"]["status"], "failed");
    assert!(rows[0].get("answer").is_none());
    assert_eq!(rows[1]["kind"], "user");
    assert_eq!(rows[1]["id"], "answer:live:15");
    assert_eq!(rows[1]["entry_id"], Value::Null);
    assert_eq!(rows[1]["request_id"], "request");
    assert_eq!(rows[1]["answer"], json!(answer));
    assert_eq!(rows[1]["text"], "src\n  exact answer  ");
    assert!(!public.to_string().contains("PRIVATE_"));
    assert_eq!(
        projection.event(&event).unwrap(),
        public,
        "repeat delivery upserts the same provisional identity"
    );
    let checkpoint = projection
        .event(&api::ViewEvent {
            position: 16,
            item: api::ViewItem::Checkpoint(api::ViewCheckpoint {
                cut: api::JournalCut {
                    journal: api::JournalRef::Root,
                    leaf: Some("native-entry".into()),
                },
                live_invocations: vec![],
            }),
        })
        .unwrap();
    assert_eq!(checkpoint["type"], "checkpoint");
    assert_eq!(checkpoint["cut"]["leaf"], "native-entry");
    assert!(projection.tools.is_empty());
}
