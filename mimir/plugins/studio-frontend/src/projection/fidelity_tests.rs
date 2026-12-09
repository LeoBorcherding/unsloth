use super::*;

fn saved(id: &str, content: agent::MessageContent) -> api::DisplayEntry {
    api::DisplayEntry {
        at: "2026-12-09T10:24:00.000Z".into(),
        answer: None,
        id: id.into(),
        item: api::DisplayItem::Message(agent::Message::Assistant(agent::AssistantMessage {
            content,
            model: None,
            usage: None,
            request_token_anchor: None,
            stop_reason: None,
            provider_data: mimir_plugin_sdk::json::encode(Value::Null),
        })),
    }
}

fn thinking(text: String) -> agent::ContentBlock {
    agent::ContentBlock::Thinking(agent::ThinkingBlock {
        thinking: text,
        signature: "PRIVATE_SIGNATURE".into(),
        kind: agent::ThinkingKind::Summary,
        duration_ms: 1,
        provider_metadata: agent::ProviderMetadata {
            openai_responses: None,
        },
    })
}

#[test]
fn fidelity_saved_answer_preserves_all_7171_bytes() {
    let answer = format!("{}TAIL", "x".repeat(7167));
    let rows = entry(&saved(
        "native-entry",
        agent::MessageContent::Text(answer.clone()),
    ));
    let shown = rows[0]["text"].as_str().unwrap();
    assert_eq!(shown.len(), answer.len(), "saved answer lost bytes");
    assert_eq!(shown, answer);
    assert_eq!(rows[0]["id"], "native-entry");
    assert_eq!(rows[0]["entry_id"], "native-entry");
    assert_eq!(rows[0]["clipped"], false);
}

#[test]
fn fidelity_long_unicode_reasoning_and_text_match_live_and_saved() {
    let answer = format!("{}ANSWER_TAIL", "🦀é\0\"\\".repeat(5000));
    let reasoning = format!("{}REASONING_TAIL", "理由\n".repeat(5000));
    let mut projection = Projection::default();
    let mut actual = Vec::new();
    for (index, text) in [(0, &reasoning), (1, &answer)] {
        let mut row_id = None;
        let mut assembled = String::new();
        for (position, part) in text.chars().collect::<Vec<_>>().chunks(1000).enumerate() {
            let value = part.iter().collect();
            let event = if index == 0 {
                observed::Event::ThinkingDelta(observed::ThinkingDelta {
                    index,
                    value,
                    kind: agent::ThinkingKind::Summary,
                })
            } else {
                observed::Event::TextDelta(observed::IndexedValue { index, value })
            };
            let delta = projection
                .event(&tests::live(event, position as u64 + 1))
                .unwrap();
            let current = delta["row"]["id"].clone();
            if let Some(id) = row_id.replace(current.clone()) {
                assert_eq!(current, id, "continuation changed native block identity");
            }
            assert_eq!(delta["type"], "text_delta");
            assert_eq!(delta["offset"], assembled.len());
            assembled.push_str(delta["delta"].as_str().unwrap());
        }
        assert_eq!(assembled.len(), text.len());
        assert_eq!(&assembled, text);
        actual.push(json!(assembled));
    }
    let record = saved(
        "saved-exact",
        agent::MessageContent::Blocks(vec![
            thinking(reasoning.clone()),
            agent::ContentBlock::DisplayText(answer.clone()),
            agent::ContentBlock::ModelContext("PRIVATE_CONTEXT".into()),
        ]),
    );
    let rows = entry(&record);
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["id"], "saved-exact:0");
    assert_eq!(rows[1]["id"], "saved-exact:1");
    assert_eq!(
        rows.iter()
            .map(|row| row["text"].clone())
            .collect::<Vec<_>>(),
        actual
    );
    assert!(!serde_json::to_string(&rows).unwrap().contains("PRIVATE_"));
}

#[test]
fn fidelity_combined_blocks_preserve_order_and_original_indexes() {
    let mut blocks = vec![agent::ContentBlock::ModelContext("PRIVATE_CONTEXT".into())];
    for index in 1..=40 {
        blocks.push(if index % 2 == 0 {
            thinking(format!("reasoning-{index}-{}TAIL", "r".repeat(1000)))
        } else {
            agent::ContentBlock::DisplayText(format!("answer-{index}-{}TAIL", "a".repeat(1000)))
        });
    }
    let rows = entry(&saved(
        "native-blocks",
        agent::MessageContent::Blocks(blocks),
    ));
    assert_eq!(rows.len(), 40, "public blocks were omitted");
    for (index, row) in rows.iter().enumerate() {
        let original = index + 1;
        assert_eq!(row["id"], format!("native-blocks:{original}"));
        assert_eq!(row["entry_id"], "native-blocks");
        assert_eq!(
            row["kind"],
            if original % 2 == 0 {
                "reasoning"
            } else {
                "assistant"
            }
        );
        assert!(row["text"].as_str().unwrap().ends_with("TAIL"));
        assert_eq!(row["clipped"], false);
    }
}

#[test]
fn fidelity_public_tool_output_is_complete_in_live_and_saved_rows() {
    let public = format!("{}TOOL_TAIL", "🦀\0\"tool output\n".repeat(2500));
    let record = api::DisplayEntry {
        at: "2026-12-09T10:24:00.000Z".into(),
        id: "saved-tool".into(),
        answer: None,
        item: api::DisplayItem::Message(agent::Message::ToolResult(agent::ToolResultMessage {
            invocation_id: Some("invocation-exact".into()),
            tool_call_id: "call-exact".into(),
            tool_name: "shell".into(),
            presentation: Some(tests::style()),
            display_content: vec![presentation::DisplayContent::Text(public.clone())],
            content: agent::ToolResultContent::Text("PRIVATE_MODEL".into()),
            is_error: false,
            outcome: None,
            details: mimir_plugin_sdk::json::encode(Value::Null),
            output_profile: None,
        })),
    };
    let live = Projection::default()
        .event(&tests::live(
            observed::Event::ToolFinished(observed::ToolFinished {
                name: "shell".into(),
                id: "call-exact".into(),
                invocation_id: "invocation-exact".into(),
                input_json: "PRIVATE_INPUT".into(),
                output: "PRIVATE_FALLBACK".into(),
                model_output: "PRIVATE_MODEL".into(),
                outcome: agent::ToolOutcome::Completed,
                details_json: "PRIVATE_DETAILS".into(),
                output_profile: presentation::ToolOutputProfile::Generic,
                presentation: tests::style(),
                display_content: vec![presentation::DisplayContent::Text(public.clone())],
                duration_ms: 1,
            }),
            1,
        ))
        .unwrap();
    for row in [&entry(&record)[0], &live["rows"][0]] {
        let tool = &row["tool"];
        assert_eq!(
            tool["output"].as_str().unwrap().len(),
            public.len(),
            "tool output lost bytes"
        );
        assert_eq!(tool["output"], public);
        assert_eq!(tool["clipped"], false);
        assert_eq!(tool["call_id"], "call-exact");
        assert_eq!(tool["invocation_id"], "invocation-exact");
        assert!(!row.to_string().contains("PRIVATE_"));
    }
}

#[test]
fn fidelity_conversation_projections_do_not_share_accumulators() {
    let mut first = Projection::default();
    let mut second = Projection::default();
    let delta = |text: &str, position| {
        tests::live(
            observed::Event::TextDelta(observed::IndexedValue {
                index: 0,
                value: text.into(),
            }),
            position,
        )
    };
    first.event(&delta(&"first".repeat(5000), 1));
    let other = second.event(&delta("second conversation", 1)).unwrap();
    assert_eq!(other["delta"], "second conversation");
    assert_eq!(other["offset"], 0);
    first.event(&api::ViewEvent {
        position: 2,
        item: api::ViewItem::Checkpoint(api::ViewCheckpoint {
            cut: api::JournalCut {
                journal: api::JournalRef::Root,
                leaf: Some("first-cut".into()),
            },
            live_invocations: vec![],
        }),
    });
    let next = first.event(&delta("next turn", 3)).unwrap();
    assert_eq!(next["delta"], "next turn");
    assert_eq!(next["offset"], 0);
    let tail = second.event(&delta(" tail", 3)).unwrap();
    assert_eq!(tail["delta"], " tail");
    assert_eq!(tail["offset"], "second conversation".len());
}
