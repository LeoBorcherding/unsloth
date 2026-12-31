// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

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
fn saved_error_turns_never_replay_provider_diagnostics_as_replies() {
    let diagnostic = "Provider stream error: HTTP 429: PRIVATE_PROVIDER_BODY";
    for content in [
        agent::MessageContent::Text(diagnostic.into()),
        agent::MessageContent::Blocks(vec![agent::ContentBlock::DisplayText(diagnostic.into())]),
    ] {
        let mut record = saved("failed-turn", content);
        assert_eq!(
            entry(&record)[0]["text"],
            diagnostic,
            "ordinary text is not filtered"
        );
        let api::DisplayItem::Message(agent::Message::Assistant(reply)) = &mut record.item else {
            unreachable!()
        };
        reply.stop_reason = Some(agent::StopReason::Error);
        let rows = entry(&record);
        assert_eq!(rows[0]["kind"], "notice");
        assert_eq!(rows[0]["entry_id"], "failed-turn");
        assert_eq!(rows[0]["at"], record.at);
        assert!(!json!(rows).to_string().contains("PRIVATE_PROVIDER_BODY"));
    }
}

#[test]
fn a_saved_reply_carries_only_its_servers_timings() {
    let mut record = saved(
        "reply",
        agent::MessageContent::Blocks(vec![
            thinking("Check".into()),
            agent::ContentBlock::DisplayText("Answer".into()),
        ]),
    );
    let mut rows = |provider_usage: Value| {
        let api::DisplayItem::Message(agent::Message::Assistant(message)) = &mut record.item else {
            unreachable!()
        };
        message.stop_reason = Some(agent::StopReason::EndTurn);
        message.usage = Some(agent::Usage {
            input_tokens: 120,
            output_tokens: 40,
            reasoning_tokens: 10,
            cache_read_tokens: 0,
            cache_write_tokens: 0,
            total_tokens: 170,
            provider_usage: mimir_plugin_sdk::json::encode(provider_usage),
        });
        entry(&record)
    };
    let timings = json!({"prompt_n":20,"prompt_ms":40.5,"predicted_n":50,"predicted_ms":1000.0,
        "predicted_per_second":50.0,"first_token_ms":61.5,"chunks":48});
    let mut reported = timings.clone();
    reported["note"] = json!("PRIVATE_NOTE");

    let shown = rows(json!({"openai":{"id":"PRIVATE_USAGE"},"timings":reported}));
    assert_eq!(shown.len(), 2);
    assert!(shown[0].get("reply").is_none(), "one record per message");
    assert_eq!(
        shown[1]["reply"],
        json!({"stop_reason":"stop","tokens":50,"timings":timings})
    );
    assert!(!json!(shown).to_string().contains("PRIVATE_"));

    let repeated =
        rows(json!({"timings":{"predicted_n":1},"last_provider_usage":{"timings":timings}}));
    assert_eq!(repeated[1]["reply"]["timings"], timings);

    let cloud = rows(json!({"openai":{"completion_tokens":50}}));
    assert_eq!(cloud[1]["reply"]["timings"], Value::Null);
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
