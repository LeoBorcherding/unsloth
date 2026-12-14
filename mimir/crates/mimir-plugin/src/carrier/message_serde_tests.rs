//! Host and SDK generators must agree on Message and display-entry JSON,
//! including nested variants.
use super::mimir::{
    agent::agent_types as wit, json::types as json, presentation::types as display,
};

fn arbitrary_json() -> json::JsonValue {
    json::JsonValue {
        root: 0,
        nodes: vec![
            json::JsonNode::Object(vec![json::JsonField {
                key: "é\"\\".into(),
                value: 1,
            }]),
            json::JsonNode::Array(vec![2, 3, 4, 5, 6, 7]),
            json::JsonNode::Null,
            json::JsonNode::Boolean(true),
            json::JsonNode::Signed(i64::MIN),
            json::JsonNode::Unsigned(u64::MAX),
            json::JsonNode::Float(1.25),
            json::JsonNode::StringValue("🦀\n".into()),
        ],
    }
}

fn image() -> display::ImageSource {
    display::ImageSource {
        source_type: "url".into(),
        media_type: None,
        data: None,
        url: Some("https://example.invalid/image".into()),
        detail: Some(display::ImageDetail::High),
    }
}

fn presentation() -> display::ToolPresentation {
    display::ToolPresentation {
        title: "Read".into(),
        running_title: Some("Reading".into()),
        display_kind: display::ToolDisplayKind::FileContentSearch,
        summary: Some("summary".into()),
        locations: vec![display::ToolLocation {
            path: "src/lib.rs".into(),
            line: Some(5),
        }],
        result_state: display::ToolResultState::NoMatches,
        preview: display::ToolPreviewPolicy::Compact,
        subagent: Some(display::SubagentRunPresentation {
            attempt: Some(1),
            agent_id: "agent-id".into(),
            agent: "review".into(),
            model: Some("model".into()),
            description: "Review".into(),
            status: display::SubagentRunStatus::Interrupted,
            continued: true,
            background: false,
            turns: 2,
            timeout_ms: Some(3000),
            remaining_ms: None,
            phase: "done".into(),
            tool_uses: 5,
            tokens: 100,
            context_percent: Some(50),
            compactions: 0,
            elapsed_ms: 60,
        }),
        semantic_content: Some(display::ToolSemanticContent::ReportMarkdown),
        quiet: true,
        group: Some(display::ToolRowGroup {
            key: "reads".into(),
            label: "Read files".into(),
            item: "lib.rs".into(),
        }),
    }
}

fn metadata() -> wit::ProviderMetadata {
    wit::ProviderMetadata {
        openai_responses: Some(wit::OpenaiResponsesMetadata {
            item_id: "item".into(),
            phase: Some(wit::OpenaiResponsesPhase::FinalAnswer),
        }),
    }
}

fn blocks() -> Vec<wit::ContentBlock> {
    vec![
        wit::ContentBlock::Text(wit::TextBlock {
            text: "é🦀\n\"\\".into(),
            provider_metadata: metadata(),
        }),
        wit::ContentBlock::DisplayText("display".into()),
        wit::ContentBlock::ModelContext("context".into()),
        wit::ContentBlock::Image(image()),
        wit::ContentBlock::ToolCall(wit::ToolCallBlock {
            invocation: Some(display::ToolInvocation {
                id: "invocation".into(),
                start: presentation(),
            }),
            id: "call".into(),
            name: "read".into(),
            arguments: arbitrary_json(),
            raw_arguments: Some("{}".into()),
            provider_data: arbitrary_json(),
            provider_metadata: metadata(),
        }),
        wit::ContentBlock::Thinking(wit::ThinkingBlock {
            thinking: "thinking".into(),
            signature: "signature".into(),
            kind: wit::ThinkingKind::Summary,
            duration_ms: 5,
            provider_metadata: metadata(),
        }),
        wit::ContentBlock::RedactedThinking("redacted".into()),
    ]
}

#[test]
fn host_message_json_matches_sdk_serde_exactly() {
    let messages = [
        wit::Message::User(wit::UserMessage {
            content: wit::MessageContent::Blocks(blocks()),
            details: arbitrary_json(),
        }),
        wit::Message::Assistant(wit::AssistantMessage {
            content: wit::MessageContent::Blocks(blocks()),
            model: Some("model".into()),
            usage: Some(wit::Usage {
                input_tokens: 1,
                output_tokens: 2,
                reasoning_tokens: 3,
                cache_read_tokens: 4,
                cache_write_tokens: 5,
                total_tokens: u64::MAX,
                provider_usage: arbitrary_json(),
            }),
            request_token_anchor: Some(wit::RequestTokenAnchor {
                confirmed_prompt_tokens: 1,
                local_prompt_tokens: 2,
                local_messages_tokens: 3,
            }),
            stop_reason: Some(wit::StopReason::ToolUse),
            provider_data: arbitrary_json(),
        }),
        wit::Message::System(wit::SystemMessage {
            content: wit::MessageContent::Text("system".into()),
        }),
        wit::Message::ToolResult(wit::ToolResultMessage {
            output_profile: Some(display::ToolOutputProfile::FileChange(
                display::FileChangeProfile {
                    files: vec![display::FileChangeFile {
                        path: "exact/é.bin".into(),
                        status: "updated".into(),
                        additions: None,
                        deletions: Some(3),
                        replacements: None,
                        binary: true,
                        partial: true,
                        truncated: true,
                        unavailable: true,
                        complete: None,
                        hunks: vec![],
                    }],
                },
            )),
            invocation_id: Some("invocation".into()),
            presentation: Some(presentation()),
            display_content: vec![
                display::DisplayContent::Text("text".into()),
                display::DisplayContent::Image(image()),
                display::DisplayContent::Audio(display::DisplayAudio {
                    data: "audio".into(),
                    mime_type: "audio/wav".into(),
                }),
                display::DisplayContent::ResourceText(display::DisplayResourceText {
                    uri: "text".into(),
                    mime_type: None,
                    text: "text".into(),
                }),
                display::DisplayContent::ResourceBlob(display::DisplayResourceBlob {
                    uri: "blob".into(),
                    mime_type: Some("image/png".into()),
                    blob: "blob".into(),
                }),
                display::DisplayContent::ResourceLink(display::DisplayResourceLink {
                    uri: "link".into(),
                    name: "name".into(),
                    title: Some("title".into()),
                    description: None,
                    mime_type: None,
                    size: Some(5),
                }),
            ],
            tool_call_id: "call".into(),
            tool_name: "read".into(),
            content: wit::ToolResultContent::Blocks(blocks()),
            is_error: true,
            details: arbitrary_json(),
            outcome: Some(wit::ToolOutcome::Denied(Some("é\n".into()))),
        }),
    ];
    for message in messages {
        let host = serde_json::to_vec(&message).unwrap();
        let sdk: mimir_plugin_sdk::raw::agent_types::Message =
            serde_json::from_slice(&host).unwrap();
        assert_eq!(host, serde_json::to_vec(&sdk).unwrap());
        assert_eq!(
            host.len(),
            serde_json::to_vec(&serde_json::to_value(&sdk).unwrap())
                .unwrap()
                .len()
        );
    }
}

#[test]
fn host_display_entry_json_matches_sdk_serde_exactly() {
    use super::mimir::sessions::session_control as session;
    let run = display::SubagentRunPresentation {
        attempt: Some(2),
        agent_id: "agent-1".into(),
        agent: "reviewer".into(),
        model: None,
        description: "Review".into(),
        status: display::SubagentRunStatus::Completed,
        continued: true,
        background: true,
        turns: 1,
        timeout_ms: None,
        remaining_ms: None,
        phase: "done".into(),
        tool_uses: 0,
        tokens: 0,
        context_percent: None,
        compactions: 0,
        elapsed_ms: 5,
    };
    let usage = wit::Usage {
        input_tokens: 1,
        output_tokens: 2,
        reasoning_tokens: 0,
        cache_read_tokens: 0,
        cache_write_tokens: 0,
        total_tokens: 3,
        provider_usage: arbitrary_json(),
    };
    let items = [
        session::DisplayItem::Message(wit::Message::User(wit::UserMessage {
            content: wit::MessageContent::Text("é🦀\n".into()),
            details: arbitrary_json(),
        })),
        session::DisplayItem::SubagentCompletions(vec![session::SubagentCompletion {
            run,
            changed_files: vec!["src/lib.rs".into()],
            omitted_changed_files: 3,
            result_preview: "done".into(),
            result_truncated: false,
            usage,
        }]),
        session::DisplayItem::PlanLifecycle(session::PlanLifecycle {
            plan_id: "plan".into(),
            name: "Plan".into(),
            status: session::PlanStatus::ReviewPending,
            markdown: Some("# Plan\nExact saved body.".into()),
            fingerprint: "a".repeat(64),
        }),
        session::DisplayItem::Compaction(session::Compaction {
            trigger: session::CompactionTrigger::PlanHandoff,
            checkpoint_id: "checkpoint".into(),
            messages: vec![wit::Message::System(wit::SystemMessage {
                content: wit::MessageContent::Text("summary".into()),
            })],
            measurement: Some(session::CompactionMeasurement {
                basis: session::CompactionBasis::AssembledRequest,
                before_tokens: 10,
                after_tokens: 4,
            }),
        }),
        session::DisplayItem::BranchSummary("left a branch".into()),
        session::DisplayItem::PluginSnapshot(session::PluginSnapshot {
            plugin_id: "example".into(),
            title: "Status".into(),
            revision: 1,
            lines: vec![vec![session::SnapshotSpan {
                text: "ok".into(),
                tone: session::SnapshotTone::Success,
                emphasis: session::SnapshotEmphasis::Bold,
                italic: false,
                underline: true,
                link: None,
            }]],
            fallback: "ok".into(),
        }),
    ];
    for item in items {
        let entry = session::DisplayEntry {
            id: "entry".into(),
            at: "2026-12-09T13:52:03.681Z".into(),
            item,
            answer: None,
        };
        let host = serde_json::to_vec(&entry).unwrap();
        let sdk: mimir_plugin_sdk::raw::session_control::DisplayEntry =
            serde_json::from_slice(&host).unwrap();
        assert_eq!(host, serde_json::to_vec(&sdk).unwrap());
    }
}
