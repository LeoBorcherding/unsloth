use super::*;

use mimir_memory::{JsonlSessionStore, SessionAppendItem, SessionAppendParent};
use mimir_types::{ThinkingKind, ToolResultContent};

fn recorded_result(
    id: &str,
    name: &str,
    content: ToolResultContent,
    is_error: bool,
    details: serde_json::Value,
    presentation: Option<ToolPresentation>,
) -> Message {
    let mut message = Message::tool_result_with_details(id, name, content, is_error, details);
    let Message::ToolResult(result) = &mut message else {
        unreachable!()
    };
    result.invocation_id = Some(id.to_string());
    result.presentation = presentation;
    message
}

fn invocation(id: &str, start: ToolPresentation) -> mimir_types::ToolInvocation {
    mimir_types::ToolInvocation {
        id: id.to_string(),
        start,
    }
}

#[test]
fn live_output_is_exact_before_the_cap() {
    let mut output = OutputState::live();
    assert!(output.append_live(b"alpha"));
    assert!(output.append_live(" βeta".as_bytes()));

    assert_eq!(output.text().as_deref(), Some("alpha βeta"));
    assert_eq!(output.live_details(), Some((11, 0)));
}

#[test]
fn live_output_keeps_order_when_utf8_crosses_the_head_boundary() {
    let prefix = "a".repeat(32 * 1024 - 1);
    let mut output = OutputState::live();
    output.append_live(prefix.as_bytes());
    output.append_live("€".as_bytes());
    output.append_live(b"b");

    assert_eq!(
        output.text().as_deref(),
        Some(format!("{prefix}€b").as_str())
    );
    assert_eq!(output.live_details(), Some((32 * 1024 + 3, 0)));
}

#[test]
fn live_output_repeated_post_cap_appends_keep_exact_head_tail_accounting() {
    let mut output = OutputState::live();
    output.append_live("a".repeat(32 * 1024).as_bytes());
    output.append_live("b".repeat(32 * 1024).as_bytes());
    output.append_live("c".repeat(8 * 1024).as_bytes());
    output.append_live("d".repeat(8 * 1024).as_bytes());

    let text = output.text().expect("live output");
    assert!(text.starts_with(&"a".repeat(32 * 1024)));
    assert!(text.ends_with(&"d".repeat(8 * 1024)));
    assert!(text.contains("... 16384 bytes omitted ..."));
    assert_eq!(output.live_details(), Some((64 * 1024, 16 * 1024)));
}

#[test]
fn live_output_preserves_utf8_at_head_and_tail_boundaries() {
    let mut output = OutputState::live();
    output.append_live("a".repeat(32 * 1024 - 3).as_bytes());
    output.append_live("€".as_bytes());
    output.append_live("界".repeat(12 * 1024).as_bytes());

    let text = output.text().expect("live output");
    assert!(text.starts_with(&format!("{}€", "a".repeat(32 * 1024 - 3))));
    assert!(text.contains('€'));
    assert!(text.ends_with('界'));
    assert!(
        output
            .live_details()
            .is_some_and(|(retained, omitted)| retained <= 64 * 1024 && omitted > 0)
    );
}

#[test]
fn live_output_large_single_delta_has_exact_omission_count() {
    let chunk = "€".repeat(40 * 1024);
    let mut output = OutputState::live();
    output.append_live(chunk.as_bytes());

    let (retained, omitted) = output.live_details().expect("live details");
    assert_eq!(retained + omitted, chunk.len());
    assert!(retained <= 64 * 1024);
    assert!(
        output
            .text()
            .expect("live output")
            .contains("bytes omitted")
    );
}

#[test]
fn live_output_reassembles_utf8_split_across_appends() {
    let bytes = "a€界z".as_bytes();
    let mut output = OutputState::live();

    assert!(output.append_live(&bytes[..2]));
    assert_eq!(output.text().as_deref(), Some("a"));
    assert!(output.append_live(&bytes[2..5]));
    assert_eq!(output.text().as_deref(), Some("a€"));
    assert!(output.append_live(&bytes[5..]));
    assert_eq!(output.text().as_deref(), Some("a€界z"));
}

fn tool_part(part: &TurnPart) -> &ToolCall {
    match part {
        TurnPart::Tool(tool) => tool,
        TurnPart::Text(_)
        | TurnPart::Thinking(_)
        | TurnPart::Plan(_)
        | TurnPart::WorkDuration(_)
        | TurnPart::Shell(_)
        | TurnPart::Checkpoint(_)
        | TurnPart::SubagentNotice(_)
        | TurnPart::PluginSnapshot(_)
        | TurnPart::PluginNotices(_)
        | TurnPart::Keymaps
        | TurnPart::BranchSummary(_) => {
            panic!("expected tool part");
        }
    }
}

fn shell_part(part: &TurnPart) -> &ShellTranscript {
    match part {
        TurnPart::Shell(shell) => shell,
        TurnPart::Text(_)
        | TurnPart::Thinking(_)
        | TurnPart::Tool(_)
        | TurnPart::Plan(_)
        | TurnPart::WorkDuration(_)
        | TurnPart::Checkpoint(_)
        | TurnPart::SubagentNotice(_)
        | TurnPart::PluginSnapshot(_)
        | TurnPart::PluginNotices(_)
        | TurnPart::Keymaps
        | TurnPart::BranchSummary(_) => panic!("expected shell part"),
    }
}
#[test]
fn direct_shell_restore_replaces_only_its_exact_public_tool_invocation() {
    let start = |id: &str| mimir_types::ToolInvocationStart {
        tool_call_id: "reused-call-id".into(),
        tool_name: "shell".into(),
        input: serde_json::json!({"command": "same command"}),
        invocation: mimir_types::ToolInvocation {
            id: id.into(),
            start: ToolPresentation::new(ToolDisplayKind::Shell, "Run command"),
        },
    };
    let mut details = serde_json::Value::Null;
    DirectShellMessageDetails::new(
        "same command",
        false,
        Some(42),
        "public output",
        Some("manual"),
    )
    .write_to_details(&mut details);
    let turns = turns_from_messages(&[
        start("manual").message(),
        start("model").message(),
        Message::user_with_details("canonical model context", details),
    ]);
    assert_eq!(turns.len(), 2);
    assert_eq!(turns[0].parts.len(), 1);
    assert_eq!(
        tool_part(&turns[0].parts[0]).invocation_id.as_deref(),
        Some("model")
    );
    assert_eq!(shell_part(&turns[1].parts[0]).output(), "public output");
    assert_eq!(shell_part(&turns[1].parts[0]).duration_ms, Some(42));

    // A public tool event with no completed manual context must remain visible.
    let incomplete = turns_from_messages(&[start("manual").message()]);
    assert_eq!(incomplete.len(), 1);
    assert_eq!(
        tool_part(&incomplete[0].parts[0]).invocation_id.as_deref(),
        Some("manual")
    );
}

#[test]
fn direct_shell_restore_prefers_verified_artifact_then_bounded_fallback() {
    let temp = tempfile::tempdir().unwrap();
    let raw = "rich shell output";
    let digest = mimir_tools::file_context::sha256_hex(raw.as_bytes());
    let relative = format!("artifacts/tool-output/{}/{}.txt", &digest[..2], digest);
    let full = temp.path().join(&relative);
    std::fs::create_dir_all(full.parent().unwrap()).unwrap();
    std::fs::write(&full, raw).unwrap();

    let mut details = serde_json::Value::Null;
    persisted_projection(
        raw,
        "bounded shell output",
        Some(mimir_agent::RawOutputArtifact {
            path: relative,
            sha256: digest,
            bytes: u64::try_from(raw.len()).unwrap(),
            publication_id: String::new(),
        }),
    )
    .write_to_details(&mut details);
    DirectShellMessageDetails::new("cargo test", true, Some(321), "bounded shell output", None)
        .write_to_details(&mut details);
    let message = Message::user_with_details("canonical model shell context", details);

    let turns =
        turns_from_messages_with_artifact_root(std::slice::from_ref(&message), Some(temp.path()));
    let shell = shell_part(&turns[0].parts[0]);
    assert_eq!(shell.command, "cargo test");
    assert_eq!(shell.output(), "rich shell output");
    assert!(shell.is_error);
    assert_eq!(shell.duration_ms, Some(321));

    std::fs::remove_file(&full).unwrap();
    let turns =
        turns_from_messages_with_artifact_root(std::slice::from_ref(&message), Some(temp.path()));
    assert_eq!(
        shell_part(&turns[0].parts[0]).output(),
        "bounded shell output"
    );

    std::fs::write(&full, "corrupt shell output").unwrap();
    let turns = turns_from_messages_with_artifact_root(&[message], Some(temp.path()));
    assert_eq!(
        shell_part(&turns[0].parts[0]).output(),
        "bounded shell output"
    );
}

#[test]
fn direct_shell_restore_shows_unavailable_after_typed_fallbacks_fail() {
    let mut details = serde_json::json!({
        ToolOutputProjection::DETAILS_KEY: { "invalid": true }
    });
    DirectShellMessageDetails {
        command: "cargo check".to_string(),
        is_error: false,
        duration_ms: Some(42),
        bounded_output: None,
        invocation_id: None,
    }
    .write_to_details(&mut details);

    let turns = turns_from_messages(&[Message::user_with_details(
        "canonical model shell context",
        details,
    )]);
    let shell = shell_part(&turns[0].parts[0]);
    assert_eq!(shell.output(), "Shell output unavailable");
    assert_eq!(shell.command, "cargo check");
    assert!(!shell.is_error);
    assert_eq!(shell.duration_ms, Some(42));
}

#[test]
fn user_messages_with_unrelated_details_remain_plain_text() {
    let mut details = serde_json::Value::Null;
    persisted_projection("display", "model", None).write_to_details(&mut details);
    details["unrelated"] = serde_json::json!({ "command": "echo wrong" });

    let turns = turns_from_messages(&[Message::user_with_details("ordinary prompt", details)]);
    assert!(matches!(
        turns[0].parts.as_slice(),
        [TurnPart::Text(text)] if text.content() == "ordinary prompt"
    ));
}

#[test]
fn turns_from_messages_restores_structured_mcp_invocation() {
    let arguments = serde_json::json!({
        "action": "call_tool",
        "server": "ue-mcp",
        "tool": "project",
        "arguments": { "action": "get_status" }
    });
    let presentation = crate::mcp::McpTool::presentation_for_input(&arguments);
    let mut details = serde_json::json!({"duration_ms": 0});
    ToolOutputProfile::Generic.write_to_details(&mut details);
    persisted_projection("connected", "connected", None).write_to_details(&mut details);
    let turns = turns_from_messages(&[
        Message::assistant_blocks(vec![ContentBlock::ToolCall {
            raw_arguments: None,
            id: "mcp-1".to_string(),
            name: crate::mcp::TOOL_NAME.to_string(),
            arguments,
            invocation: Some(invocation("mcp-1", presentation.clone())),
            provider_data: serde_json::Value::Null,
            provider_metadata: mimir_types::ProviderMetadata::default(),
        }]),
        recorded_result(
            "mcp-1",
            crate::mcp::TOOL_NAME,
            ToolResultContent::Text("connected".to_string()),
            false,
            details,
            Some(presentation.clone()),
        ),
    ]);

    let tool = tool_part(&turns[0].parts[0]);
    assert_eq!(tool.presentation, presentation);
    assert_eq!(tool.presentation.summary.as_deref(), Some("ue-mcp.project"));
    assert!(!tool.presentation.title.contains("get_status"));
    assert_eq!(tool.presentation.display_kind, ToolDisplayKind::Mcp);
}

fn completed_goal_record() -> mimir_types::GoalRecord {
    mimir_types::GoalRecord {
        id: mimir_types::GoalId::new("goal-card"),
        revision: 4,
        objective: "Add CSV export".into(),
        phase: mimir_types::GoalPhase::Complete,
        cause: mimir_types::GoalCause::ReviewAccepted,
        reason: None,
        review_gap: None,
        work_rounds_started: 2,
        completion: Some(mimir_types::GoalCompletion {
            checklist: vec![mimir_types::GoalRequirement {
                requirement: "CSV export".into(),
                evidence: "cargo run -- export ok".into(),
            }],
            limitations: None,
            completed_at: "2026-09-28T10:05:00Z".into(),
        }),
        done_when: Vec::new(),
        max_rounds: None,
        started_at: "2026-09-28T10:00:00Z".into(),
        alternative: None,
        accepted_alternatives: Vec::new(),
    }
}

fn finish_goal_messages(is_error: bool, goal: &mimir_types::GoalRecord) -> Vec<Message> {
    let presentation = ToolPresentation::new(ToolDisplayKind::Answer, "Review goal completion");
    let mut details = serde_json::Value::Null;
    ToolOutputProfile::Generic.write_to_details(&mut details);
    persisted_projection("Accepted.", "Accepted.", None).write_to_details(&mut details);
    details["duration_ms"] = serde_json::json!(0);
    details["transcript_group_id"] = serde_json::json!("tool-round-test");
    details[mimir_tools::goal::GOAL_DETAILS_KEY] = serde_json::to_value(goal).unwrap();
    vec![
        Message::assistant_blocks(vec![ContentBlock::ToolCall {
            raw_arguments: None,
            id: "finish-1".to_string(),
            name: mimir_tools::tool_names::FINISH_GOAL.to_string(),
            arguments: serde_json::json!({"checklist": goal.completion.as_ref().map(|c| &c.checklist)}),
            invocation: Some(invocation("finish-1", presentation.clone())),
            provider_data: serde_json::Value::Null,
            provider_metadata: mimir_types::ProviderMetadata::default(),
        }]),
        recorded_result(
            "finish-1",
            mimir_tools::tool_names::FINISH_GOAL,
            ToolResultContent::Text("Accepted.".to_string()),
            is_error,
            details,
            Some(presentation),
        ),
    ]
}

#[test]
fn accepted_finish_goal_restores_as_the_goal_card() {
    let goal = completed_goal_record();
    let turns = turns_from_messages(&finish_goal_messages(false, &goal));
    let tool = tool_part(&turns[0].parts[0]);
    assert_eq!(tool.completed_goal.as_deref(), Some(&goal));

    let failed = turns_from_messages(&finish_goal_messages(true, &goal));
    assert!(tool_part(&failed[0].parts[0]).completed_goal.is_none());
    let mut active = goal.clone();
    active.phase = mimir_types::GoalPhase::Active;
    active.completion = None;
    let gap = turns_from_messages(&finish_goal_messages(false, &active));
    assert!(tool_part(&gap[0].parts[0]).completed_goal.is_none());
}

#[test]
fn turns_from_messages_restores_ask_user_response_verbatim() {
    let arguments = serde_json::json!({
        "questions": [
            {
                "id": "provider",
                "prompt": "Which provider?",
                "options": [
                    {"label": "Both", "description": "Cover both providers."},
                    {"label": "RunPod", "description": "RunPod only."}
                ]
            },
            {
                "id": "details",
                "prompt": "What should I preserve?"
            }
        ]
    });
    let response = AskUserResponse {
        answers: vec![
            mimir_tools::ask_user::AskUserAnswer {
                question_id: "provider".to_string(),
                selected_options: vec!["Both".to_string()],
                freeform_text: Some("  commas, stay,\nand trailing text  ".to_string()),
                none_of_above: false,
            },
            mimir_tools::ask_user::AskUserAnswer {
                question_id: "details".to_string(),
                selected_options: Vec::new(),
                freeform_text: Some("Keep the CLI exactly.".to_string()),
                none_of_above: false,
            },
        ],
    };
    let presentation = ToolPresentation::new(ToolDisplayKind::UserRequest, "Ask user");
    let mut details = serde_json::Value::Null;
    response.write_to_details(&mut details);
    ToolOutputProfile::Generic.write_to_details(&mut details);
    persisted_projection("User replied", "User replied", None).write_to_details(&mut details);
    details["duration_ms"] = serde_json::json!(0);
    details["transcript_group_id"] = serde_json::json!("tool-round-test");
    let turns = turns_from_messages(&[
        Message::assistant_blocks(vec![ContentBlock::ToolCall {
            raw_arguments: None,
            id: "ask-1".to_string(),
            name: mimir_tools::tool_names::ASK_USER.to_string(),
            arguments,
            invocation: Some(invocation("ask-1", presentation.clone())),
            provider_data: serde_json::Value::Null,
            provider_metadata: mimir_types::ProviderMetadata::default(),
        }]),
        recorded_result(
            "ask-1",
            mimir_tools::tool_names::ASK_USER,
            ToolResultContent::Text("User replied".to_string()),
            false,
            details,
            Some(presentation),
        ),
    ]);

    assert_eq!(turns.len(), 1);
    assert_eq!(turns[0].role, TurnRole::Assistant);
    let tool = tool_part(&turns[0].parts[0]);
    assert_eq!(tool.status, ToolStatus::Done);
    assert_eq!(tool.presentation.display_kind, ToolDisplayKind::UserRequest);
    assert_eq!(tool.input.ask_questions.len(), 2);
    assert_eq!(tool.ask_user_response.as_ref(), Some(&response));
}

#[test]
fn turns_from_messages_restores_dangling_mcp_invocation_as_interrupted() {
    let turns = turns_from_messages(&[Message::assistant_blocks(vec![ContentBlock::ToolCall {
        raw_arguments: None,
        id: "mcp-1".to_string(),
        name: crate::mcp::TOOL_NAME.to_string(),
        invocation: Some(invocation(
            "mcp-1",
            ToolPresentation::new(ToolDisplayKind::Mcp, "Call MCP tool")
                .with_summary("ue-mcp.project"),
        )),
        arguments: serde_json::json!({
            "action": "call_tool",
            "server": "ue-mcp",
            "tool": "project",
            "arguments": null
        }),
        provider_data: serde_json::Value::Null,
        provider_metadata: mimir_types::ProviderMetadata::default(),
    }])]);

    let tool = tool_part(&turns[0].parts[0]);
    assert_eq!(tool.status, ToolStatus::Interrupted);
    assert_eq!(tool.presentation.display_kind, ToolDisplayKind::Mcp);
    assert_eq!(tool.presentation.title, "Call MCP tool");
    assert_eq!(tool.presentation.summary.as_deref(), Some("ue-mcp.project"));
}

#[test]
fn mcp_authored_heading_omits_arbitrary_argument_preview() {
    let arguments = serde_json::json!({
        "action": "call_tool",
        "server": "ue-mcp",
        "tool": "editor",
        "arguments": { "script": "x".repeat(400) }
    });
    let presentation = crate::mcp::McpTool::presentation_for_input(&arguments);
    assert!(presentation.title.chars().count() <= 200);
    assert_eq!(presentation.summary.as_deref(), Some("ue-mcp.editor"));
    assert!(!presentation.title.contains(&"x".repeat(300)));
    assert_eq!(arguments["arguments"]["script"], "x".repeat(400));
}

#[test]
fn turns_from_messages_marks_unfinished_tool_calls_interrupted() {
    let turns = turns_from_messages(&[Message::assistant_blocks(vec![ContentBlock::ToolCall {
        raw_arguments: None,
        id: "read-1".to_string(),
        name: mimir_tools::tool_names::READ_FILE.to_string(),
        arguments: serde_json::json!({ "paths": ["src/lib.rs"] }),
        invocation: Some(invocation(
            "read-1",
            ToolPresentation::new(ToolDisplayKind::FileRead, "Read files: src/lib.rs"),
        )),
        provider_data: serde_json::Value::Null,
        provider_metadata: mimir_types::ProviderMetadata::default(),
    }])]);

    let tool = tool_part(&turns[0].parts[0]);
    assert_eq!(tool.status, ToolStatus::Interrupted);
    assert_eq!(
        tool.output(),
        Some("Tool interrupted before completion.".into())
    );
}

#[tokio::test]
async fn mid_round_tree_selection_restores_completed_parallel_tool_statuses() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path().canonicalize().unwrap(), "/workspace/app");
    let calls = Message::assistant_blocks(
        ["read-a", "read-b"]
            .into_iter()
            .map(|id| ContentBlock::ToolCall {
                raw_arguments: None,
                id: id.to_string(),
                name: mimir_tools::tool_names::READ_FILE.to_string(),
                arguments: serde_json::json!({ "paths": [format!("{id}.rs")] }),
                invocation: Some(invocation(
                    id,
                    ToolPresentation::new(
                        ToolDisplayKind::FileRead,
                        format!("Read files: {id}.rs"),
                    ),
                )),
                provider_data: serde_json::Value::Null,
                provider_metadata: mimir_types::ProviderMetadata::default(),
            })
            .collect(),
    );

    let result = |id: &str, text: &str, is_error: bool| {
        let mut details = serde_json::Value::Null;
        let presentation =
            ToolPresentation::new(ToolDisplayKind::FileRead, format!("Read files: {id}.rs"));
        ToolOutputProfile::Generic.write_to_details(&mut details);
        persisted_projection(text, text, None).write_to_details(&mut details);
        details["duration_ms"] = serde_json::json!(0);

        details["transcript_group_id"] = serde_json::json!("tool-round-test");
        recorded_result(
            id,
            mimir_tools::tool_names::READ_FILE,
            ToolResultContent::Text(text.to_string()),
            is_error,
            details,
            Some(presentation),
        )
    };
    let appended = memory
        .append_entries(
            "tree-status",
            SessionAppendParent::Active,
            &[
                SessionAppendItem::Message(calls),
                SessionAppendItem::Message(result("read-a", "a", false)),
                SessionAppendItem::Message(result("read-b", "b", true)),
            ],
        )
        .await
        .unwrap();
    let selection = memory
        .resolve_session_selection("tree-status", &appended.entry_ids[1])
        .await
        .unwrap();
    let projection = memory
        .project_session("tree-status", selection.target_leaf)
        .await
        .unwrap();

    let statuses = turns_from_messages(&projection.model_messages)
        .iter()
        .flat_map(|turn| &turn.parts)
        .filter_map(|part| match part {
            TurnPart::Tool(tool) => Some(tool.status),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(statuses, [ToolStatus::Done, ToolStatus::Error]);
}

#[test]
fn turns_from_messages_marks_invalid_presentation_metadata_unavailable() {
    let turns = turns_from_messages(&[
        Message::assistant_blocks(vec![ContentBlock::ToolCall {
            raw_arguments: None,
            id: "read-1".to_string(),
            name: mimir_tools::tool_names::READ_FILE.to_string(),
            arguments: serde_json::json!({ "paths": ["src/lib.rs"] }),
            invocation: Some(invocation(
                "read-1",
                ToolPresentation::new(ToolDisplayKind::FileRead, "Read files: src/lib.rs"),
            )),
            provider_data: serde_json::Value::Null,
            provider_metadata: mimir_types::ProviderMetadata::default(),
        }]),
        recorded_result(
            "read-1",
            mimir_tools::tool_names::READ_FILE,
            ToolResultContent::Text("content".to_string()),
            false,
            serde_json::json!({ "presentation": { "display_kind": 42 } }),
            None,
        ),
    ]);

    let tool = tool_part(&turns[0].parts[0]);
    assert_eq!(tool.status, ToolStatus::Error);
    assert_eq!(tool.output(), Some("content".into()));
}

#[test]
fn turns_from_messages_keeps_signed_hidden_thinking_as_group_boundary() {
    let turns = turns_from_messages(&[Message::assistant_blocks(vec![
        ContentBlock::ToolCall {
            raw_arguments: None,
            id: "read-1".to_string(),
            name: mimir_tools::tool_names::READ_FILE.to_string(),
            arguments: serde_json::json!({ "paths": ["src/a.rs"] }),
            invocation: Some(invocation(
                "read-1",
                ToolPresentation::new(ToolDisplayKind::FileRead, "Read files: src/a.rs"),
            )),
            provider_data: serde_json::Value::Null,

            provider_metadata: mimir_types::ProviderMetadata::default(),
        },
        ContentBlock::Thinking {
            thinking: String::new(),
            kind: ThinkingKind::Hidden,
            duration_ms: 1_750,

            provider_metadata: mimir_types::ProviderMetadata::default(),
            signature: serde_json::json!({
                "type": "reasoning",
                "id": "rs_1",
                "encrypted_content": "encrypted"
            })
            .to_string(),
        },
        ContentBlock::ToolCall {
            raw_arguments: None,
            id: "read-2".to_string(),
            name: mimir_tools::tool_names::READ_FILE.to_string(),
            arguments: serde_json::json!({ "paths": ["src/b.rs"] }),
            invocation: Some(invocation(
                "read-2",
                ToolPresentation::new(ToolDisplayKind::FileRead, "Read files: src/b.rs"),
            )),
            provider_data: serde_json::Value::Null,

            provider_metadata: mimir_types::ProviderMetadata::default(),
        },
    ])]);

    assert_eq!(turns.len(), 1);
    assert_eq!(turns[0].parts.len(), 3);
    assert!(matches!(turns[0].parts[0], TurnPart::Tool(_)));
    assert!(matches!(
        turns[0].parts[1],
        TurnPart::Thinking(ref thinking)
            if thinking.content.is_empty() && thinking.kind == ThinkingKind::Hidden
    ));
    assert!(matches!(turns[0].parts[2], TurnPart::Tool(_)));
}

#[test]
fn thinking_display_clock_advances_and_settles_without_losing_prelude() {
    let mut thinking = ThinkingPart::streaming(
        "late summary",
        ThinkingKind::Summary,
        Instant::now()
            .checked_sub(std::time::Duration::from_secs(10))
            .unwrap(),
    );
    assert_eq!(thinking.display_elapsed_secs(), 0);
    assert!(thinking.duration_ms() >= 10_000);
    thinking.observed_at = Instant::now().checked_sub(std::time::Duration::from_secs(3));
    assert_eq!(thinking.display_elapsed_secs(), 3);
    assert!(thinking.animation_tick() >= 180);
    assert!(thinking.duration_ms() >= 13_000);
    thinking.finish();
    let duration_ms = thinking.duration_ms();
    assert!(!thinking.is_active());
    assert!(thinking.is_stopped());
    assert_eq!(thinking.display_elapsed_secs(), 13);
    assert_eq!(thinking.animation_tick(), 0);
    thinking.settle();
    thinking.finish();
    assert_eq!(
        thinking.duration_ms(),
        duration_ms,
        "settling is idempotent"
    );
}

#[test]
fn empty_subsecond_thinking_is_hidden() {
    let signed_thinking = |duration_ms| ContentBlock::Thinking {
        thinking: String::new(),
        kind: ThinkingKind::Hidden,
        duration_ms,
        provider_metadata: mimir_types::ProviderMetadata::default(),
        signature: "encrypted".to_string(),
    };
    let turns = turns_from_messages(&[Message::assistant_blocks(vec![
        signed_thinking(999),
        ContentBlock::Text {
            text: "answer".to_string(),
            provider_metadata: mimir_types::ProviderMetadata::default(),
        },
        signed_thinking(1_000),
    ])]);

    assert_eq!(turns[0].parts.len(), 2);
    assert!(matches!(turns[0].parts[0], TurnPart::Text(_)));
    assert!(matches!(
        turns[0].parts[1],
        TurnPart::Thinking(ref thinking) if thinking.duration_ms() == 1_000
    ));
    assert!(ThinkingPart::completed(" ", ThinkingKind::Hidden, 999).is_negligible());
    assert!(!ThinkingPart::completed("brief", ThinkingKind::Hidden, 0).is_negligible());
    assert!(
        !ThinkingPart::streaming("", ThinkingKind::Hidden, std::time::Instant::now())
            .is_negligible()
    );
}

#[test]
fn turns_from_messages_preserves_summary_thinking_kind() {
    let turns = turns_from_messages(&[Message::assistant_blocks(vec![ContentBlock::Thinking {
        thinking: "**Need another lookup**\n\nNeed the second file.".to_string(),
        kind: ThinkingKind::Summary,
        duration_ms: 1_500,

        provider_metadata: mimir_types::ProviderMetadata::default(),
        signature: String::new(),
    }])]);

    assert_eq!(turns.len(), 1);
    assert!(matches!(
        turns[0].parts[0],
        TurnPart::Thinking(ref thinking)
            if thinking.content.contains("Need the second file.")
                && thinking.kind == ThinkingKind::Summary
                && thinking.duration_ms() == 1_500
    ));
}

fn persisted_projection(
    display_text: &str,
    model_text: &str,
    artifact: Option<mimir_agent::RawOutputArtifact>,
) -> mimir_agent::ToolOutputProjection {
    mimir_agent::ToolOutputProjection {
        display: mimir_agent::ToolDisplayProjection {
            text: display_text.to_string(),
            availability: if artifact.is_some() {
                mimir_agent::ToolDisplayAvailability::RawArtifactPreferred
            } else {
                mimir_agent::ToolDisplayAvailability::Persisted
            },
        },
        model_text: model_text.to_string(),
        raw_artifact: artifact,
        reductions: vec![mimir_agent::OutputReduction::new(
            mimir_agent::OutputReductionKind::GenericExcerpt,
            "hard-excerpt",
            "hard per-result safety bound",
            display_text.len(),
            model_text.len(),
            true,
        )],
        retention: mimir_agent::ToolRetentionFacts {
            shell: None,
            source_reads: Vec::new(),
            file_changes: Vec::new(),
            retrieval: None,
            failure: mimir_agent::ToolFailureFacts {
                is_error: true,
                retry_policy: "retryable".to_string(),
                critical_lines: vec!["test result: FAILED".to_string()],
            },
        },
    }
}

fn projection_messages(mut details: serde_json::Value, model_text: &str) -> Vec<Message> {
    details["duration_ms"] = serde_json::json!(0);
    details["transcript_group_id"] = serde_json::json!("tool-round-test");
    vec![
        Message::assistant_blocks(vec![ContentBlock::ToolCall {
            raw_arguments: None,
            id: "tool-1".to_string(),
            name: mimir_tools::tool_names::SHELL.to_string(),
            arguments: serde_json::json!({ "command": "cargo test" }),
            invocation: Some(invocation(
                "tool-1",
                ToolPresentation::new(ToolDisplayKind::Shell, "Run command: cargo test"),
            )),
            provider_data: serde_json::Value::Null,
            provider_metadata: mimir_types::ProviderMetadata::default(),
        }]),
        recorded_result(
            "tool-1",
            mimir_tools::tool_names::SHELL,
            ToolResultContent::Text(model_text.to_string()),
            true,
            details,
            Some(ToolPresentation::new(
                ToolDisplayKind::Shell,
                "Run command: cargo test",
            )),
        ),
    ]
}

#[test]
fn restore_prefers_verified_raw_artifact_and_falls_back_explicitly() {
    let temp = tempfile::tempdir().unwrap();
    let raw = "rich cargo failure output";
    let digest = mimir_tools::file_context::sha256_hex(raw.as_bytes());
    let relative = format!("artifacts/tool-output/{}/{}.txt", &digest[..2], digest);
    let full = temp.path().join(&relative);
    std::fs::create_dir_all(full.parent().unwrap()).unwrap();
    std::fs::write(&full, raw).unwrap();
    let artifact = mimir_agent::RawOutputArtifact {
        path: relative,
        sha256: digest,
        bytes: u64::try_from(raw.len()).unwrap(),
        publication_id: String::new(),
    };
    let mut details = serde_json::Value::Null;
    ToolOutputProfile::Generic.write_to_details(&mut details);
    persisted_projection(
        "persisted display fallback",
        "reduced model",
        Some(artifact),
    )
    .write_to_details(&mut details);

    let messages = projection_messages(details.clone(), "reduced model");
    let turns = turns_from_messages_with_artifact_root(&messages, Some(temp.path()));
    let tool = tool_part(&turns[0].parts[0]);
    assert_eq!(tool.output(), Some(raw.into()));
    assert_eq!(
        tool.restored_display_source,
        Some(mimir_agent::RestoredToolDisplaySource::RawArtifact)
    );
    assert_eq!(tool.restored_artifact_path.as_deref(), Some(full.as_path()));
    assert_eq!(tool.model_compactions.len(), 1);

    std::fs::remove_file(full).unwrap();
    let turns = turns_from_messages_with_artifact_root(&messages, Some(temp.path()));
    let tool = tool_part(&turns[0].parts[0]);
    assert_eq!(tool.output(), Some("reduced model".into()));
    assert_eq!(
        tool.restored_display_source,
        Some(mimir_agent::RestoredToolDisplaySource::ModelProjection)
    );
    assert!(tool.restored_artifact_path.is_none());
    assert_eq!(
        tool.output_projection.as_ref().unwrap().model_text,
        "reduced model"
    );
}

#[test]
fn live_tool_update_exposes_only_a_verified_raw_artifact_path() {
    let temp = tempfile::tempdir().unwrap();
    let raw = "live raw tool output";
    let digest = mimir_tools::file_context::sha256_hex(raw.as_bytes());
    let relative = format!("artifacts/tool-output/{}/{}.txt", &digest[..2], digest);
    let full = temp.path().join(&relative);
    std::fs::create_dir_all(full.parent().unwrap()).unwrap();
    std::fs::write(&full, raw).unwrap();
    let mut details = serde_json::Value::Null;
    persisted_projection(
        raw,
        "reduced model output",
        Some(mimir_agent::RawOutputArtifact {
            path: relative,
            sha256: digest,
            bytes: u64::try_from(raw.len()).unwrap(),
            publication_id: String::new(),
        }),
    )
    .write_to_details(&mut details);

    let restored = ToolOutputProjection::from_details(&details, "reduced model output")
        .unwrap()
        .restored_display_text(Some(temp.path()));
    assert_eq!(restored.artifact_path.as_deref(), Some(full.as_path()));

    std::fs::write(&full, "corrupt").unwrap();
    let restored = ToolOutputProjection::from_details(&details, "reduced model output")
        .unwrap()
        .restored_display_text(Some(temp.path()));
    assert!(restored.artifact_path.is_none());
}

#[test]
fn restore_falls_back_to_persisted_model_when_display_projection_is_empty() {
    let mut details = serde_json::Value::Null;
    ToolOutputProfile::Generic.write_to_details(&mut details);
    persisted_projection("", "reduced model", None).write_to_details(&mut details);

    let turns = turns_from_messages_with_artifact_root(
        &projection_messages(details, "reduced model"),
        None,
    );
    let tool = tool_part(&turns[0].parts[0]);
    assert_eq!(tool.output(), Some("reduced model".into()));
    assert_eq!(
        tool.restored_display_source,
        Some(mimir_agent::RestoredToolDisplaySource::ModelProjection)
    );
}

#[test]
fn turns_from_messages_restores_persisted_tool_metadata() {
    let presentation = ToolPresentation::new(ToolDisplayKind::FilePathSearch, "Find Rust files")
        .with_summary("Listed Rust source files");
    let profile = ToolOutputProfile::Retrieval(mimir_tools::RetrievalProfile {
        subject: "glob=\"*.rs\"; path=\"src\"".to_string(),
        total: Some(2),
        shown: Some(1),
        anchors: vec![mimir_tools::RetrievalAnchor {
            label: Some("src/lib.rs".to_string()),
            read_path: Some("src/lib.rs".to_string()),
            start_line: None,
            end_line: None,
        }],
    });
    let mut details = serde_json::json!({
        "duration_ms": 37,
        "transcript_group_id": "tool-round-12",
        "context_visibility": {
            "state": "hidden",
            "source_spans": []
        }
    });
    profile.write_to_details(&mut details);
    persisted_projection("src/lib.rs", "src/lib.rs", None).write_to_details(&mut details);

    let turns = turns_from_messages(&[
        Message::assistant_blocks(vec![ContentBlock::ToolCall {
            raw_arguments: None,
            id: "glob-1".to_string(),
            name: mimir_tools::tool_names::GLOB.to_string(),
            arguments: serde_json::json!({ "path": "src", "pattern": "*.rs" }),
            invocation: Some(invocation("glob-1", presentation.clone())),
            provider_data: serde_json::Value::Null,

            provider_metadata: mimir_types::ProviderMetadata::default(),
        }]),
        recorded_result(
            "glob-1",
            mimir_tools::tool_names::GLOB,
            ToolResultContent::Text("src/lib.rs".to_string()),
            false,
            details,
            Some(presentation.clone()),
        ),
    ]);

    let tool = tool_part(&turns[0].parts[0]);
    assert_eq!(tool.status, ToolStatus::Done);
    assert_eq!(tool.output(), Some("src/lib.rs".into()));
    assert_eq!(tool.presentation, presentation);
    assert_eq!(tool.output_profile.as_ref(), Some(&profile));
    assert_eq!(tool.duration_ms, Some(37));
    assert_eq!(tool.transcript_group_id.as_deref(), Some("tool-round-12"));
    assert_eq!(
        tool.context_visibility
            .as_ref()
            .map(|visibility| visibility.state),
        Some(ToolContextVisibilityState::Hidden)
    );
}

#[test]
fn tool_input_keeps_structured_status_preview() {
    let turns = turns_from_messages(&[Message::assistant_blocks(vec![ContentBlock::ToolCall {
        raw_arguments: None,
        id: "status-1".to_string(),
        name: mimir_tools::tool_names::UPDATE_STATUS.to_string(),
        invocation: Some(invocation(
            "status-1",
            ToolPresentation::new(ToolDisplayKind::Status, "Update status"),
        )),
        arguments: serde_json::json!({
            "items": [
                {"step": "Inspect Python package", "active_form": "Inspecting the Python package", "status": "in_progress", "blocked_by": []}
            ]
        }),
        provider_data: serde_json::Value::Null,

        provider_metadata: mimir_types::ProviderMetadata::default(),
    }])]);

    let tool = tool_part(&turns[0].parts[0]);
    let items = tool
        .input
        .status_items
        .as_ref()
        .expect("status input should be parsed");
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].step, "Inspect Python package");
}

#[test]
fn user_messages_replay_verbatim() {
    let turns = turns_from_messages(&[Message::user(
        "tell me about this\n\n[system hint: old polluted analysis guidance]",
    )]);

    assert_eq!(
        turns[0].text_content(),
        "tell me about this\n\n[system hint: old polluted analysis guidance]"
    );
}

#[test]
fn turns_from_transcript_renders_projected_compaction_entry() {
    let transcript = SessionTranscript {
        entries: vec![
            mimir_memory::SessionEntry::new_message(
                "old".to_string(),
                None,
                "2026-06-02T08:23:49.000Z".to_string(),
                Message::user("old request"),
            ),
            mimir_memory::SessionEntry::new_message(
                "kept".to_string(),
                Some("old".to_string()),
                "2026-06-02T08:23:50.000Z".to_string(),
                Message::assistant("kept answer"),
            ),
            mimir_memory::SessionEntry::new_compaction(
                "compact".to_string(),
                Some("kept".to_string()),
                "2026-06-02T08:23:51.000Z".to_string(),
                mimir_memory::SessionCompaction {
                    trigger: mimir_memory::SessionCompactionTrigger::Automatic,
                    source_revision: mimir_memory::SessionRevision::new(
                        1,
                        mimir_memory::SessionRevisionLeaf::entry("kept"),
                    ),
                    source_boundary: "run-1".to_string(),
                    usage: mimir_types::Usage::default(),
                    messages: vec![Message::user("History processor:\nlatest summary")],
                },
            ),
        ],
        ..Default::default()
    };

    let turns = turns_from_transcript(&transcript).expect("transcript should render");

    assert_eq!(turns.len(), 3);
    assert_eq!(turns[0].role, TurnRole::User);
    assert_eq!(turns[0].text_content(), "old request");
    assert_eq!(turns[1].role, TurnRole::Assistant);
    assert_eq!(turns[1].text_content(), "kept answer");
    assert!(
        matches!(turns[2].parts.as_slice(), [TurnPart::Checkpoint(notice)]
        if notice.checkpoint_id.as_deref() == Some("compact")
            && notice.phase == mimir_agent::HistoryCheckpointPhase::Applied
            && notice.messages[0].display_text() == "History processor:\nlatest summary")
    );
}

#[test]
fn turns_from_transcript_renders_branch_summary_as_synthetic_part() {
    let transcript = SessionTranscript {
        entries: vec![
            mimir_memory::SessionEntry::new_message(
                "root".to_string(),
                None,
                "2026-06-02T08:23:49.000Z".to_string(),
                Message::user("root request"),
            ),
            mimir_memory::SessionEntry::new_branch_summary(
                "summary".to_string(),
                Some("root".to_string()),
                "2026-06-02T08:23:50.000Z".to_string(),
                mimir_memory::SessionBranchSummary {
                    summary: "[BRANCH_SUMMARY]\nbranch facts".to_string(),
                    source_leaf_id: "old-leaf".to_string(),
                    target_leaf_id: Some("root".to_string()),
                    message_count: 2,
                    custom_prompt: None,
                    usage: mimir_types::Usage::default(),
                },
            ),
        ],
        ..Default::default()
    };

    let turns = turns_from_transcript_target(
        &transcript,
        &SessionLeafTarget::Entry("summary".to_string()),
    )
    .expect("transcript should render");

    assert_eq!(turns.len(), 2);
    assert_eq!(turns[0].role, TurnRole::User);
    assert_eq!(turns[0].text_content(), "root request");
    assert_eq!(turns[1].role, TurnRole::System);
    let TurnPart::BranchSummary(summary) = &turns[1].parts[0] else {
        panic!("branch summary should render as synthetic context");
    };
    assert_eq!(summary, "[BRANCH_SUMMARY]\nbranch facts");
    assert!(turns[1].text_content().is_empty());
}

#[test]
fn typed_completion_updates_the_existing_background_launch() {
    let mut launch = mimir_types::SubagentRunPresentation::new(
        "agent-42",
        "explore",
        "Trace auth callers",
        mimir_types::SubagentRunStatus::Running,
    );
    launch.background = true;
    let mut launch_details = serde_json::Value::Null;
    let launch_presentation =
        ToolPresentation::new(ToolDisplayKind::Agent, "Trace auth callers").with_subagent(launch);
    ToolOutputProfile::Generic.write_to_details(&mut launch_details);
    persisted_projection(
        "Subagent started in background.",
        "Subagent started in background.",
        None,
    )
    .write_to_details(&mut launch_details);
    launch_details["duration_ms"] = serde_json::json!(0);
    launch_details["transcript_group_id"] = serde_json::json!("tool-round-test");

    let mut completed = mimir_types::SubagentRunPresentation::new(
        "agent-42",
        "explore",
        "Trace auth callers",
        mimir_types::SubagentRunStatus::Completed,
    );
    completed.background = true;
    completed.turns = 7;
    completed.timeout_ms = Some(30_000);
    completed.remaining_ms = Some(12_000);
    completed.phase = "validate".to_string();
    completed.tool_uses = 4;
    completed.tokens = 2_048;
    let completion = mimir_types::PromptCommandSubagentCompletion::from_run(
        completed.clone(),
        "Found the call graph",
    );

    let turns = turns_from_display_items(
        "session-a",
        &[
            SessionDisplayItem::Message(Message::assistant_blocks(vec![ContentBlock::ToolCall {
                raw_arguments: None,
                id: "launch-call".to_string(),
                name: "agent".to_string(),
                invocation: Some(invocation("launch-call", launch_presentation.clone())),
                arguments: serde_json::json!({
                    "agent": "explore",
                    "brief": {"objective": "Trace auth"},
                    "description": "Trace auth callers",
                    "run_in_background": true
                }),
                provider_data: serde_json::Value::Null,
                provider_metadata: mimir_types::ProviderMetadata::default(),
            }])),
            SessionDisplayItem::Message(recorded_result(
                "launch-call",
                "agent",
                ToolResultContent::Text("Subagent started in background.".to_string()),
                false,
                launch_details,
                Some(launch_presentation),
            )),
            SessionDisplayItem::SubagentCompletions(vec![completion]),
        ],
    );

    assert_eq!(
        turns.len(),
        2,
        "delivery should appear after the launch row"
    );
    let launch_tool = tool_part(&turns[0].parts[0]);
    assert_eq!(launch_tool.status, ToolStatus::Done);
    assert_eq!(launch_tool.presentation.subagent.as_ref(), Some(&completed));
    assert_eq!(
        launch_tool.output(),
        Some("Subagent started in background.".into())
    );
    assert!(
        matches!(&turns[1].parts[0], TurnPart::SubagentNotice(SubagentNotice::Completion { completion, delivered: true, .. }) if completion.result_preview == "Found the call graph")
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
fn restored_continuation_completion_updates_the_latest_attempt() {
    fn details(run: &mimir_types::SubagentRunPresentation) -> serde_json::Value {
        let mut details = serde_json::Value::Null;
        let output = if run.status == mimir_types::SubagentRunStatus::Completed {
            "completed"
        } else {
            "running"
        };
        ToolOutputProfile::Generic.write_to_details(&mut details);
        persisted_projection(output, output, None).write_to_details(&mut details);
        details["duration_ms"] = serde_json::json!(0);
        details["transcript_group_id"] = serde_json::json!("round");
        details
    }

    let mut initial = mimir_types::SubagentRunPresentation::new(
        "agent-42",
        "explore",
        "Trace auth callers",
        mimir_types::SubagentRunStatus::Completed,
    );
    initial.attempt = Some(1);
    initial.background = true;

    let initial_completion =
        mimir_types::PromptCommandSubagentCompletion::from_run(initial.clone(), "Initial result");
    let mut continued = mimir_types::SubagentRunPresentation::new(
        "agent-42",
        "explore",
        "Verify restore path",
        mimir_types::SubagentRunStatus::Running,
    );
    continued.attempt = Some(2);
    continued.background = true;
    continued.continued = true;
    let mut completed = continued.clone();
    completed.status = mimir_types::SubagentRunStatus::Completed;
    let completion = mimir_types::PromptCommandSubagentCompletion::from_run(
        completed.clone(),
        "Restore path verified",
    );

    let turns = turns_from_display_items(
        "session-a",
        &[
            SessionDisplayItem::Message(Message::assistant_blocks(vec![ContentBlock::ToolCall {
                raw_arguments: None,
                id: "launch-call".to_string(),
                name: "agent".to_string(),
                invocation: Some(invocation(
                    "launch-call",
                    ToolPresentation::new(ToolDisplayKind::Agent, "Trace auth callers")
                        .with_subagent(initial.clone()),
                )),
                arguments: serde_json::json!({
                    "operation": {"kind": "launch", "agent": "explore"},
                    "brief": {"objective": "Trace auth"},
                    "description": "Trace auth callers",
                    "run_in_background": true
                }),
                provider_data: serde_json::Value::Null,
                provider_metadata: mimir_types::ProviderMetadata::default(),
            }])),
            SessionDisplayItem::Message(recorded_result(
                "launch-call",
                "agent",
                ToolResultContent::Text("completed".to_string()),
                false,
                details(&initial),
                Some(
                    ToolPresentation::new(ToolDisplayKind::Agent, "Trace auth callers")
                        .with_subagent(initial.clone()),
                ),
            )),
            SessionDisplayItem::SubagentCompletions(vec![initial_completion.clone()]),
            SessionDisplayItem::Message(Message::assistant_blocks(vec![ContentBlock::ToolCall {
                raw_arguments: None,
                id: "continue-call".to_string(),
                name: "agent".to_string(),
                invocation: Some(invocation(
                    "continue-call",
                    ToolPresentation::new(ToolDisplayKind::Agent, "Verify restore path")
                        .with_subagent(continued.clone()),
                )),
                arguments: serde_json::json!({
                    "operation": {"kind": "continue", "handle": "agent-42"},
                    "brief": {"objective": "Verify restore"},
                    "description": "Verify restore path",
                    "run_in_background": true
                }),
                provider_data: serde_json::Value::Null,
                provider_metadata: mimir_types::ProviderMetadata::default(),
            }])),
            SessionDisplayItem::Message(recorded_result(
                "continue-call",
                "agent",
                ToolResultContent::Text("running".to_string()),
                false,
                details(&continued),
                Some(
                    ToolPresentation::new(ToolDisplayKind::Agent, "Verify restore path")
                        .with_subagent(continued.clone()),
                ),
            )),
            SessionDisplayItem::SubagentCompletions(vec![initial_completion]),
            SessionDisplayItem::SubagentCompletions(vec![completion]),
            SessionDisplayItem::Message(Message::assistant_blocks(vec![ContentBlock::ToolCall {
                raw_arguments: None,
                id: "get-result".to_string(),
                name: "get_subagent_result".to_string(),
                arguments: serde_json::json!({"agent_id": "agent-42"}),
                invocation: Some(invocation(
                    "get-result",
                    ToolPresentation::new(ToolDisplayKind::Agent, "Check agent result")
                        .with_subagent(completed.clone()),
                )),
                provider_data: serde_json::Value::Null,
                provider_metadata: mimir_types::ProviderMetadata::default(),
            }])),
            SessionDisplayItem::Message(recorded_result(
                "get-result",
                "get_subagent_result",
                ToolResultContent::Text("completed".into()),
                false,
                details(&completed),
                Some(
                    ToolPresentation::new(ToolDisplayKind::Agent, "Check agent result")
                        .with_subagent(completed.clone()),
                ),
            )),
        ],
    );

    let fresh = turns
        .iter()
        .flat_map(|turn| turn.parts.iter())
        .filter_map(|part| match part {
            TurnPart::Tool(tool) => Some(tool),
            _ => None,
        })
        .find(|tool| {
            matches!(
                tool.input.subagent,
                Some(SubagentToolInput::Launch { handle: None, .. })
            )
        })
        .expect("fresh launch should be restored");
    let continuation = turns
        .iter()
        .flat_map(|turn| turn.parts.iter())
        .filter_map(|part| match part {
            TurnPart::Tool(tool) => Some(tool),
            _ => None,
        })
        .find(|tool| {
            matches!(
                tool.input.subagent,
                Some(SubagentToolInput::Launch {
                    handle: Some(_),
                    ..
                })
            )
        })
        .expect("continuation call should be restored");

    assert_eq!(fresh.presentation.subagent.as_ref(), Some(&initial));
    assert_eq!(fresh.output(), Some("completed".into()));
    assert_eq!(
        continuation.presentation.subagent.as_ref(),
        Some(&completed),
        "completion should remain on the latest continuation row"
    );
    assert_eq!(continuation.output(), Some("running".into()));
    assert!(turns.iter().flat_map(|turn| &turn.parts).any(|part| matches!(part,
        TurnPart::SubagentNotice(SubagentNotice::Completion { completion, delivered: true, .. })
        if completion.run.attempt == Some(2) && completion.result_preview == "completed" && completion.result_truncated
    )));
    assert!(
        turns
            .iter()
            .flat_map(|turn| &turn.parts)
            .any(|part| matches!(part,
                TurnPart::Tool(tool) if tool.id == "get-result" && tool.subagent_folded
            ))
    );
    assert_eq!(
        turns
            .iter()
            .flat_map(|turn| &turn.parts)
            .filter(|part| matches!(
                part,
                TurnPart::SubagentNotice(SubagentNotice::Completion { .. })
            ))
            .count(),
        2
    );
}

#[test]
fn restored_completion_does_not_attach_to_unidentified_launches() {
    let mut continued = mimir_types::SubagentRunPresentation::new(
        "agent-42",
        "explore",
        "Verify restore path",
        mimir_types::SubagentRunStatus::Running,
    );
    continued.continued = true;
    let exact = ToolCall::running(
        "continue-call",
        "agent",
        &serde_json::json!({
            "operation": {"kind": "continue", "handle": "agent-42"},
            "brief": {"objective": "Verify restore"},
            "description": "Verify restore path",
            "run_in_background": true
        }),
        ToolPresentation::new(ToolDisplayKind::Agent, "Verify restore path")
            .with_subagent(continued.clone()),
    );
    let legacy = ToolCall::running(
        "legacy-call",
        "agent",
        &serde_json::json!({
            "operation": {"kind": "launch", "agent": "explore"},
            "brief": {"objective": "Unrelated legacy work"},
            "description": "Unrelated legacy work",
            "run_in_background": true
        }),
        ToolPresentation::new(ToolDisplayKind::Agent, "Unidentified work"),
    );
    let mut turns = vec![
        Turn {
            role: TurnRole::Assistant,
            parts: vec![TurnPart::Tool(exact)],
        },
        Turn {
            role: TurnRole::Assistant,
            parts: vec![TurnPart::Tool(legacy)],
        },
    ];
    let mut completed = continued;
    completed.status = mimir_types::SubagentRunStatus::Completed;
    let completion = mimir_types::PromptCommandSubagentCompletion::from_run(
        completed.clone(),
        "Restore path verified",
    );

    update_restored_subagent(&mut turns, &completion.run);

    let exact = tool_part(&turns[0].parts[0]);
    assert_eq!(exact.presentation.subagent.as_ref(), Some(&completed));
    assert_eq!(exact.output(), None);
    let legacy = tool_part(&turns[1].parts[0]);
    assert!(legacy.presentation.subagent.is_none());
    assert!(legacy.output().is_none());
}

#[test]
fn readable_plan_lifecycle_adds_no_transcript_row() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let plan_root = tempdir.path().join(".mimir").join("plans");
    std::fs::create_dir_all(&plan_root).expect("plan root should be created");
    let path = plan_root.join("plan.md");
    std::fs::write(
        &path,
        "---\nsessionId: session-a\n---\n\n# Requirements\nShip the feature.\n# Delivery Plan\n1. Ship it\n   Implement and verify.\n",
    )
    .expect("plan should be written");
    let lifecycle = SessionPlanLifecycle {
        artifact: mimir_types::PlanArtifactIdentity::new("plan", "plan", "Ship plan"),

        status: PlanLifecycleStatus::ReviewPending,
        fingerprint: String::new(),
        markdown: None,
    };

    let turns = turns_from_display_items_with_artifact_root(
        "session-a",
        &[mimir_memory::SessionDisplayEntry {
            entry_id: "plan-ready".into(),
            at: String::new(),
            item: SessionDisplayItem::PlanLifecycle(lifecycle),
        }],
        None,
        Some(&plan_root),
    );

    // The plan renders from the answer that proposed it; a readable artifact
    // adds no transcript row.
    assert!(turns.is_empty());
}

#[test]
fn plan_lifecycle_renders_missing_artifact_error() {
    let lifecycle = SessionPlanLifecycle {
        artifact: mimir_types::PlanArtifactIdentity::new("missing", "missing", "Missing plan"),

        status: PlanLifecycleStatus::ReviewPending,
        fingerprint: String::new(),
        markdown: None,
    };

    let turns = turns_from_display_items_with_artifact_root(
        "session-a",
        &[mimir_memory::SessionDisplayEntry {
            entry_id: "plan-missing".into(),
            at: String::new(),
            item: SessionDisplayItem::PlanLifecycle(lifecycle),
        }],
        None,
        Some(std::path::Path::new("/missing")),
    );

    assert_eq!(turns.len(), 1);
    assert_eq!(turns[0].role, TurnRole::System);
    assert_eq!(
        turns[0].text_content(),
        "Plan unavailable · Missing plan · /missing/missing.md · file is missing"
    );
}

#[test]
fn plan_lifecycle_renders_corrupt_artifact_error() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let plan_root = tempdir.path().join(".mimir").join("plans");
    std::fs::create_dir_all(&plan_root).expect("plan root should be created");
    let path = plan_root.join("plan.md");
    for (markdown, reason) in [
        (
            "---\nsessionId: session-a\nstatus: review_pending\n---\n\n# Plan\nOld",
            "invalid session identity metadata",
        ),
        (
            "---\nsessionId: session-a\n---\n## Summary\n---",
            "invalid body",
        ),
    ] {
        std::fs::write(&path, markdown).expect("corrupt plan should be written");
        let lifecycle = SessionPlanLifecycle {
            artifact: mimir_types::PlanArtifactIdentity::new("durable-id", "plan", "Old plan"),
            status: PlanLifecycleStatus::ReviewPending,
            fingerprint: String::new(),
            markdown: None,
        };
        let turns = turns_from_display_items_with_artifact_root(
            "session-a",
            &[mimir_memory::SessionDisplayEntry {
                entry_id: "plan-corrupt".into(),
                at: String::new(),
                item: SessionDisplayItem::PlanLifecycle(lifecycle),
            }],
            None,
            Some(&plan_root),
        );
        assert_eq!(turns.len(), 1);
        assert_eq!(turns[0].role, TurnRole::System);
        let diagnostic = turns[0].text_content();
        assert!(diagnostic.starts_with("Plan unavailable · Old plan · plan artifact"));
        assert!(diagnostic.contains(path.to_str().unwrap()));
        assert!(diagnostic.contains(reason));
        assert!(
            turns[0]
                .parts
                .iter()
                .all(|part| !matches!(part, TurnPart::Plan(_)))
        );
    }
}

#[test]
fn plugin_snapshot_replays_at_its_original_turn_and_part_anchor() {
    let items = vec![
        mimir_memory::SessionDisplayEntry {
            entry_id: "user".into(),
            at: String::new(),
            item: SessionDisplayItem::Message(Message::user("request")),
        },
        mimir_memory::SessionDisplayEntry {
            entry_id: "assistant".into(),
            at: String::new(),
            item: SessionDisplayItem::Message(Message::assistant("before dashboard")),
        },
        mimir_memory::SessionDisplayEntry {
            entry_id: "later".into(),
            at: String::new(),
            item: SessionDisplayItem::Message(Message::user("after dashboard")),
        },
        mimir_memory::SessionDisplayEntry {
            entry_id: "saved".into(),
            at: String::new(),
            item: SessionDisplayItem::PluginSnapshot(mimir_memory::PluginDisplaySnapshot {
                plugin_id: "usage.plugin".into(),
                title: "Usage".into(),
                revision: 7,
                anchor: mimir_memory::PluginSnapshotAnchor {
                    turn: 1,
                    part: 1,
                    sequence: 0,
                },
                lines: Vec::new(),
                fallback: "frozen usage".into(),
            }),
        },
    ];

    let turns = turns_from_display_items_with_artifact_root("session", &items, None, None);
    assert_eq!(turns.len(), 3);
    assert!(matches!(turns[1].parts[0], TurnPart::Text(_)));
    assert!(matches!(turns[1].parts[1], TurnPart::PluginSnapshot(_)));
    assert_eq!(turns[2].text_content(), "after dashboard");
}

#[test]
fn a_plan_cut_by_the_output_limit_reopens_as_one_card() {
    let turns = turns_from_messages(&[
        Message::user("plan it"),
        Message::assistant("Plan below.\n<proposed_plan>\n# Ship\n## Delivery Plan\n### 1. Bu"),
        Message::user_blocks(vec![ContentBlock::ModelContext {
            text: "<runtime_context reset=\"false\">\n</runtime_context>".to_string(),
        }]),
        Message::assistant("ild\nDo it.\n</proposed_plan>\nDone."),
    ]);

    assert_eq!(turns.len(), 2, "{turns:#?}");
    let cards = turns[1]
        .parts
        .iter()
        .filter_map(|part| match part {
            TurnPart::Plan(card) => Some(card),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(cards.len(), 1);
    assert!(cards[0].complete);
    assert!(cards[0].markdown.contains("### 1. Build\nDo it."));
    assert!(!turns[1].text_content().contains("</proposed_plan>"));
}
