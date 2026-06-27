use super::*;
use cersei_types::{PlanDeliveryStage, PlanTab, ToolResultContent};

fn tool_part(part: &TurnPart) -> &ToolCall {
    match part {
        TurnPart::Tool(tool) => tool,
        TurnPart::Text(_)
        | TurnPart::Thinking(_)
        | TurnPart::PlanReady(_)
        | TurnPart::WorkDuration(_)
        | TurnPart::Bash(_)
        | TurnPart::Compaction(_)
        | TurnPart::BranchSummary(_) => {
            panic!("expected tool part");
        }
    }
}

fn submitted_plan(name: &str) -> PlanProposal {
    PlanProposal {
        name: name.to_string(),
        tabs: vec![
            PlanTab {
                title: "Requirements".to_string(),
                body: "Show the restored plan preview.".to_string(),
            },
            PlanTab {
                title: "Testing".to_string(),
                body: "Reload the transcript.".to_string(),
            },
        ],
        delivery_steps: vec![PlanDeliveryStage {
            title: "Replay preview".to_string(),
            body: "Project structured history into the inline preview.".to_string(),
        }],
    }
}

fn submitted_plan_details(name: &str) -> Value {
    let plan = submitted_plan(name);
    let proposal_tabs = plan.tabs.len();
    let delivery_stages = plan.delivery_steps.len();
    serde_json::json!({
        "tool": SUBMIT_PLAN,
        "plan": plan,
        "proposal_tabs": proposal_tabs,
        "delivery_stages": delivery_stages
    })
}

#[test]
fn turns_from_messages_pairs_tool_result_to_original_tool_call() {
    let turns = turns_from_messages(&[
        Message::assistant_blocks(vec![
            ContentBlock::Text {
                text: "before".to_string(),
            },
            ContentBlock::ToolCall {
                id: "tool-1".to_string(),
                name: "bash".to_string(),
                arguments: serde_json::json!({ "command": "echo ok" }),
                provider_data: serde_json::Value::Null,
            },
            ContentBlock::Text {
                text: "after".to_string(),
            },
        ]),
        Message::tool_result("tool-1", "bash", "ok", false),
    ]);

    assert_eq!(turns.len(), 1);
    assert_eq!(turns[0].parts.len(), 3);
    assert!(matches!(turns[0].parts[0], TurnPart::Text(_)));
    let tool = tool_part(&turns[0].parts[1]);
    assert_eq!(tool.input.summary, "echo ok");
    assert_eq!(tool.status, ToolStatus::Done);
    assert_eq!(tool.output_full(), Some("ok"));
    assert!(matches!(turns[0].parts[2], TurnPart::Text(_)));
}

#[test]
fn turns_from_messages_keeps_signed_hidden_thinking_as_group_boundary() {
    let turns = turns_from_messages(&[Message::assistant_blocks(vec![
        ContentBlock::ToolCall {
            id: "read-1".to_string(),
            name: cersei_tools::tool_names::READ_FILE.to_string(),
            arguments: serde_json::json!({ "paths": ["src/a.rs"] }),
            provider_data: serde_json::Value::Null,
        },
        ContentBlock::Thinking {
            thinking: String::new(),
            signature: serde_json::json!({
                "type": "reasoning",
                "id": "rs_1",
                "encrypted_content": "encrypted"
            })
            .to_string(),
        },
        ContentBlock::ToolCall {
            id: "read-2".to_string(),
            name: cersei_tools::tool_names::READ_FILE.to_string(),
            arguments: serde_json::json!({ "paths": ["src/b.rs"] }),
            provider_data: serde_json::Value::Null,
        },
    ])]);

    assert_eq!(turns.len(), 1);
    assert_eq!(turns[0].parts.len(), 3);
    assert!(matches!(turns[0].parts[0], TurnPart::Tool(_)));
    assert!(matches!(turns[0].parts[1], TurnPart::Thinking(ref text) if text.is_empty()));
    assert!(matches!(turns[0].parts[2], TurnPart::Tool(_)));
}

#[test]
fn turns_from_messages_uses_compact_tool_content_when_artifact_is_missing() {
    let turns = turns_from_messages(&[
        Message::assistant_blocks(vec![ContentBlock::ToolCall {
            id: "tool-1".to_string(),
            name: cersei_tools::tool_names::BASH.to_string(),
            arguments: serde_json::json!({ "command": "printf lots" }),
            provider_data: serde_json::Value::Null,
        }]),
        Message::tool_result_with_details(
            "tool-1",
            cersei_tools::tool_names::BASH,
            ToolResultContent::Text("compact summary\nartifact path is stale".to_string()),
            false,
            serde_json::json!({
                "raw_output_artifact": {
                    "path": "artifacts/tool-output/ab/missing.txt",
                    "sha256": "missing",
                    "bytes": 999,
                    "strategy": "llm-summary"
                }
            }),
        ),
    ]);

    let tool = tool_part(&turns[0].parts[0]);

    assert_eq!(
        tool.output_full(),
        Some("compact summary\nartifact path is stale")
    );
    assert_eq!(tool.status, ToolStatus::Done);
}

#[test]
fn turns_from_messages_restores_persisted_tool_metadata() {
    let presentation = ToolPresentation::new(ToolDisplayKind::FilePathSearch)
        .with_summary("Listed Rust source files");
    let profile = ToolOutputProfile::Retrieval(cersei_tools::RetrievalProfile {
        subject: "glob=\"*.rs\"; path=\"src\"".to_string(),
        total: Some(2),
        shown: Some(1),
        anchors: vec![cersei_tools::RetrievalAnchor {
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
            "source_spans": [],
            "anchors_available": false
        }
    });
    presentation.write_to_details(&mut details);
    profile.write_to_details(&mut details);

    let turns = turns_from_messages(&[
        Message::assistant_blocks(vec![ContentBlock::ToolCall {
            id: "glob-1".to_string(),
            name: cersei_tools::tool_names::GLOB.to_string(),
            arguments: serde_json::json!({ "path": "src", "pattern": "*.rs" }),
            provider_data: serde_json::Value::Null,
        }]),
        Message::tool_result_with_details(
            "glob-1",
            cersei_tools::tool_names::GLOB,
            ToolResultContent::Text("src/lib.rs".to_string()),
            false,
            details,
        ),
    ]);

    let tool = tool_part(&turns[0].parts[0]);
    assert_eq!(tool.status, ToolStatus::Done);
    assert_eq!(tool.output_full(), Some("src/lib.rs"));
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
fn turns_from_messages_restores_generic_output_profile() {
    let mut details = serde_json::Value::Null;
    ToolOutputProfile::Generic.write_to_details(&mut details);

    let turns = turns_from_messages(&[
        Message::assistant_blocks(vec![ContentBlock::ToolCall {
            id: "shell-1".to_string(),
            name: cersei_tools::tool_names::BASH.to_string(),
            arguments: serde_json::json!({ "command": "echo ok" }),
            provider_data: serde_json::Value::Null,
        }]),
        Message::tool_result_with_details(
            "shell-1",
            cersei_tools::tool_names::BASH,
            ToolResultContent::Text("ok".to_string()),
            false,
            details,
        ),
    ]);

    let tool = tool_part(&turns[0].parts[0]);
    assert_eq!(tool.output_profile, Some(ToolOutputProfile::Generic));
}

#[test]
fn turns_from_messages_projects_structured_submit_plan_to_preview() {
    let turns = turns_from_messages(&[
        Message::assistant_blocks(vec![ContentBlock::ToolCall {
            id: "plan-1".to_string(),
            name: SUBMIT_PLAN.to_string(),
            arguments: serde_json::json!({ "name": "Reloaded plan" }),
            provider_data: serde_json::Value::Null,
        }]),
        Message::tool_result_with_details(
            "plan-1",
            SUBMIT_PLAN,
            ToolResultContent::Text("Plan submitted".to_string()),
            false,
            submitted_plan_details("Reloaded plan"),
        ),
    ]);

    assert_eq!(turns.len(), 1);
    assert_eq!(turns[0].parts.len(), 1);
    let TurnPart::PlanReady(preview) = &turns[0].parts[0] else {
        panic!("structured submit_plan history should render a plan preview");
    };
    assert_eq!(preview.name, "Reloaded plan");
    assert_eq!(preview.section_title, "Delivery Plan");
    assert!(preview.section_body.contains("1. Replay preview"));
}

#[test]
fn tool_input_keeps_structured_status_preview() {
    let turns = turns_from_messages(&[Message::assistant_blocks(vec![ContentBlock::ToolCall {
        id: "status-1".to_string(),
        name: cersei_tools::tool_names::UPDATE_STATUS.to_string(),
        arguments: serde_json::json!({
            "items": [
                {"step": "Inspect Python package", "status": "in_progress"}
            ]
        }),
        provider_data: serde_json::Value::Null,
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
fn tool_input_summarizes_files_array_paths() {
    let input = ToolInput::from_arguments(&serde_json::json!({
        "files": [{
            "path": "sample.txt",
            "edits": [{
                "edit_type": "replace",
                "anchor": "Anchor§old",
                "end_anchor": "Anchor§old",
                "text": "new"
            }]
        }]
    }));

    assert_eq!(input.summary, "sample.txt");
    assert_eq!(input.path.as_deref(), Some("sample.txt"));
}

#[test]
fn tool_input_summarizes_multiple_files_array_paths() {
    let input = ToolInput::from_arguments(&serde_json::json!({
        "files": [
            {"path": "a.txt", "edits": []},
            {"path": "b.txt", "edits": []}
        ]
    }));

    assert_eq!(input.summary, "2 files");
    assert!(input.path.is_none());
}

#[test]
fn tool_input_keeps_raw_command_separate_from_summary() {
    let command = "printf 'abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz'";
    let input = ToolInput::from_arguments(&serde_json::json!({ "command": command }));

    assert_eq!(input.command.as_deref(), Some(command));
    assert!(input.summary.len() < command.len());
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
            cersei_memory::SessionEntry::new_message(
                "old".to_string(),
                None,
                "2026-06-02T08:23:49.000Z".to_string(),
                Message::user("old request"),
            ),
            cersei_memory::SessionEntry::new_message(
                "kept".to_string(),
                Some("old".to_string()),
                "2026-06-02T08:23:50.000Z".to_string(),
                Message::assistant("kept answer"),
            ),
            cersei_memory::SessionEntry::new_compaction(
                "compact".to_string(),
                Some("kept".to_string()),
                "2026-06-02T08:23:51.000Z".to_string(),
                SessionCompaction {
                    summary: "latest summary".to_string(),
                    first_kept_entry_id: Some("kept".to_string()),
                    tokens_before: 120,
                    details: Some(cersei_memory::SessionCompactionDetails {
                        status: Some(ContextCompactionStatus::Succeeded),
                        messages_before: Some(3),
                        messages_after: Some(2),
                        file_ledger: Some("- Read: crates/lib.rs:1-5".to_string()),
                        ..Default::default()
                    }),
                },
            ),
        ],
        ..Default::default()
    };

    let turns = turns_from_transcript(&transcript).expect("transcript should render");

    assert_eq!(turns.len(), 2);
    assert_eq!(turns[0].role, TurnRole::Assistant);
    assert_eq!(turns[0].text_content(), "kept answer");
    assert_eq!(turns[1].role, TurnRole::System);
    let TurnPart::Compaction(outcome) = &turns[1].parts[0] else {
        panic!("last turn should be compaction");
    };
    assert_eq!(outcome.summary, "latest summary");
    assert_eq!(outcome.tokens_before, 120);
    assert_eq!(outcome.messages_after, 2);
}

#[test]
fn turns_from_transcript_renders_branch_summary_as_synthetic_part() {
    let transcript = SessionTranscript {
        entries: vec![
            cersei_memory::SessionEntry::new_message(
                "root".to_string(),
                None,
                "2026-06-02T08:23:49.000Z".to_string(),
                Message::user("root request"),
            ),
            cersei_memory::SessionEntry::new_branch_summary(
                "summary".to_string(),
                Some("root".to_string()),
                "2026-06-02T08:23:50.000Z".to_string(),
                cersei_memory::SessionBranchSummary {
                    summary: "[BRANCH_SUMMARY]\nbranch facts".to_string(),
                    source_leaf_id: "old-leaf".to_string(),
                    target_leaf_id: Some("root".to_string()),
                    message_count: 2,
                    custom_prompt: None,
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
