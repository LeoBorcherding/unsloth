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
