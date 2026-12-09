use super::*;
use crate::session_tree::validate::validate_canonical_transcript;
use mimir_types::{
    ExecutionBudgetSource, ExecutionTerminalCause, Message, MessageContent, MessageMetadata,
    PlanArtifactIdentity, PromptCommandSubagentCompletion, PromptIntent, Role, SessionMode,
    SubagentRunStatus, TaskIntent, Usage,
};

#[allow(dead_code)]
#[derive(Debug, serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct BaselineSessionEntryWire {
    id: String,
    parent_id: Option<String>,
    timestamp: String,
    #[serde(rename = "type")]
    kind: serde_json::Value,
    payload: serde_json::Value,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct BaselineSessionEntryEnvelope<'a> {
    id: &'a str,
    parent_id: Option<&'a str>,
    timestamp: &'a str,
    #[serde(rename = "type")]
    kind: &'a serde_json::Value,
    payload: &'a serde_json::Value,
}

fn baseline_session_entry_json(
    id: &str,
    parent_id: Option<&str>,
    timestamp: &str,
    payload: &SessionEntryPayload,
) -> String {
    let tagged = serde_json::to_value(payload).unwrap();
    serde_json::to_string(&BaselineSessionEntryEnvelope {
        id,
        parent_id,
        timestamp,
        kind: &tagged["type"],
        payload: &tagged["payload"],
    })
    .unwrap()
}

fn tool_payload_fixtures() -> Vec<SessionEntryPayload> {
    let start = mimir_types::ToolInvocationStart {
        tool_call_id: "call-1".into(),
        tool_name: "shell".into(),
        input: serde_json::json!({"zeta": 1, "alpha": {"z": 2, "a": 3}}),
        invocation: mimir_types::ToolInvocation {
            id: "invocation-1".into(),
            start: mimir_types::ToolPresentation::new(
                mimir_types::ToolDisplayKind::Generic,
                "Run shell",
            ),
        },
    };
    let result = mimir_types::ToolResultMessage {
        tool_call_id: "call-1".into(),
        tool_name: "shell".into(),
        invocation_id: Some("invocation-1".into()),
        presentation: None,
        display_content: Vec::new(),
        content: mimir_types::ToolResultContent::Text("done".into()),
        is_error: false,
        details: serde_json::json!({"zeta": 1, "alpha": {"z": 2, "a": 3}}),
        outcome: None,
    };
    vec![
        SessionEntryPayload::ToolStarted(start),
        SessionEntryPayload::ToolFinished(result),
    ]
}

fn branch_payload_fixtures() -> Vec<SessionEntryPayload> {
    vec![
        SessionEntryPayload::Compaction(SessionCompaction {
            trigger: SessionCompactionTrigger::Manual,
            source_revision: SessionRevision::new(1, SessionRevisionLeaf::entry("entry-0")),
            source_boundary: "entry-0".into(),
            usage: Usage::default(),
            messages: vec![Message::assistant("summary")],
        }),
        SessionEntryPayload::CompactionMeasurement(SessionCompactionMeasurement {
            checkpoint_id: "checkpoint-1".into(),
            basis: SessionCompactionMeasurementBasis::AssembledRequest,
            before_tokens: 10,
            after_tokens: 5,
        }),
        SessionEntryPayload::FileContext(SessionFileContextRecord {
            path: "src/lib.rs".into(),
            content_fingerprint: "hash".into(),
            source: SessionFileContextSource::ReadTool,
            observed_at: "2026-06-24T12:00:00.000Z".into(),
            requires_reread: false,
        }),
        SessionEntryPayload::BranchSummary(SessionBranchSummary {
            summary: "summary".into(),
            source_leaf_id: "source".into(),
            target_leaf_id: Some("target".into()),
            message_count: 2,
            custom_prompt: Some("focus".into()),
            usage: Usage::default(),
        }),
        SessionEntryPayload::BranchState(mimir_types::SessionBranchState {
            preserve_thinking: None,
            provider: "provider".into(),
            model: "model".into(),
            reasoning: Some("high".into()),
        }),
        SessionEntryPayload::Mode(SessionMode::Build),
    ]
}

fn lifecycle_payload_fixtures() -> Vec<SessionEntryPayload> {
    vec![
        SessionEntryPayload::PromptCommand(SessionPromptCommand {
            command_id: "command-1".into(),
            status: PromptCommandStatus::Queued,
            text: "continue".into(),
            references: Vec::new(),
            skills: Vec::new(),
            subagents: Vec::new(),
            subagent_completions: Vec::new(),
            plugin_notices: Vec::new(),
            images: Vec::new(),
            prompt_intent: PromptIntent::Continue,
            task_intent: TaskIntent::Task,
            submission_key: None,
        }),
        SessionEntryPayload::RunLifecycle(run_lifecycle("run-1", RunLifecycleStatus::Completed)),
        SessionEntryPayload::PlanLifecycle(SessionPlanLifecycle {
            artifact: PlanArtifactIdentity::new("plan-1", "active", "Active plan"),
            status: PlanLifecycleStatus::ReviewPending,
            fingerprint: String::new(),
            markdown: None,
        }),
        SessionEntryPayload::GoalChange(mimir_types::GoalChange {
            goal: mimir_types::GoalRecord {
                id: mimir_types::GoalId::new("goal-1"),
                revision: 1,
                objective: "finish".into(),
                phase: mimir_types::GoalPhase::Active,
                cause: mimir_types::GoalCause::Started,
                reason: None,
                review_gap: None,
                work_rounds_started: 1,
                completion: None,
                done_when: Vec::new(),
                max_rounds: None,
                started_at: "2026-09-28T10:00:00Z".into(),
                alternative: None,
                accepted_alternatives: Vec::new(),
            },
            newly_met: Vec::new(),
        }),
        SessionEntryPayload::PluginSnapshot(PluginDisplaySnapshot {
            plugin_id: "plugin-1".into(),
            title: "Snapshot".into(),
            revision: 1,
            anchor: PluginSnapshotAnchor {
                turn: 1,
                part: 2,
                sequence: 3,
            },
            lines: vec![PluginSnapshotLine {
                spans: vec![PluginSnapshotSpan {
                    style: None,
                    text: "content".into(),
                    tone: PluginSnapshotTone::Accent,
                    emphasis: PluginSnapshotEmphasis::Bold,
                    italic: true,
                    underline: false,
                    link: Some("https://example.com/docs".into()),
                }],
            }],
            fallback: "content".into(),
        }),
    ]
}

fn persisted_payload_fixtures() -> Vec<SessionEntryPayload> {
    let mut payloads = vec![SessionEntryPayload::Message(Message::user("hello"))];
    payloads.extend(tool_payload_fixtures());
    payloads.extend(branch_payload_fixtures());
    payloads.extend(lifecycle_payload_fixtures());
    payloads.push(SessionEntryPayload::ActiveLeaf(Some("leaf-1".into())));
    assert_eq!(payloads.len(), 15);
    payloads
}

#[test]
fn coarse_mode_entry_round_trips_with_exact_wire_shape() {
    for mode in [SessionMode::Build, SessionMode::Plan] {
        let entry = SessionEntry::new_mode(
            "mode-1".into(),
            Some("root".into()),
            "2026-06-24T12:00:00.000Z".into(),
            mode,
        );
        let value = serde_json::to_value(&entry).unwrap();
        assert_eq!(
            value,
            serde_json::json!({
                "id": "mode-1",
                "parentId": "root",
                "timestamp": "2026-06-24T12:00:00.000Z",
                "type": "mode",
                "payload": mode.as_str(),
            })
        );
        let restored = serde_json::from_value::<SessionEntry>(value).unwrap();
        assert_eq!(restored.mode(), Some(&mode));
    }
}

#[test]
fn a_selected_branch_reports_its_own_newest_entry_time() {
    let transcript = transcript(vec![
        SessionEntry::new_mode(
            "root".into(),
            None,
            "2026-06-24T12:00:00.000Z".into(),
            SessionMode::Build,
        ),
        SessionEntry::new_mode(
            "older".into(),
            Some("root".into()),
            "2026-06-24T12:05:00.000Z".into(),
            SessionMode::Plan,
        ),
        SessionEntry::new_mode(
            "newer".into(),
            Some("root".into()),
            "2026-06-24T12:09:00.000Z".into(),
            SessionMode::Plan,
        ),
    ]);
    for (leaf, expected) in [
        ("older", "2026-06-24T12:05:00+00:00"),
        ("newer", "2026-06-24T12:09:00+00:00"),
    ] {
        let target = SessionLeafTarget::Entry(leaf.into());
        let snapshot =
            SessionProjectionSnapshot::from_transcript("session-a", 4, &transcript, &target)
                .unwrap();
        let updated_at = snapshot.control_state().updated_at.unwrap();
        assert_eq!(updated_at.to_rfc3339(), expected);
    }
}

#[test]
fn mode_reducers_and_projections_follow_the_selected_branch() {
    let transcript = transcript(vec![
        message_entry("root", None, Message::user("request")),
        SessionEntry::new_mode(
            "build".into(),
            Some("root".into()),
            "now".into(),
            SessionMode::Build,
        ),
        SessionEntry::new_mode(
            "plan".into(),
            Some("root".into()),
            "now".into(),
            SessionMode::Plan,
        ),
        SessionEntry::new_mode(
            "changed".into(),
            Some("build".into()),
            "now".into(),
            SessionMode::Plan,
        ),
    ]);
    for (leaf, expected) in [
        ("root", None),
        ("build", Some(SessionMode::Build)),
        ("plan", Some(SessionMode::Plan)),
        ("changed", Some(SessionMode::Plan)),
    ] {
        let target = SessionLeafTarget::Entry(leaf.into());
        assert_eq!(transcript.active_mode(&target).unwrap(), expected);
        let snapshot =
            SessionProjectionSnapshot::from_transcript("session-a", 4, &transcript, &target)
                .unwrap();
        assert_eq!(snapshot.mode, expected);
        assert_eq!(snapshot.model_messages.len(), 1);
        assert_eq!(snapshot.display_items.len(), 1);
    }
}

#[test]
fn session_entry_wire_shape_and_envelope_strictness_are_stable() {
    for (index, payload) in persisted_payload_fixtures().into_iter().enumerate() {
        let id = format!("entry-{index}");
        let parent_id = Some("parent".to_string());
        let timestamp = "2026-06-24T12:00:00.000Z".to_string();
        let expected = baseline_session_entry_json(&id, parent_id.as_deref(), &timestamp, &payload);
        let entry = SessionEntry::from_payload_for_test(id, parent_id, timestamp, payload);
        assert_eq!(
            serde_json::to_string(&entry).unwrap(),
            expected,
            "persisted payload variant {index} changed wire bytes"
        );
        let reordered = serde_json::to_value(&entry).unwrap().to_string();
        let restored: SessionEntry = serde_json::from_str(&reordered).unwrap();
        assert_eq!(serde_json::to_string(&restored).unwrap(), expected);
    }

    let entry = SessionEntry::new_active_leaf(
        "entry-1".into(),
        "2026-06-24T12:00:00.000Z".into(),
        Some("leaf-1".into()),
    );
    let json = serde_json::to_string(&entry).unwrap();
    assert_eq!(
        json,
        r#"{"id":"entry-1","parentId":null,"timestamp":"2026-06-24T12:00:00.000Z","type":"active_leaf","payload":"leaf-1"}"#
    );
    assert_eq!(
        serde_json::from_str::<SessionEntry>(&json).unwrap().id(),
        "entry-1"
    );

    let unknown = json.replace(",\"type\"", ",\"unknown\":null,\"type\"");
    assert_eq!(
        serde_json::from_str::<SessionEntry>(&unknown)
            .unwrap_err()
            .to_string(),
        serde_json::from_str::<BaselineSessionEntryWire>(&unknown)
            .unwrap_err()
            .to_string()
    );
    let missing = json.replace(",\"payload\":\"leaf-1\"", "");
    assert_eq!(
        serde_json::from_str::<SessionEntry>(&missing)
            .unwrap_err()
            .to_string(),
        serde_json::from_str::<BaselineSessionEntryWire>(&missing)
            .unwrap_err()
            .to_string()
    );
}
#[test]
fn session_entry_rejects_duplicate_or_missing_envelope_fields() {
    let valid =
        r#"{"id":"one","parentId":null,"timestamp":"now","type":"active_leaf","payload":null}"#;
    for field in ["id", "timestamp", "type", "payload"] {
        let mut value: serde_json::Value = serde_json::from_str(valid).unwrap();
        value.as_object_mut().unwrap().remove(field);
        assert!(
            serde_json::from_value::<SessionEntry>(value).is_err(),
            "missing {field}"
        );
    }
    for field in ["id", "parentId", "timestamp", "type", "payload"] {
        let value: serde_json::Value = serde_json::from_str(valid).unwrap();
        let duplicate = format!("{{\"{field}\":{},{}", value[field], &valid[1..]);
        assert!(
            serde_json::from_str::<SessionEntry>(&duplicate).is_err(),
            "duplicate {field}"
        );
    }
}

fn message_entry(id: &str, parent_id: Option<&str>, message: Message) -> SessionEntry {
    SessionEntry::new_message(
        id.to_string(),
        parent_id.map(ToString::to_string),
        format!("2026-06-24T12:00:{id}.000Z"),
        message,
    )
}

fn transcript(entries: Vec<SessionEntry>) -> SessionTranscript {
    SessionTranscript {
        header: None,
        entries,
        path: None,
    }
}

fn run_lifecycle(run_id: &str, status: RunLifecycleStatus) -> SessionRunLifecycle {
    SessionRunLifecycle {
        run_id: run_id.to_string(),
        status,
        prompt_command_id: "prompt-test".to_string(),
        budget_source: ExecutionBudgetSource::InteractiveUnbounded,
        budget_limit_ms: None,
        started_at: "2026-06-24T12:00:00.000Z".to_string(),
        deadline_at: None,
        terminal_cause: match status {
            RunLifecycleStatus::Interrupted => Some(ExecutionTerminalCause::ParentCancelled),
            RunLifecycleStatus::Cancelled => Some(ExecutionTerminalCause::UserCancelled),
            RunLifecycleStatus::Deadline => Some(ExecutionTerminalCause::Deadline),
            RunLifecycleStatus::Errored => Some(ExecutionTerminalCause::Error),
            RunLifecycleStatus::Completed => Some(ExecutionTerminalCause::Completed),
            RunLifecycleStatus::Started => None,
        },
        finished_at: (status != RunLifecycleStatus::Started)
            .then(|| "2026-06-24T12:00:05.000Z".to_string()),
        consumed_ms: u64::from(status != RunLifecycleStatus::Started) * 5_000,
        model_calls: u32::from(status != RunLifecycleStatus::Started),
        tool_calls: 0,
        auxiliary_usage: mimir_types::Usage::default(),
    }
}

#[test]
fn run_lifecycle_json_required_field_matrix_is_exhaustive_and_strict() {
    let lifecycle = run_lifecycle("run-a", RunLifecycleStatus::Completed);
    let value = serde_json::to_value(&lifecycle).expect("lifecycle should serialize");
    assert_eq!(
        serde_json::from_value::<SessionRunLifecycle>(value.clone()).unwrap(),
        lifecycle,
        "the complete lifecycle shape must preserve its typed value"
    );

    for field in [
        "runId",
        "status",
        "promptCommandId",
        "budgetSource",
        "budgetLimitMs",
        "startedAt",
        "deadlineAt",
        "finishedAt",
        "terminalCause",
        "consumedMs",
        "modelCalls",
        "toolCalls",
    ] {
        let mut malformed = value.clone();
        malformed
            .as_object_mut()
            .expect("lifecycle fixture must be an object")
            .remove(field);
        assert!(
            serde_json::from_value::<SessionRunLifecycle>(malformed).is_err(),
            "missing required lifecycle field {field} must be rejected"
        );
    }

    let mut unknown = value;
    unknown
        .as_object_mut()
        .expect("lifecycle fixture must be an object")
        .insert("unknownField".to_string(), serde_json::Value::Null);
    assert!(
        serde_json::from_value::<SessionRunLifecycle>(unknown).is_err(),
        "unknown lifecycle fields must be rejected"
    );
}
#[test]
fn run_budget_source_uses_only_the_configured_root_name() {
    assert_eq!(
        serde_json::from_str::<ExecutionBudgetSource>("\"configured_root\"")
            .expect("configured root source should deserialize"),
        ExecutionBudgetSource::ConfiguredRoot
    );
    assert!(serde_json::from_str::<ExecutionBudgetSource>("\"headless_configured\"").is_err());
    assert!(serde_json::from_str::<ExecutionBudgetSource>("\"external_harness\"").is_err());
}

#[test]
fn terminal_run_lifecycle_requires_terminal_cause() {
    let mut lifecycle = run_lifecycle("run-a", RunLifecycleStatus::Completed);
    lifecycle.terminal_cause = None;
    assert!(validate_run_lifecycle("entry-a", &lifecycle).is_err());
}

#[test]
fn errored_run_accepts_provider_and_generic_causes_only() {
    let mut lifecycle = run_lifecycle("run-provider", RunLifecycleStatus::Errored);
    lifecycle.terminal_cause = Some(ExecutionTerminalCause::ProviderFailure);
    assert!(validate_run_lifecycle("entry-provider", &lifecycle).is_ok());

    lifecycle.terminal_cause = Some(ExecutionTerminalCause::ParentCancelled);
    assert!(validate_run_lifecycle("entry-invalid", &lifecycle).is_err());
}

#[test]
fn plan_lifecycle_fingerprint_is_required_and_round_trips_exactly() {
    let lifecycle = SessionPlanLifecycle {
        artifact: PlanArtifactIdentity::new("plan-1", "plan-1", "Plan 1"),
        status: PlanLifecycleStatus::ReviewPending,
        fingerprint: "sha".to_string(),
        markdown: Some("# Exact saved plan\nOriginal body.".into()),
    };
    let value = serde_json::to_value(&lifecycle).expect("plan lifecycle should serialize");
    assert_eq!(
        serde_json::from_value::<SessionPlanLifecycle>(value.clone())
            .expect("complete plan lifecycle should deserialize"),
        lifecycle
    );
    let mut without_body = value.clone();
    without_body.as_object_mut().unwrap().remove("markdown");
    let older: SessionPlanLifecycle = serde_json::from_value(without_body).unwrap();
    assert!(
        older.markdown.is_none(),
        "an earlier lifecycle must not fabricate plan content"
    );
    assert_eq!(older.artifact, lifecycle.artifact);
    assert_eq!(older.fingerprint, lifecycle.fingerprint);
    let mut missing = value;
    missing
        .as_object_mut()
        .expect("plan lifecycle fixture must be an object")
        .remove("fingerprint");
    assert!(serde_json::from_value::<SessionPlanLifecycle>(missing).is_err());
}

fn plan_lifecycle_entry(
    id: &str,
    parent_id: Option<&str>,
    status: PlanLifecycleStatus,
) -> SessionEntry {
    SessionEntry::new_plan_lifecycle(
        id.to_string(),
        parent_id.map(ToString::to_string),
        format!("2026-06-24T12:00:{id}.000Z"),
        SessionPlanLifecycle {
            artifact: PlanArtifactIdentity::new("plan-1", "plan-1", "plan 1"),
            status,
            fingerprint: String::new(),
            markdown: None,
        },
    )
}

fn prompt_command_entry(
    id: &str,
    parent_id: Option<&str>,
    command_id: &str,
    status: PromptCommandStatus,
) -> SessionEntry {
    SessionEntry::new_prompt_command(
        id.to_string(),
        parent_id.map(ToString::to_string),
        format!("2026-06-24T12:00:{id}.000Z"),
        SessionPromptCommand {
            command_id: command_id.to_string(),
            status,
            text: format!("prompt {command_id}"),
            references: Vec::new(),
            skills: Vec::new(),
            subagents: Vec::new(),
            subagent_completions: Vec::new(),
            plugin_notices: Vec::new(),
            images: Vec::new(),
            prompt_intent: PromptIntent::Fresh,
            task_intent: TaskIntent::Task,
            submission_key: None,
        },
    )
}

#[test]
fn prompt_command_required_field_matrix_is_exhaustive() {
    let value = serde_json::json!({
        "commandId": "prompt-1",
        "status": "queued",
        "text": "inspect this",
        "references": [],
        "skills": [],
        "subagents": [],
        "subagentCompletions": [],
        "images": [],
        "promptIntent": "fresh",
        "taskIntent": { "type": "task" }
    });
    let complete = serde_json::from_value::<SessionPromptCommand>(value.clone())
        .expect("complete current prompt command must deserialize");
    assert_eq!(complete.command_id, "prompt-1");
    assert_eq!(complete.prompt_intent, PromptIntent::Fresh);
    assert_eq!(complete.task_intent, TaskIntent::Task);

    for field in [
        "commandId",
        "status",
        "text",
        "references",
        "skills",
        "subagents",
        "subagentCompletions",
        "images",
        "promptIntent",
        "taskIntent",
    ] {
        let mut malformed = value.clone();
        malformed
            .as_object_mut()
            .expect("fixture is an object")
            .remove(field);
        assert!(
            serde_json::from_value::<SessionPromptCommand>(malformed).is_err(),
            "missing prompt-command field {field} must be rejected"
        );
    }

    let mut unknown = value;
    unknown
        .as_object_mut()
        .expect("fixture is an object")
        .insert("unknownField".to_string(), serde_json::Value::Null);
    assert!(
        serde_json::from_value::<SessionPromptCommand>(unknown).is_err(),
        "unknown prompt-command fields must be rejected"
    );
}

#[test]
fn prompt_command_round_trips_subagent_completion_context() {
    let value = serde_json::json!({
        "commandId": "prompt-1",
        "status": "completed",
        "text": "",
        "references": [],
        "skills": [],
        "subagents": [],
        "subagentCompletions": [{
            "agentId": "agent-42",
            "agent": "explore",
            "description": "Trace auth callers",
            "status": "completed",
            "continued": true,
            "changedFiles": ["src/auth.rs"],
            "omittedChangedFiles": 2,
            "resultPreview": "Found the call graph",
            "resultTruncated": true,
            "usage": {
                "input_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "total_tokens": 0
            }
        }],
        "images": [],
        "promptIntent": "continue",
        "taskIntent": { "type": "task" }
    });

    let command: SessionPromptCommand =
        serde_json::from_value(value.clone()).expect("completion context should deserialize");

    assert!(command.text.is_empty());
    assert_eq!(command.subagent_completions.len(), 1);
    assert_eq!(command.subagent_completions[0].agent_id(), "agent-42");

    assert_eq!(
        command.subagent_completions[0].result_preview(),
        "Found the call graph"
    );
    assert!(command.subagent_completions[0].result_truncated());
    validate_prompt_command("entry-1", &command)
        .expect("typed completion should allow empty visible prompt text");
    let mut empty_without_context = command.clone();
    empty_without_context.subagent_completions.clear();
    assert!(validate_prompt_command("entry-2", &empty_without_context).is_err());
    assert_eq!(
        serde_json::to_value(command).expect("completion context should serialize"),
        value
    );
}

#[test]
fn hidden_goal_continuation_is_valid_but_empty_ordinary_requests_are_not() {
    let mut command = SessionPromptCommand {
        command_id: "resume-goal".into(),
        status: PromptCommandStatus::Started,
        text: String::new(),
        references: vec![],
        skills: vec![],
        subagents: vec![],
        subagent_completions: vec![],
        plugin_notices: Vec::new(),
        images: vec![],
        prompt_intent: PromptIntent::Continue,
        task_intent: TaskIntent::Goal {
            goal: mimir_types::GoalContext::new(mimir_types::GoalId::new("goal-1")),
        },
        submission_key: None,
    };
    validate_prompt_command("resume", &command).expect("typed goal resume has no visible text");
    let restored = serde_json::from_value(serde_json::to_value(&command).unwrap()).unwrap();
    validate_prompt_command("restored", &restored).unwrap();
    command.prompt_intent = PromptIntent::Fresh;
    assert!(validate_prompt_command("fresh", &command).is_err());
    command.prompt_intent = PromptIntent::Continue;
    command.task_intent = TaskIntent::Task;
    assert!(validate_prompt_command("ordinary", &command).is_err());
    command.plugin_notices.push(mimir_types::PluginNotice {
        plugin: "tracker".into(),
        name: "Tracker".into(),
        key: "task-7".into(),
        title: "Task 7 review finished".into(),
        body: String::new(),
        wake: false,
    });
    validate_prompt_command("notice", &command).expect("a notice delivery has no visible text");
}

#[test]
fn started_subagent_completion_projects_one_typed_display_notice() {
    let completion = PromptCommandSubagentCompletion::new(
        "agent-42",
        "explore",
        "Trace auth callers",
        SubagentRunStatus::Completed,
        "Found the call graph",
    );
    let command = |status| SessionPromptCommand {
        command_id: "prompt-completion".to_string(),
        status,
        text: String::new(),
        references: Vec::new(),
        skills: Vec::new(),
        subagents: Vec::new(),
        subagent_completions: vec![completion.clone()],
        plugin_notices: Vec::new(),
        images: Vec::new(),
        prompt_intent: PromptIntent::Continue,
        task_intent: TaskIntent::Task,
        submission_key: None,
    };
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("Inspect auth")),
        SessionEntry::new_prompt_command(
            "02".to_string(),
            Some("01".to_string()),
            "2026-06-24T12:00:02.000Z".to_string(),
            command(PromptCommandStatus::Started),
        ),
        message_entry("03", Some("02"), Message::assistant("Applied the result")),
        SessionEntry::new_prompt_command(
            "04".to_string(),
            Some("03".to_string()),
            "2026-06-24T12:00:04.000Z".to_string(),
            command(PromptCommandStatus::Completed),
        ),
    ]);

    let projection = SessionProjectionSnapshot::from_transcript(
        "session-a",
        1,
        &transcript,
        &SessionLeafTarget::Default,
    )
    .expect("completion projection should succeed");
    let notices = projection
        .display_items
        .iter()
        .filter_map(|entry| match &entry.item {
            SessionDisplayItem::SubagentCompletions(completions) => Some(completions),
            SessionDisplayItem::Message(_)
            | SessionDisplayItem::PlanLifecycle(_)
            | SessionDisplayItem::Compaction(_)
            | SessionDisplayItem::PluginSnapshot(_)
            | SessionDisplayItem::Goal(_)
            | SessionDisplayItem::BranchSummary(_) => None,
        })
        .collect::<Vec<_>>();

    assert_eq!(notices.len(), 1);
    assert_eq!(notices[0].as_slice(), &[completion]);
    assert_eq!(projection.model_messages.len(), 2);
}

#[test]
fn boundary_subagent_completion_projects_typed_metadata_not_private_context() {
    let mut completion = PromptCommandSubagentCompletion::new(
        "agent-exact",
        "general-purpose",
        "Inspect native boundary",
        SubagentRunStatus::Completed,
        "Retained result",
    );
    completion.run.attempt = Some(2);
    let message = Message::User(mimir_types::UserMessage {
        content: mimir_types::MessageContent::Blocks(vec![
            mimir_types::ContentBlock::ModelContext {
                text: "PRIVATE_MODEL_CONTEXT".into(),
            },
        ]),
        details: serde_json::json!({"subagentCompletions":[completion.clone()]}),
    });
    let transcript = transcript(vec![message_entry("boundary", None, message)]);
    let projection = SessionProjectionSnapshot::from_transcript(
        "session-a",
        1,
        &transcript,
        &SessionLeafTarget::Default,
    )
    .unwrap();
    assert_eq!(projection.display_items.len(), 1);
    assert_eq!(projection.display_items[0].entry_id, "boundary");
    let SessionDisplayItem::SubagentCompletions(completions) = &projection.display_items[0].item
    else {
        panic!(
            "a saved model boundary must retain its public exact-attempt completion rather than a blank user row"
        )
    };
    assert_eq!(completions, &[completion]);
    assert_eq!(
        projection.model_messages[0].model_text(),
        "PRIVATE_MODEL_CONTEXT"
    );
}

#[test]
fn plan_lifecycle_is_branch_state_not_model_projection() {
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("root prompt")),
        plan_lifecycle_entry("02", Some("01"), PlanLifecycleStatus::ReviewPending),
        message_entry("03", Some("02"), Message::assistant("answer")),
    ]);

    let target = SessionLeafTarget::Entry("03".to_string());

    let projection =
        SessionProjectionSnapshot::from_transcript("session-a", 1, &transcript, &target)
            .expect("active branch should project");
    let lifecycle = projection
        .plan_lifecycle
        .expect("review-pending plan should be active");
    assert_eq!(lifecycle.status, PlanLifecycleStatus::ReviewPending);
    assert_eq!(projection.model_messages.len(), 2);
    assert_eq!(
        transcript
            .tree_rows(&target)
            .expect("tree rows should build")
            .len(),
        2
    );
}

#[test]
fn terminal_plan_lifecycle_clears_active_plan() {
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("root prompt")),
        plan_lifecycle_entry("02", Some("01"), PlanLifecycleStatus::ReviewPending),
        plan_lifecycle_entry("03", Some("02"), PlanLifecycleStatus::Abandoned),
    ]);

    assert!(
        SessionProjectionSnapshot::from_transcript(
            "session-a",
            1,
            &transcript,
            &SessionLeafTarget::Entry("03".to_string()),
        )
        .expect("active branch should project")
        .plan_lifecycle
        .is_none()
    );
}

#[test]
fn latest_plan_lifecycle_preserves_terminal_status() {
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("root prompt")),
        plan_lifecycle_entry("02", Some("01"), PlanLifecycleStatus::ReviewPending),
        plan_lifecycle_entry("03", Some("02"), PlanLifecycleStatus::Abandoned),
    ]);

    let lifecycle = transcript
        .latest_plan_lifecycle(&SessionLeafTarget::Entry("03".to_string()))
        .expect("latest plan lifecycle should reduce")
        .expect("terminal lifecycle should still be visible to compaction");

    assert_eq!(lifecycle.status, PlanLifecycleStatus::Abandoned);
}

#[test]
fn pending_prompt_commands_uses_latest_command_status() {
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("root prompt")),
        prompt_command_entry("02", Some("01"), "prompt-a", PromptCommandStatus::Queued),
        prompt_command_entry("03", Some("02"), "prompt-a", PromptCommandStatus::Started),
        prompt_command_entry("04", Some("03"), "prompt-b", PromptCommandStatus::Queued),
    ]);

    let pending = transcript
        .pending_prompt_commands(&SessionLeafTarget::Entry("04".to_string()))
        .expect("pending prompt commands should reduce");

    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0].command_id, "prompt-b");
}

#[test]
fn pending_prompt_commands_ignore_cancelled_commands() {
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("root prompt")),
        prompt_command_entry("02", Some("01"), "prompt-a", PromptCommandStatus::Queued),
        prompt_command_entry("03", Some("02"), "prompt-a", PromptCommandStatus::Cancelled),
    ]);

    let pending = transcript
        .pending_prompt_commands(&SessionLeafTarget::Entry("03".to_string()))
        .expect("pending prompt commands should reduce");

    assert!(pending.is_empty());
}

#[test]
fn tree_rows_include_semantic_content_and_active_path() {
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("root prompt")),
        message_entry("02", Some("01"), Message::assistant("root answer")),
        message_entry("03", Some("02"), Message::user("active branch prompt")),
        message_entry("04", Some("01"), Message::user("side branch prompt")),
    ]);

    let rows = transcript
        .tree_rows(&SessionLeafTarget::Entry("03".to_string()))
        .unwrap();

    assert_eq!(rows.len(), 4);
    assert_eq!(rows[0].entry_id, "01");
    assert!(rows[0].on_active_path);
    assert_eq!(
        rows[0].content,
        SessionTreeRowContent::User {
            text: "root prompt".to_string()
        }
    );
    assert_eq!(rows[1].entry_id, "02");
    assert_eq!(rows[1].content.kind(), SessionTreeRowKind::Assistant);
    assert_eq!(rows[2].entry_id, "03");
    assert!(rows[2].on_active_path);
    assert_eq!(
        rows[2].content,
        SessionTreeRowContent::User {
            text: "active branch prompt".to_string()
        }
    );
    assert_eq!(rows[3].entry_id, "04");
    assert!(!rows[3].on_active_path);
}

#[test]
fn tree_rows_hide_model_only_system_context_without_changing_history_or_navigation() {
    let context = Message::System(mimir_types::SystemMessage {
        content: MessageContent::Blocks(vec![mimir_types::ContentBlock::ModelContext {
            text: "retained host runtime context".into(),
        }]),
    });
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("root prompt")),
        message_entry("02", Some("01"), context.clone()),
        message_entry("03", Some("02"), Message::system("visible system notice")),
        message_entry("04", Some("03"), context.clone()),
        message_entry("05", Some("04"), Message::assistant("active answer")),
        message_entry("06", Some("02"), Message::assistant("side answer")),
    ]);
    let target = SessionLeafTarget::entry("05");
    let tree = SessionTreeSnapshot::from_transcript("session", &transcript, &target).unwrap();
    assert_eq!(
        tree.rows
            .iter()
            .map(|row| row.entry_id.as_str())
            .collect::<Vec<_>>(),
        ["01", "03", "05", "06"]
    );
    assert_eq!(tree.rows[1].parent_id.as_deref(), Some("01"));
    assert_eq!(tree.rows[2].parent_id.as_deref(), Some("03"));
    assert_eq!(tree.rows[3].parent_id.as_deref(), Some("01"));
    assert_eq!(
        tree.rows[1].content,
        SessionTreeRowContent::System {
            text: "visible system notice".into()
        }
    );
    assert!(tree.rows[..3].iter().all(|row| row.on_active_path));
    assert!(!tree.rows[3].on_active_path);
    assert_eq!(tree.selected_entry_id.as_deref(), Some("05"));

    let hidden_leaf = SessionLeafTarget::entry("04");
    let tree = SessionTreeSnapshot::from_transcript("session", &transcript, &hidden_leaf).unwrap();
    assert_eq!(tree.active_leaf, hidden_leaf);
    assert_eq!(tree.selected_entry_id.as_deref(), Some("03"));
    assert!(!tree.rows[2].on_active_path);
    let projection =
        SessionProjectionSnapshot::from_transcript("session", 1, &transcript, &hidden_leaf)
            .unwrap();
    assert_eq!(
        projection.model_messages,
        vec![
            Message::user("root prompt"),
            context.clone(),
            Message::system("visible system notice"),
            context
        ]
    );
    assert_eq!(transcript.entries.len(), 6);
    assert_eq!(transcript.entries[4].parent_id(), Some("04"));
}

#[test]
fn tree_rows_collapse_hidden_mode_parent() {
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("root prompt")),
        SessionEntry::new_mode(
            "selection-1".to_string(),
            Some("01".to_string()),
            "2026-06-24T12:00:02.000Z".to_string(),
            SessionMode::Plan,
        ),
        message_entry(
            "03",
            Some("selection-1"),
            Message::assistant("plan response"),
        ),
    ]);

    let rows = transcript
        .tree_rows(&SessionLeafTarget::Entry("03".to_string()))
        .unwrap();

    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].entry_id, "01");
    assert_eq!(rows[1].entry_id, "03");
    assert_eq!(rows[1].parent_id.as_deref(), Some("01"));
    assert!(rows[1].on_active_path);
}

#[test]
fn branch_summary_projects_as_user_message_without_compaction_entry() {
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("original prompt")),
        message_entry("02", Some("01"), Message::assistant("abandoned answer")),
        SessionEntry::new_branch_summary(
            "summary-1".to_string(),
            Some("01".to_string()),
            "2026-06-24T12:01:00.000Z".to_string(),
            SessionBranchSummary {
                summary: "summary of abandoned answer".to_string(),
                source_leaf_id: "02".to_string(),
                target_leaf_id: Some("01".to_string()),
                message_count: 1,
                custom_prompt: None,
                usage: mimir_types::Usage::default(),
            },
        ),
    ]);

    let projected = transcript
        .active_projected_entries(&SessionLeafTarget::Entry("summary-1".to_string()))
        .unwrap();

    assert_eq!(projected.len(), 2);
    assert!(matches!(projected[0], ProjectedSessionEntry::Message(_)));
    assert!(matches!(
        projected[1],
        ProjectedSessionEntry::BranchSummary(_)
    ));
    let messages = transcript
        .active_model_messages(&SessionLeafTarget::Entry("summary-1".to_string()))
        .unwrap();
    assert_eq!(messages[1].role(), Role::User);
    assert_eq!(messages[1].display_text(), "summary of abandoned answer");
}

#[test]
fn mode_is_branch_state_without_model_projection() {
    let mode = SessionMode::Build;
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("root prompt")),
        SessionEntry::new_mode(
            "selection-1".to_string(),
            Some("01".to_string()),
            "2026-06-24T12:01:00.000Z".to_string(),
            mode,
        ),
        message_entry("02", Some("selection-1"), Message::assistant("root answer")),
    ]);

    let projected = transcript
        .active_projected_entries(&SessionLeafTarget::Entry("02".to_string()))
        .unwrap();
    assert_eq!(projected.len(), 2);
    assert!(matches!(projected[0], ProjectedSessionEntry::Message(_)));
    assert!(matches!(projected[1], ProjectedSessionEntry::Message(_)));
    assert_eq!(
        transcript
            .active_mode(&SessionLeafTarget::Entry("02".to_string()))
            .unwrap(),
        Some(mode)
    );

    let rows = transcript
        .tree_rows(&SessionLeafTarget::Entry("02".to_string()))
        .unwrap();
    assert_eq!(
        rows.iter()
            .map(|row| row.entry_id.as_str())
            .collect::<Vec<_>>(),
        vec!["01", "02"]
    );
    assert_eq!(rows[1].parent_id.as_deref(), Some("01"));
    assert!(rows[1].on_active_path);
}

#[test]
fn file_context_is_branch_state_without_model_projection() {
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("root prompt")),
        SessionEntry::new_file_context(
            "context-1".to_string(),
            Some("01".to_string()),
            "2026-06-24T12:01:00.000Z".to_string(),
            SessionFileContextRecord {
                path: "src/lib.rs".to_string(),
                content_fingerprint: "hash-a".to_string(),
                source: SessionFileContextSource::ReadTool,
                observed_at: "2026-06-24T12:01:00.000Z".to_string(),
                requires_reread: false,
            },
        ),
        message_entry("02", Some("context-1"), Message::assistant("root answer")),
    ]);

    let path = transcript
        .active_path_entries(&SessionLeafTarget::Entry("02".to_string()))
        .unwrap();
    assert_eq!(path.len(), 3);
    let projected = transcript
        .active_projected_entries(&SessionLeafTarget::Entry("02".to_string()))
        .unwrap();
    assert_eq!(projected.len(), 2);
    assert!(matches!(projected[0], ProjectedSessionEntry::Message(_)));
    assert!(matches!(projected[1], ProjectedSessionEntry::Message(_)));

    let rows = transcript
        .tree_rows(&SessionLeafTarget::Entry("02".to_string()))
        .unwrap();
    assert_eq!(
        rows.iter()
            .map(|row| row.entry_id.as_str())
            .collect::<Vec<_>>(),
        vec!["01", "02"]
    );
    assert_eq!(rows[1].parent_id.as_deref(), Some("01"));
}

#[test]
fn abandoned_branch_messages_start_after_common_ancestor() {
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("root prompt")),
        message_entry("02", Some("01"), Message::assistant("root answer")),
        message_entry("03", Some("02"), Message::user("branch prompt")),
        message_entry("04", Some("03"), Message::assistant("branch answer")),
        message_entry("05", Some("02"), Message::user("target branch")),
    ]);

    let messages = transcript
        .abandoned_branch_messages("04", &SessionLeafTarget::Entry("05".to_string()))
        .unwrap();

    assert_eq!(
        messages
            .iter()
            .map(Message::display_text)
            .collect::<Vec<_>>(),
        vec!["branch prompt".to_string(), "branch answer".to_string()]
    );
}

#[test]
fn invalid_leaf_ids_fail_clearly() {
    let transcript = transcript(vec![message_entry("01", None, Message::user("root"))]);

    let error = transcript
        .active_path_entries(&SessionLeafTarget::Entry("missing".to_string()))
        .unwrap_err();

    assert!(error.to_string().contains("missing entry 'missing'"));
}

#[test]
fn compaction_projects_embedded_messages_then_incoming_messages() {
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("old prompt")),
        message_entry("02", Some("01"), Message::assistant("old answer")),
        message_entry("03", Some("02"), Message::user("historical request")),
        SessionEntry::new_compaction(
            "compact-1".to_string(),
            Some("03".to_string()),
            "2026-06-24T12:02:00.000Z".to_string(),
            SessionCompaction {
                trigger: SessionCompactionTrigger::Automatic,
                source_revision: SessionRevision::new(3, SessionRevisionLeaf::entry("03")),
                source_boundary: "02".to_string(),
                usage: Usage::default(),
                messages: vec![
                    Message::user("History processor:\nprivate model checkpoint"),
                    Message::user("kept request"),
                ],
            },
        ),
        message_entry("04", Some("compact-1"), Message::assistant("new answer")),
    ]);

    let projection = SessionProjectionSnapshot::from_transcript(
        "session-a",
        5,
        &transcript,
        &SessionLeafTarget::Default,
    )
    .expect("projection should succeed");

    assert_eq!(
        projection
            .model_messages
            .iter()
            .map(Message::display_text)
            .collect::<Vec<_>>(),
        [
            "History processor:\nprivate model checkpoint",
            "kept request",
            "new answer",
        ]
    );
    let notice = projection
        .display_items
        .iter()
        .find_map(|entry| match &entry.item {
            SessionDisplayItem::Compaction(notice) => Some(notice),
            _ => None,
        })
        .expect("compaction should remain visible");
    assert_eq!(notice.trigger, SessionCompactionTrigger::Automatic);
    assert_eq!(notice.checkpoint_id, "compact-1");

    assert_eq!(
        notice
            .messages
            .iter()
            .map(Message::display_text)
            .collect::<Vec<_>>(),
        [
            "History processor:\nprivate model checkpoint",
            "kept request"
        ]
    );
}

#[test]
fn compaction_preserves_raw_branch_usage_and_visible_counts() {
    let usage = |input_tokens, output_tokens| Usage {
        input_tokens,
        output_tokens,
        ..Usage::default()
    };
    let assistant = |text: &str, usage| {
        Message::assistant_with_metadata(
            MessageContent::Text(text.to_string()),
            MessageMetadata {
                usage: Some(usage),
                ..MessageMetadata::default()
            },
        )
    };
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("old prompt")),
        message_entry("02", Some("01"), assistant("old answer", usage(10, 5))),
        message_entry(
            "03",
            Some("02"),
            Message::tool_result("old-call", "shell", "old result", false),
        ),
        SessionEntry::new_compaction(
            "compact-1".to_string(),
            Some("03".to_string()),
            "2026-06-24T12:02:00.000Z".to_string(),
            SessionCompaction {
                trigger: SessionCompactionTrigger::Automatic,
                source_revision: SessionRevision::new(3, SessionRevisionLeaf::entry("03")),
                source_boundary: "03".to_string(),
                usage: usage(4, 2),
                messages: vec![
                    Message::user("History processor:\ncheckpoint"),
                    assistant("embedded duplicate", usage(1_000, 1_000)),
                    Message::tool_result("embedded-call", "shell", "embedded duplicate", false),
                ],
            },
        ),
        message_entry("04", Some("compact-1"), Message::user("new prompt")),
        message_entry("05", Some("04"), assistant("new answer", usage(20, 7))),
    ]);

    let projection = SessionProjectionSnapshot::from_transcript(
        "session-a",
        6,
        &transcript,
        &SessionLeafTarget::Default,
    )
    .expect("projection should succeed");

    assert_eq!(projection.transcript_counts.assistant_turns, 2);
    assert_eq!(projection.transcript_counts.tool_results, 1);
    assert_eq!(projection.usage.input_tokens, 34);
    assert_eq!(projection.usage.output_tokens, 14);
}

#[test]
fn session_usage_is_monotonic_across_branch_navigation() {
    let assistant = |text: &str, input_tokens| {
        Message::assistant_with_metadata(
            MessageContent::Text(text.to_string()),
            MessageMetadata {
                usage: Some(Usage {
                    input_tokens,
                    output_tokens: 1,
                    ..Usage::default()
                }),
                ..MessageMetadata::default()
            },
        )
    };
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("root")),
        message_entry("02", Some("01"), assistant("first branch", 10)),
        message_entry("03", Some("01"), assistant("second branch", 20)),
    ]);

    for leaf in ["02", "03"] {
        let projection = SessionProjectionSnapshot::from_transcript(
            "session-a",
            3,
            &transcript,
            &SessionLeafTarget::Entry(leaf.to_string()),
        )
        .expect("branch projection should succeed");
        assert_eq!(projection.usage.input_tokens, 30);
        assert_eq!(projection.usage.output_tokens, 2);
    }
}

#[test]
fn projection_counts_auxiliary_usage_once_in_session_total() {
    let mut completed = run_lifecycle("run-a", RunLifecycleStatus::Completed);
    completed.auxiliary_usage.merge(&Usage {
        input_tokens: 11,
        output_tokens: 2,
        ..Usage::default()
    });
    completed.auxiliary_usage.merge(&Usage {
        input_tokens: 20,
        output_tokens: 4,
        ..Usage::default()
    });
    completed.auxiliary_usage.merge(&Usage {
        input_tokens: 30,
        output_tokens: 6,
        ..Usage::default()
    });
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("task")),
        SessionEntry::new_run_lifecycle(
            "02".to_string(),
            Some("01".to_string()),
            "2026-06-24T12:00:02.000Z".to_string(),
            run_lifecycle("run-a", RunLifecycleStatus::Started),
        ),
        message_entry(
            "03",
            Some("02"),
            Message::assistant_with_metadata(
                MessageContent::Text("answer".to_string()),
                MessageMetadata {
                    usage: Some(Usage {
                        input_tokens: 100,
                        output_tokens: 10,
                        ..Usage::default()
                    }),
                    ..MessageMetadata::default()
                },
            ),
        ),
        SessionEntry::new_run_lifecycle(
            "04".to_string(),
            Some("03".to_string()),
            "2026-06-24T12:00:04.000Z".to_string(),
            completed,
        ),
    ]);

    let projection = SessionProjectionSnapshot::from_transcript(
        "session-a",
        4,
        &transcript,
        &SessionLeafTarget::Default,
    )
    .expect("usage projection should succeed");

    assert_eq!(projection.usage.input_tokens, 161);
    assert_eq!(projection.usage.output_tokens, 22);
}

#[test]
fn compaction_with_multiple_observations_projects_in_order() {
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("old prompt")),
        SessionEntry::new_compaction(
            "compact-1".to_string(),
            Some("01".to_string()),
            "2026-06-24T12:02:00.000Z".to_string(),
            SessionCompaction {
                trigger: SessionCompactionTrigger::Manual,
                source_revision: SessionRevision::new(1, SessionRevisionLeaf::entry("01")),
                source_boundary: "01".to_string(),
                usage: mimir_types::Usage::default(),
                messages: vec![Message::user("summary"), Message::assistant("observation")],
            },
        ),
    ]);

    assert_eq!(
        transcript
            .active_model_messages(&SessionLeafTarget::Default)
            .unwrap()
            .iter()
            .map(Message::display_text)
            .collect::<Vec<_>>(),
        ["summary", "observation"]
    );
}

#[test]
fn compaction_projection_payload_grows_linearly() {
    fn projected_bytes(count: usize) -> usize {
        let transcript = transcript(vec![
            message_entry("01", None, Message::user("old prompt")),
            SessionEntry::new_compaction(
                "compact-1".to_string(),
                Some("01".to_string()),
                "2026-06-24T12:02:00.000Z".to_string(),
                SessionCompaction {
                    trigger: SessionCompactionTrigger::Manual,
                    source_revision: SessionRevision::new(1, SessionRevisionLeaf::entry("01")),
                    source_boundary: "01".to_string(),
                    usage: mimir_types::Usage::default(),
                    messages: (0..count)
                        .map(|_| Message::user("x".repeat(4096)))
                        .collect(),
                },
            ),
        ]);
        let projection = SessionProjectionSnapshot::from_transcript(
            "session-a",
            1,
            &transcript,
            &SessionLeafTarget::Default,
        )
        .unwrap();
        assert_eq!(projection.model_messages.len(), count);
        serde_json::to_vec(&projection).unwrap().len()
    }

    let small = projected_bytes(32);
    let large = projected_bytes(165);
    assert!(
        large < small * 6,
        "projection must grow linearly: {small} -> {large}"
    );
    assert!(
        large < 165 * 4096 * 6,
        "checkpoint payload must not be repeated per message: {large}"
    );
}

#[test]
fn current_schema_round_trips_minimal_applied_compaction() {
    let entry = SessionEntry::new_compaction(
        "compact-1".to_string(),
        Some("01".to_string()),
        "2026-06-24T12:02:00.000Z".to_string(),
        SessionCompaction {
            trigger: SessionCompactionTrigger::Manual,
            source_revision: SessionRevision::new(1, SessionRevisionLeaf::entry("01")),
            source_boundary: "01".to_string(),
            usage: mimir_types::Usage::default(),
            messages: vec![Message::user("compressed history")],
        },
    );
    let value = serde_json::to_value(&entry).unwrap();
    assert_eq!(value["payload"]["trigger"], "manual");
    assert!(value.get("details").is_none());
    assert!(value.get("tokensBefore").is_none());
    assert!(value.get("firstKeptEntryId").is_none());

    assert!(value.get("retainedEntryId").is_none());
    assert_eq!(
        serde_json::from_value::<SessionEntry>(value).unwrap().id(),
        "compact-1"
    );

    let mut missing_usage = serde_json::to_value(&entry).unwrap();
    missing_usage["payload"]
        .as_object_mut()
        .expect("compaction payload should be an object")
        .remove("usage");
    assert!(serde_json::from_value::<SessionEntry>(missing_usage).is_err());
}
#[test]
fn canonical_transcript_rejects_noncanonical_measurement_checkpoint_ids() {
    for checkpoint_id in [" compact-1", "compact-1 "] {
        let transcript = transcript(vec![
            message_entry("01", None, Message::user("root")),
            SessionEntry::new_compaction(
                "compact-1".to_string(),
                Some("01".to_string()),
                "2026-06-24T12:02:00.000Z".to_string(),
                SessionCompaction {
                    trigger: SessionCompactionTrigger::Manual,
                    source_revision: SessionRevision::new(1, SessionRevisionLeaf::entry("01")),
                    source_boundary: "01".to_string(),
                    usage: mimir_types::Usage::default(),
                    messages: vec![Message::user("compressed history")],
                },
            ),
            SessionEntry::new_compaction_measurement(
                "measurement-1".to_string(),
                Some("compact-1".to_string()),
                "2026-06-24T12:02:01.000Z".to_string(),
                SessionCompactionMeasurement {
                    checkpoint_id: checkpoint_id.to_string(),
                    basis: SessionCompactionMeasurementBasis::AssembledRequest,
                    before_tokens: 100,
                    after_tokens: 10,
                },
            ),
        ]);
        assert!(validate_canonical_transcript(&transcript).is_err());
    }
}

#[test]
fn current_schema_rejects_empty_compaction_observations() {
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("root")),
        SessionEntry::new_compaction(
            "compact-1".to_string(),
            Some("01".to_string()),
            "2026-06-24T12:02:00.000Z".to_string(),
            SessionCompaction {
                trigger: SessionCompactionTrigger::Manual,
                source_revision: SessionRevision::new(1, SessionRevisionLeaf::entry("01")),
                source_boundary: "01".to_string(),
                usage: mimir_types::Usage::default(),
                messages: Vec::new(),
            },
        ),
    ]);
    assert!(validate_canonical_transcript(&transcript).is_err());
}
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one scenario proves operational state survives compaction end to end"
)]
fn compaction_keeps_operational_state_in_reducers_and_out_of_model_messages() {
    let mode = SessionMode::Build;
    let plan = SessionPlanLifecycle {
        artifact: PlanArtifactIdentity::new("secret-plan-id", "active", "active plan"),

        status: PlanLifecycleStatus::ReviewPending,
        fingerprint: String::new(),
        markdown: None,
    };
    let pending = SessionPromptCommand {
        command_id: "secret-command-id".to_string(),
        status: PromptCommandStatus::Queued,
        text: "queued follow-up".to_string(),
        references: Vec::new(),
        skills: Vec::new(),
        subagents: Vec::new(),
        subagent_completions: Vec::new(),
        plugin_notices: Vec::new(),
        images: Vec::new(),
        prompt_intent: PromptIntent::Continue,
        task_intent: TaskIntent::Task,
        submission_key: None,
    };
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("completed request")),
        message_entry("02", Some("01"), Message::assistant("completed answer")),
        SessionEntry::new_mode(
            "mode-entry-secret".to_string(),
            Some("02".to_string()),
            "2026-06-24T12:00:03.000Z".to_string(),
            mode,
        ),
        SessionEntry::new_file_context(
            "file-entry-secret".to_string(),
            Some("mode-entry-secret".to_string()),
            "2026-06-24T12:00:04.000Z".to_string(),
            SessionFileContextRecord {
                path: "src/active.rs".to_string(),
                content_fingerprint: "secret-content-fingerprint".to_string(),
                source: SessionFileContextSource::ReadTool,
                observed_at: "2026-06-24T12:00:04.000Z".to_string(),
                requires_reread: false,
            },
        ),
        SessionEntry::new_plan_lifecycle(
            "plan-entry-secret".to_string(),
            Some("file-entry-secret".to_string()),
            "2026-06-24T12:00:05.000Z".to_string(),
            plan.clone(),
        ),
        SessionEntry::new_prompt_command(
            "prompt-entry-secret".to_string(),
            Some("plan-entry-secret".to_string()),
            "2026-06-24T12:00:06.000Z".to_string(),
            pending.clone(),
        ),
        SessionEntry::new_compaction(
            "compact-1".to_string(),
            Some("prompt-entry-secret".to_string()),
            "2026-06-24T12:00:07.000Z".to_string(),
            SessionCompaction {
                trigger: SessionCompactionTrigger::Manual,
                source_revision: SessionRevision::new(
                    6,
                    SessionRevisionLeaf::entry("prompt-entry-secret"),
                ),
                source_boundary: "02".to_string(),
                usage: mimir_types::Usage::default(),
                messages: vec![Message::user(
                    "History processor:\noperational facts omitted",
                )],
            },
        ),
    ]);

    let snapshot = SessionProjectionSnapshot::from_transcript(
        "session-a",
        7,
        &transcript,
        &SessionLeafTarget::Default,
    )
    .expect("compacted state should project");

    assert_eq!(snapshot.mode, Some(mode));
    assert_eq!(snapshot.plan_lifecycle, Some(plan));
    assert_eq!(snapshot.pending_prompt_commands, vec![pending]);
    assert_eq!(snapshot.file_context_records.len(), 1);
    assert_eq!(snapshot.file_context_records[0].path, "src/active.rs");
    assert_eq!(
        snapshot.file_context_records[0].content_fingerprint,
        "secret-content-fingerprint"
    );
    let model_text = snapshot
        .model_messages
        .iter()
        .map(Message::model_text)
        .collect::<Vec<_>>()
        .join("\n");
    for hidden in [
        "mode-entry-secret",
        "file-entry-secret",
        "plan-entry-secret",
        "prompt-entry-secret",
        "secret-plan-id",
        "secret-tool-id",
        "secret-command-id",
        "secret-content-fingerprint",
    ] {
        assert!(!model_text.contains(hidden), "model leaked {hidden}");
    }
}

#[test]
fn unfinished_latest_run_blocks_terminal_run_checkpoint() {
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("completed task")),
        message_entry("02", Some("01"), Message::assistant("completed answer")),
        SessionEntry::new_run_lifecycle(
            "03".to_string(),
            Some("02".to_string()),
            "2026-06-24T12:00:03.000Z".to_string(),
            run_lifecycle("run-completed", RunLifecycleStatus::Completed),
        ),
        message_entry("04", Some("03"), Message::user("unfinished task")),
        SessionEntry::new_run_lifecycle(
            "05".to_string(),
            Some("04".to_string()),
            "2026-06-24T12:00:05.000Z".to_string(),
            run_lifecycle("run-unfinished", RunLifecycleStatus::Started),
        ),
        message_entry("06", Some("05"), Message::assistant("partial work")),
    ]);

    let snapshot = SessionProjectionSnapshot::from_transcript(
        "session-a",
        6,
        &transcript,
        &SessionLeafTarget::Default,
    )
    .expect("unfinished run should project without becoming checkpoint eligible");

    assert!(snapshot.latest_terminal_run.is_none());
    assert_eq!(
        snapshot.run_lifecycle.map(|run| run.run_id),
        Some("run-unfinished".to_string())
    );
}

#[test]
fn cancelled_run_is_a_checkpoint_boundary() {
    for status in [
        RunLifecycleStatus::Cancelled,
        RunLifecycleStatus::Interrupted,
        RunLifecycleStatus::Errored,
    ] {
        let transcript = transcript(vec![
            message_entry("01", None, Message::user("completed task")),
            message_entry("02", Some("01"), Message::assistant("completed answer")),
            SessionEntry::new_run_lifecycle(
                "03".to_string(),
                Some("02".to_string()),
                "2026-06-24T12:00:03.000Z".to_string(),
                run_lifecycle("run-completed", RunLifecycleStatus::Completed),
            ),
            message_entry("04", Some("03"), Message::user("later task")),
            SessionEntry::new_run_lifecycle(
                "05".to_string(),
                Some("04".to_string()),
                "2026-06-24T12:00:05.000Z".to_string(),
                run_lifecycle("run-later", RunLifecycleStatus::Started),
            ),
            message_entry("06", Some("05"), Message::assistant("partial work")),
            SessionEntry::new_run_lifecycle(
                "07".to_string(),
                Some("06".to_string()),
                "2026-06-24T12:00:07.000Z".to_string(),
                run_lifecycle("run-later", status),
            ),
        ]);
        let terminal = SessionProjectionSnapshot::from_transcript(
            "session-a",
            7,
            &transcript,
            &SessionLeafTarget::Default,
        )
        .expect("terminal run should project")
        .latest_terminal_run
        .unwrap_or_else(|| panic!("{status:?} run must be a checkpoint boundary"));

        assert_eq!(terminal.status, status);
        assert_eq!(terminal.source_boundary, "06");
        assert_eq!(
            terminal.observation_messages,
            [Message::assistant("partial work")],
            "{status:?} run keeps only its own tail"
        );
    }
}

fn tool_call_message(calls: &[(&str, &str)]) -> Message {
    Message::assistant_blocks(
        calls
            .iter()
            .map(|(id, name)| mimir_types::ContentBlock::ToolCall {
                raw_arguments: None,
                invocation: None,
                id: (*id).to_string(),
                name: (*name).to_string(),
                arguments: serde_json::json!({}),
                provider_data: serde_json::Value::Null,
                provider_metadata: mimir_types::ProviderMetadata::default(),
            })
            .collect(),
    )
}

fn selected_observations(messages: Vec<Message>) -> Vec<Message> {
    let mut parent_id = None;
    let entries = messages
        .into_iter()
        .enumerate()
        .map(|(index, message)| {
            let id = format!("message-{index}");
            let entry = SessionEntry::new_message(
                id.clone(),
                parent_id.clone(),
                "2026-06-24T12:00:00.000Z".to_string(),
                message,
            );
            parent_id = Some(id);
            entry
        })
        .collect::<Vec<_>>();
    snapshot::observation_messages(&entries.iter().collect::<Vec<_>>())
}

#[test]
fn observation_tail_selects_zero_one_or_two_plain_assistant_units() {
    assert!(selected_observations(vec![Message::user("request")]).is_empty());
    assert_eq!(
        selected_observations(vec![Message::assistant("one")]),
        [Message::assistant("one")]
    );
    assert_eq!(
        selected_observations(vec![
            Message::assistant("old"),
            Message::assistant("middle"),
            Message::assistant("new"),
        ]),
        [Message::assistant("middle"), Message::assistant("new")]
    );
}

#[test]
fn observation_tail_keeps_complete_single_and_parallel_tool_units_exactly() {
    let single_call = tool_call_message(&[("call-a", "shell")]);
    let single_result = Message::tool_result("call-a", "shell", "single result", false);
    let parallel_call = tool_call_message(&[("call-b", "read_file"), ("call-c", "shell")]);
    let result_c = Message::tool_result("call-c", "shell", "third", false);
    let result_b = Message::tool_result("call-b", "read_file", "second", false);

    assert_eq!(
        selected_observations(vec![
            single_call.clone(),
            single_result.clone(),
            parallel_call.clone(),
            result_c.clone(),
            result_b.clone(),
        ]),
        [
            single_call,
            single_result,
            parallel_call,
            result_c,
            result_b
        ]
    );
}

#[test]
fn observation_tail_takes_two_units_before_filtering_without_backfill() {
    let incomplete = tool_call_message(&[("missing", "shell")]);
    assert_eq!(
        selected_observations(vec![
            Message::assistant("older"),
            incomplete,
            Message::assistant("newest"),
        ]),
        [Message::assistant("newest")]
    );
}

#[test]
fn observation_tail_rejects_incomplete_and_orphan_tool_exchanges() {
    assert!(selected_observations(vec![tool_call_message(&[("expected", "shell")])]).is_empty());
    assert!(
        selected_observations(vec![
            tool_call_message(&[("expected", "shell")]),
            Message::tool_result("orphan", "shell", "wrong result", false),
        ])
        .is_empty()
    );
    assert!(
        selected_observations(vec![
            Message::assistant("plain"),
            Message::tool_result("orphan", "shell", "wrong result", false),
        ])
        .is_empty()
    );
}

#[test]
fn observation_tail_rejects_parallel_tool_exchange_with_mismatched_result_name() {
    assert!(
        selected_observations(vec![
            tool_call_message(&[("read", "read_file"), ("shell", "shell")]),
            Message::tool_result("shell", "shell", "shell result", false),
            Message::tool_result("read", "shell", "wrong tool name", false),
        ])
        .is_empty()
    );
}

#[test]
fn terminal_run_exposes_selected_observation_messages_and_boundary() {
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("new task")),
        SessionEntry::new_run_lifecycle(
            "02".to_string(),
            Some("01".to_string()),
            "2026-06-24T12:00:02.000Z".to_string(),
            run_lifecycle("run-a", RunLifecycleStatus::Started),
        ),
        message_entry("03", Some("02"), Message::assistant("first")),
        message_entry("04", Some("03"), Message::assistant("second")),
        SessionEntry::new_run_lifecycle(
            "05".to_string(),
            Some("04".to_string()),
            "2026-06-24T12:00:05.000Z".to_string(),
            run_lifecycle("run-a", RunLifecycleStatus::Completed),
        ),
    ]);

    let completed = SessionProjectionSnapshot::from_transcript(
        "session-a",
        5,
        &transcript,
        &SessionLeafTarget::Default,
    )
    .expect("completed run should project")
    .latest_terminal_run
    .expect("completed run should be checkpoint eligible");

    assert_eq!(completed.status, RunLifecycleStatus::Completed);
    assert_eq!(completed.source_boundary, "04");
    assert_eq!(
        completed.observation_messages,
        [Message::assistant("first"), Message::assistant("second")]
    );
}

#[test]
fn plugin_snapshot_spans_saved_before_decoration_still_load() {
    let span: PluginSnapshotSpan =
        serde_json::from_str(r#"{"text":"old","tone":"muted","emphasis":"plain"}"#).unwrap();
    assert!(!span.italic && !span.underline && span.link.is_none());
    let saved = serde_json::to_string(&span).unwrap();
    assert!(
        !saved.contains("italic") && !saved.contains("link"),
        "{saved}"
    );
}
