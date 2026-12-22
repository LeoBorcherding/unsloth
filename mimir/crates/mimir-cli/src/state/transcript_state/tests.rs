use mimir_agent::events::{StreamEvent, ToolResultCompaction, ToolResultCompactionStage};
use mimir_tools::{ToolDisplayKind, ToolOutputProfile, ToolPresentation};

use crate::state::ToolStatus;

use super::*;

#[test]
fn inspect_completion_replaces_missing_or_cached_command_with_authoritative_metadata() {
    use mimir_tools::Tool;
    use serde_json::json;
    for cached in [None, Some("old command")] {
        let mut transcript = TranscriptState::default();
        let input = json!({"action": "inspect", "session_id": 4242});
        transcript.start_tool(started(
            "inspect",
            "shell",
            &input,
            mimir_tools::shell::ShellTool.presentation(&input),
        ));
        if let TurnPart::Tool(tool) = &mut transcript.progressing.parts[0] {
            tool.input.command = cached.map(str::to_string);
        }
        let mut result = finished(
            "inspect",
            "shell",
            "done",
            false,
            ToolPresentation::new(ToolDisplayKind::Shell, "Inspected command"),
        );
        result.details["shell_execution"] =
            json!({"command": "printf authoritative", "sessionId": 4242});
        assert!(transcript.finish_tool(&result));
        let tool = tool_part(&transcript.progressing_parts()[0]);
        assert_eq!(tool.input.command.as_deref(), Some("printf authoritative"));
        assert_eq!(tool.status, ToolStatus::Done);
        assert_eq!(tool.presentation.title, "Inspected command");
        assert_eq!(transcript.progressing_parts().len(), 1);
    }
}

fn update_live_subagent(
    transcript: &mut TranscriptState,
    parent_tool_call_id: Option<&str>,
    output: &str,
    run: &mimir_types::SubagentRunPresentation,
) -> bool {
    transcript
        .update_live_subagent(
            parent_tool_call_id,
            output,
            run,
            SubagentAnimationOwner::Inline,
        )
        .changed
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

fn started(
    id: &str,
    name: &str,
    input: &serde_json::Value,
    presentation: ToolPresentation,
) -> ToolStartedUpdate {
    let mut update = ToolStartedUpdate::from_arguments(id, name, input, presentation);
    update.invocation_id = Some(id.into());
    update
}

fn finished(
    id: &str,
    name: &str,
    output: &str,
    is_error: bool,
    presentation: ToolPresentation,
) -> FinishedTool {
    crate::state::finished_tool_for_test(
        id,
        name,
        output,
        is_error,
        ToolOutputProfile::default(),
        presentation,
        None,
    )
}

fn stream_text(transcript: &mut TranscriptState, index: usize, text: &str) {
    transcript.apply_stream_event(&StreamEvent::TextDelta {
        index,
        text: text.to_string(),
    });
}

#[test]
fn model_attempt_reset_after_history_replacement_discards_old_checkpoint() {
    let mut transcript = TranscriptState::default();
    stream_text(&mut transcript, 0, "earlier round");
    transcript.begin_model_attempt();
    stream_text(&mut transcript, 1, "failed attempt");

    transcript.replace_history(&[Message::assistant("durable answer")]);
    transcript.reset_model_attempt();
    assert_eq!(transcript.turns.len(), 1);
    assert_eq!(transcript.turns[0].text_content(), "durable answer");
    assert!(transcript.progressing_parts().is_empty());

    transcript.begin_model_attempt();
    stream_text(&mut transcript, 0, "fresh attempt");
    assert_eq!(transcript.progressing_parts().len(), 1);
    assert!(
        matches!(&transcript.progressing_parts()[0], TurnPart::Text(text) if text.content() == "fresh attempt")
    );
}

#[test]
fn model_attempt_reset_preserves_independent_tool_identity_and_progress() {
    let mut transcript = TranscriptState::default();
    stream_text(&mut transcript, 0, "earlier round");
    transcript.begin_model_attempt();
    stream_text(&mut transcript, 1, "failed attempt");
    let presentation = ToolPresentation::new(ToolDisplayKind::Mcp, "Independent work");
    let start = started(
        "independent",
        "mcp",
        &serde_json::json!({}),
        presentation.clone(),
    );
    assert!(transcript.start_tool(start.clone()));
    assert!(transcript.update_tool_progress("independent", "in progress"));
    stream_text(&mut transcript, 2, "also discarded");

    transcript.reset_model_attempt();
    assert_eq!(transcript.progressing_parts().len(), 2);
    assert!(
        matches!(&transcript.progressing_parts()[0], TurnPart::Text(text) if text.content() == "earlier round")
    );
    let tool = tool_part(&transcript.progressing_parts()[1]);
    assert_eq!(tool.id, "independent");
    assert_eq!(tool.status, ToolStatus::Running);
    assert_eq!(tool.output(), Some("in progress".into()));
    assert!(!transcript.start_tool(start));
    // A repeated reset must preserve the same independent work too.
    transcript.reset_model_attempt();
    assert_eq!(transcript.progressing_parts().len(), 2);
    assert!(transcript.finish_tool(&finished(
        "independent",
        "mcp",
        "complete",
        false,
        presentation
    )));
    assert_eq!(
        tool_part(&transcript.progressing_parts()[1]).status,
        ToolStatus::Done
    );
    assert_eq!(
        tool_part(&transcript.progressing_parts()[1]).output(),
        Some("complete".into())
    );
    stream_text(&mut transcript, 1, "successful retry");
    assert_eq!(transcript.progressing_parts().len(), 3);
    assert!(
        matches!(&transcript.progressing_parts()[2], TurnPart::Text(text) if text.content() == "successful retry")
    );
}

#[test]
fn model_attempt_reset_preserves_concurrent_subagent_completion() {
    let mut transcript = TranscriptState::default();
    transcript.start_tool(started(
        "agent-call",
        "agent",
        &serde_json::json!({
            "agent": "explore",
            "brief": {"objective": "Inspect auth"},
            "description": "Find auth files",
            "run_in_background": true
        }),
        ToolPresentation::new(ToolDisplayKind::Agent, "Explore project"),
    ));
    transcript.finish_tool(&finished(
        "agent-call",
        "agent",
        "Subagent started in background.",
        false,
        ToolPresentation::new(ToolDisplayKind::Agent, "Explore project"),
    ));
    let mut run = mimir_types::SubagentRunPresentation::new(
        "agent-1",
        "explore",
        "Find auth files",
        mimir_types::SubagentRunStatus::Running,
    );
    run.background = true;
    assert!(update_live_subagent(
        &mut transcript,
        Some("agent-call"),
        "searching…",
        &run,
    ));

    transcript.begin_model_attempt();
    stream_text(&mut transcript, 0, "discard me");
    let mut completed = run;
    completed.status = mimir_types::SubagentRunStatus::Completed;
    transcript.push_subagent_completion(mimir_types::PromptCommandSubagentCompletion::from_run(
        completed.clone(),
        "done",
    ));
    transcript.reset_model_attempt();

    assert_eq!(transcript.progressing_parts().len(), 2);
    let tool = tool_part(&transcript.progressing_parts()[0]);
    assert_eq!(tool.presentation.subagent.as_ref(), Some(&completed));
    assert_eq!(tool.output(), Some("searching…".into()));
    assert!(
        matches!(&transcript.progressing_parts()[1], TurnPart::SubagentNotice(super::super::SubagentNotice::Completion { completion, delivered: true, .. }) if completion.result_preview == "done")
    );
}

#[test]
fn subagent_clock_only_ticks_do_not_advance_progress_generation() {
    let mut transcript = TranscriptState::default();
    transcript.start_tool(started(
        "wait-call",
        "agent",
        &serde_json::json!({
            "agent": "explore",
            "brief": {"objective": "Find auth files"},
            "description": "Find auth files",
            "run_in_background": true
        }),
        ToolPresentation::new(ToolDisplayKind::Agent, "Explore project"),
    ));
    let mut run = mimir_types::SubagentRunPresentation::new(
        "agent-1",
        "explore",
        "Find auth files",
        mimir_types::SubagentRunStatus::Running,
    );
    run.background = true;
    run.elapsed_ms = 100;
    run.remaining_ms = Some(30_000);
    assert!(update_live_subagent(
        &mut transcript,
        Some("wait-call"),
        "3 turns · 2 tools\n⎿ searching…",
        &run,
    ));
    let generation = transcript.progressing_generation();

    let mut boundary_work = Vec::new();
    for tick in 1..=10_000_u64 {
        run.elapsed_ms = tick * 100;
        run.remaining_ms = Some(30_000_u64.saturating_sub(tick * 2));
        let before = transcript.progressing_generation();
        let changed = update_live_subagent(
            &mut transcript,
            None,
            "3 turns · 2 tools\n⎿ searching…",
            &run,
        );
        if tick == 1 || tick == 10_000 {
            boundary_work.push((changed, transcript.progressing_generation() - before));
        }
    }

    assert_eq!(boundary_work, [(false, 0), (false, 0)]);
    assert_eq!(transcript.progressing_generation(), generation);
    let tool = tool_part(&transcript.progressing_parts()[0]);
    assert_eq!(
        tool.presentation
            .subagent
            .as_ref()
            .expect("presentation remains available")
            .elapsed_ms,
        100
    );

    run.tool_uses = 3;
    assert!(update_live_subagent(
        &mut transcript,
        None,
        "3 turns · 3 tools\n⎿ searching…",
        &run,
    ));
    assert_eq!(transcript.progressing_generation(), generation + 1);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
fn continued_agent_progress_updates_the_latest_attempt_card() {
    let mut transcript = TranscriptState::default();
    let mut initial = mimir_types::SubagentRunPresentation::new(
        "agent-1",
        "explore",
        "Inspect auth",
        mimir_types::SubagentRunStatus::Completed,
    );
    initial.attempt = Some(1);
    initial.tool_uses = 2;
    let launch_input = serde_json::json!({
        "operation": {"kind": "launch", "agent": "explore"},
        "brief": {"objective": "Inspect auth"},
        "description": "Inspect auth",
        "run_in_background": false
    });
    transcript.start_tool(started(
        "launch-call",
        "agent",
        &launch_input,
        ToolPresentation::new(ToolDisplayKind::Agent, "Explore project")
            .with_subagent(initial.clone()),
    ));
    transcript.finish_tool(&finished(
        "launch-call",
        "agent",
        "Initial result",
        false,
        ToolPresentation::new(ToolDisplayKind::Agent, "Explore project")
            .with_subagent(initial.clone()),
    ));
    assert!(transcript.commit_assistant());

    let mut stale = initial.clone();
    stale.description = "Verify auth".to_string();
    stale.attempt = Some(1);
    stale.continued = true;
    let continuation_input = serde_json::json!({
        "operation": {"kind": "continue", "handle": "agent-1"},
        "brief": {"objective": "Verify auth"},
        "description": "Verify auth",
        "run_in_background": false
    });
    transcript.start_tool(started(
        "continue-call",
        "agent",
        &continuation_input,
        ToolPresentation::new(ToolDisplayKind::Agent, "Explore project").with_subagent(stale),
    ));

    let mut running = mimir_types::SubagentRunPresentation::new(
        "agent-1",
        "explore",
        "Verify auth",
        mimir_types::SubagentRunStatus::Running,
    );
    running.attempt = Some(2);
    running.continued = true;
    running.tool_uses = 3;
    assert!(update_live_subagent(
        &mut transcript,
        Some("continue-call"),
        "3 tools\n⎿ testing…",
        &running,
    ));

    let historical = tool_part(&transcript.turns[0].parts[0]);
    assert_eq!(historical.presentation.subagent.as_ref(), Some(&initial));
    assert_eq!(historical.output(), Some("Initial result".into()));

    assert_eq!(
        historical.subagent_animation_owner(),
        SubagentAnimationOwner::None
    );

    let latest = tool_part(&transcript.progressing_parts()[0]);
    assert_eq!(latest.presentation.subagent.as_ref(), Some(&running));
    assert_eq!(latest.output(), Some("3 tools\n⎿ testing…".into()));
    assert_eq!(
        latest.subagent_animation_owner(),
        SubagentAnimationOwner::Inline
    );

    let mut completed = running.clone();
    completed.status = mimir_types::SubagentRunStatus::Completed;
    transcript.push_subagent_completion(mimir_types::PromptCommandSubagentCompletion::from_run(
        completed.clone(),
        "Verification complete",
    ));

    let historical = tool_part(&transcript.turns[0].parts[0]);
    assert_eq!(historical.presentation.subagent.as_ref(), Some(&initial));
    assert_eq!(historical.output(), Some("Initial result".into()));

    assert_eq!(
        historical.subagent_animation_owner(),
        SubagentAnimationOwner::None
    );
    let latest = tool_part(&transcript.progressing_parts()[0]);
    assert_eq!(latest.presentation.subagent.as_ref(), Some(&completed));
    assert_eq!(latest.output(), Some("3 tools\n⎿ testing…".into()));
    assert_eq!(
        latest.subagent_animation_owner(),
        SubagentAnimationOwner::None
    );
    assert!(
        transcript.finish_tool(&finished(
            "continue-call",
            "agent",
            "Verification complete",
            false,
            ToolPresentation::new(ToolDisplayKind::Agent, "Explore project")
                .with_subagent(completed.clone()),
        ))
    );
    assert!(transcript.commit_assistant());

    transcript.start_tool(started(
        "control-call",
        "send_subagent_message",
        &serde_json::json!({
            "agent_id": "agent-1",
            "message": "Check one more edge"
        }),
        ToolPresentation::new(ToolDisplayKind::Agent, "Explore project")
            .with_subagent(completed.clone()),
    ));
    assert!(transcript.finish_tool(&finished(
        "control-call",
        "send_subagent_message",
        "Subagent 'agent-1' is not running",
        true,
        ToolPresentation::new(ToolDisplayKind::Agent, "Explore project").with_subagent(completed),
    )));

    let historical = tool_part(&transcript.turns[0].parts[0]);
    assert!(!historical.subagent_steered);
    let continuation = tool_part(&transcript.turns[1].parts[0]);
    assert!(!continuation.subagent_steered);
    let control = tool_part(&transcript.progressing_parts()[0]);
    assert!(!control.subagent_folded);
    assert_eq!(control.status, ToolStatus::Error);
    assert!(control.output().unwrap().contains("not running"));
}

#[test]
fn background_continuation_animates_only_the_latest_attempt() {
    let mut transcript = TranscriptState::default();
    let mut historical = mimir_types::SubagentRunPresentation::new(
        "agent-background",
        "explore",
        "Inspect background work",
        mimir_types::SubagentRunStatus::Completed,
    );
    historical.background = true;
    transcript.start_tool(started(
        "background-launch",
        "agent",
        &serde_json::json!({
            "operation": {"kind": "launch", "agent": "explore"},
            "brief": {"objective": "Inspect background work"},
            "description": "Inspect background work",
            "run_in_background": true
        }),
        ToolPresentation::new(ToolDisplayKind::Agent, "Explore project")
            .with_subagent(historical.clone()),
    ));
    transcript.finish_tool(&finished(
        "background-launch",
        "agent",
        "Initial result",
        false,
        ToolPresentation::new(ToolDisplayKind::Agent, "Explore project")
            .with_subagent(historical.clone()),
    ));
    assert!(transcript.commit_assistant());

    let mut running = historical.clone();
    running.description = "Verify background work".to_string();
    running.status = mimir_types::SubagentRunStatus::Running;
    running.continued = true;
    transcript.start_tool(started(
        "background-continue",
        "agent",
        &serde_json::json!({
            "operation": {"kind": "continue", "handle": "agent-background"},
            "brief": {"objective": "Verify background work"},
            "description": "Verify background work",
            "run_in_background": true
        }),
        ToolPresentation::new(ToolDisplayKind::Agent, "Explore project")
            .with_subagent(running.clone()),
    ));
    assert!(update_live_subagent(
        &mut transcript,
        Some("background-continue"),
        "1 tool\n⎿ verifying…",
        &running,
    ));

    let historical = tool_part(&transcript.turns[0].parts[0]);
    assert_eq!(
        historical.subagent_animation_owner(),
        SubagentAnimationOwner::None
    );
    assert_eq!(
        historical
            .presentation
            .subagent
            .as_ref()
            .map(|run| run.status),
        Some(mimir_types::SubagentRunStatus::Completed)
    );
    let latest = tool_part(&transcript.progressing_parts()[0]);
    assert_eq!(
        latest.subagent_animation_owner(),
        SubagentAnimationOwner::Inline
    );
    assert_eq!(latest.presentation.subagent.as_ref(), Some(&running));
    assert!(running.background);
}

#[test]
fn streamed_tool_blocks_leave_text_indexes_and_thinking_untouched() {
    let mut transcript = TranscriptState::default();
    transcript.apply_stream_event(&StreamEvent::ThinkingDelta {
        index: 0,
        thinking: "reasoning".into(),
        kind: ThinkingKind::Hidden,
    });
    transcript.apply_stream_event(&StreamEvent::TextDelta {
        index: 1,
        text: "before".into(),
    });
    assert!(
        !transcript.apply_stream_event(&StreamEvent::ContentBlockStart {
            index: 2,
            block_type: "tool_use".into(),
            id: Some("read-1".into()),
            name: Some("read_file".into()),
            presentation: Some(ToolPresentation::new(
                ToolDisplayKind::FileRead,
                "Read source"
            )),
            provider_data: serde_json::Value::Null,
        })
    );
    assert!(
        !transcript.apply_stream_event(&StreamEvent::InputJsonDelta {
            index: 2,
            partial_json: r#"{"paths":["src/lib.rs"]}"#.into(),
        })
    );
    assert!(!transcript.apply_stream_event(&StreamEvent::ContentBlockStop { index: 2 }));
    assert!(transcript.progressing.active_thinking().is_some());
    assert_eq!(transcript.progressing.parts.len(), 2);
    assert_eq!(transcript.progressing.stream_blocks.len(), 2);
    transcript.apply_stream_event(&StreamEvent::TextDelta {
        index: 1,
        text: " after".into(),
    });
    assert_eq!(
        transcript.progressing.parts[1],
        TurnPart::Text("before after".into())
    );
    assert!(transcript.apply_stream_event(&StreamEvent::ContentBlockStop { index: 0 }));
    assert!(transcript.progressing.active_thinking().is_none());
}

#[test]
fn stream_text_and_thinking_blocks_commit_without_empty_placeholders() {
    let mut transcript = TranscriptState::default();

    assert!(
        transcript.apply_stream_event(&StreamEvent::ContentBlockStart {
            index: 0,
            block_type: "thinking".to_string(),
            id: None,
            name: None,
            presentation: None,
            provider_data: serde_json::Value::Null,
        })
    );
    assert!(
        !transcript.apply_stream_event(&StreamEvent::ContentBlockStart {
            index: 1,
            block_type: "text".to_string(),
            id: None,
            name: None,
            presentation: None,
            provider_data: serde_json::Value::Null,
        })
    );
    assert!(transcript.apply_stream_event(&StreamEvent::TextDelta {
        index: 1,
        text: "answer".to_string(),
    }));

    assert!(transcript.commit_assistant());

    assert_eq!(transcript.turns.len(), 1);
    assert_eq!(
        transcript.turns[0].parts,
        vec![TurnPart::Text("answer".into())]
    );
}

#[test]
fn tool_compaction_updates_progressing_then_ready_tool_by_id() {
    let mut transcript = TranscriptState::default();
    transcript.start_tool(started(
        "tool-1",
        "Read",
        &serde_json::json!({ "file_path": "src/main.rs" }),
        ToolPresentation::new(ToolDisplayKind::FileRead, "Read source"),
    ));
    let compaction = ToolResultCompaction::new(
        ToolResultCompactionStage::OutputCap,
        "Read",
        100,
        20,
        "generic-char-cap",
        "source",
    )
    .with_tool_call_id("tool-1");

    assert!(transcript.apply_tool_result_compaction(compaction.clone()));
    assert_eq!(
        tool_part(&transcript.progressing_parts()[0])
            .model_compactions
            .len(),
        1
    );

    assert!(transcript.commit_assistant());
    assert!(transcript.apply_tool_result_compaction(compaction));
    assert_eq!(
        tool_part(&transcript.turns[0].parts[0])
            .model_compactions
            .len(),
        1
    );
}

#[test]
fn finish_without_start_records_lifecycle_error() {
    let mut transcript = TranscriptState::default();

    assert!(transcript.finish_tool(&finished(
        "orphan-tool",
        "shell",
        "provider reported success",
        false,
        ToolPresentation::new(ToolDisplayKind::Shell, "Run shell"),
    )));

    let tool = tool_part(&transcript.progressing_parts()[0]);
    assert_eq!(tool.status, ToolStatus::Error);
    assert!(
        tool.output()
            .is_some_and(|output| output.contains("without a matching start"))
    );
    assert!(
        !tool
            .output()
            .unwrap_or_default()
            .contains("provider reported success")
    );
}

#[test]
fn provisional_completion_ignores_empty_id_and_canonical_finish_hydrates() {
    let mut transcript = TranscriptState::default();

    transcript.start_tool(started(
        "",
        "Grep",
        &serde_json::json!({ "query": "needle" }),
        ToolPresentation::new(ToolDisplayKind::FileContentSearch, "Search source"),
    ));

    assert!(!transcript.update_tool_completion_status("", false));
    let tool = tool_part(&transcript.progressing_parts()[0]);
    assert_eq!(tool.status, ToolStatus::Running);

    assert!(transcript.finish_tool(&finished(
        "",
        "Grep",
        "canonical result",
        false,
        ToolPresentation::new(ToolDisplayKind::FileContentSearch, "Search source"),
    )));
    let tool = tool_part(&transcript.progressing_parts()[0]);
    assert_eq!(tool.status, ToolStatus::Done);
    assert_eq!(tool.output(), Some("canonical result".into()));
}

#[test]
fn provisional_completion_becomes_interrupted_when_progressing_turn_closes() {
    for (id, is_error) in [("successful-tool", false), ("failing-tool", true)] {
        let mut transcript = TranscriptState::default();
        transcript.start_tool(started(
            id,
            "search_contents_by_grep",
            &serde_json::json!({ "pattern": "needle" }),
            ToolPresentation::new(ToolDisplayKind::FileContentSearch, "Search contents"),
        ));

        assert!(transcript.update_tool_completion_status(id, is_error));
        assert!(transcript.commit_assistant());

        let tool = tool_part(&transcript.turns[0].parts[0]);
        assert_eq!(tool.status, ToolStatus::Interrupted);
        assert_eq!(
            tool.output(),
            Some("Tool interrupted before completion.".into())
        );
    }
}

fn user_request_presentation() -> ToolPresentation {
    ToolPresentation::new(ToolDisplayKind::UserRequest, "Ask user")
}

#[test]
fn user_request_finish_without_start_records_lifecycle_error() {
    let mut transcript = TranscriptState::default();

    assert!(transcript.finish_tool(&finished(
        "orphan-request",
        "ask_user",
        "provider reported success",
        false,
        user_request_presentation(),
    )));

    assert!(transcript.active_requests().is_empty());
    let tool = tool_part(&transcript.progressing_parts()[0]);
    assert_eq!(tool.status, ToolStatus::Error);
    assert_eq!(tool.presentation.display_kind, ToolDisplayKind::UserRequest);
    assert!(
        tool.output()
            .is_some_and(|output| output.contains("without a matching start"))
    );
    assert!(
        !tool
            .output()
            .unwrap_or_default()
            .contains("provider reported success")
    );
}

#[test]
fn duplicate_user_request_finish_records_lifecycle_error() {
    let mut transcript = TranscriptState::default();
    let presentation = user_request_presentation();

    assert!(transcript.start_tool(started(
        "ask-1",
        "ask_user",
        &serde_json::json!({
            "questions": [{
                "id": "proceed",
                "prompt": "Proceed?"
            }]
        }),
        presentation.clone(),
    )));
    assert!(transcript.finish_tool(&finished(
        "ask-1",
        "ask_user",
        "first completion",
        false,
        presentation.clone(),
    )));

    assert!(transcript.finish_tool(&finished(
        "ask-1",
        "ask_user",
        "duplicate provider success",
        false,
        presentation,
    )));

    assert!(transcript.active_requests().is_empty());
    let tool = tool_part(&transcript.progressing_parts()[0]);
    assert_eq!(tool.status, ToolStatus::Error);
    assert_eq!(tool.presentation.display_kind, ToolDisplayKind::UserRequest);
    assert!(
        tool.output()
            .is_some_and(|output| output.contains("without a matching start"))
    );
    assert!(
        !tool
            .output()
            .unwrap_or_default()
            .contains("duplicate provider success")
    );
}

#[test]
fn direct_shell_stream_reassembles_split_utf8_and_completion_replaces_preview() {
    let mut transcript = TranscriptState::default();
    let bytes = "a€z".as_bytes();

    transcript.begin_live_shell("printf");
    assert!(transcript.append_live_shell_output(&bytes[..2]));
    assert!(transcript.append_live_shell_output(&bytes[2..]));
    let TurnPart::Shell(shell) = &transcript.turns.last().unwrap().parts[0] else {
        panic!("expected direct shell transcript");
    };
    assert_eq!(shell.output(), "a€z");

    transcript.finish_live_shell("printf", "authoritative", false, Some(1));
    let TurnPart::Shell(shell) = &transcript.turns.last().unwrap().parts[0] else {
        panic!("expected direct shell transcript");
    };
    assert_eq!(shell.output(), "authoritative");
}

#[test]
fn late_delivery_enriches_its_attempt_without_changing_the_running_continuation() {
    use crate::state::SubagentNotice;
    let mut transcript = TranscriptState::default();
    let mut first = mimir_types::SubagentRunPresentation::new(
        "worker",
        "general-purpose",
        "Verify contracts",
        mimir_types::SubagentRunStatus::Running,
    );
    first.attempt = Some(1);
    first.background = true;
    let input = serde_json::json!({"operation":{"kind":"launch","agent":"general-purpose"},"description":"Verify contracts","run_in_background":true});
    transcript.start_tool(started(
        "launch",
        "agent",
        &input,
        ToolPresentation::new(ToolDisplayKind::Agent, "Explore project")
            .with_subagent(first.clone()),
    ));
    transcript.finish_tool(&finished(
        "launch",
        "agent",
        "Started",
        false,
        ToolPresentation::new(ToolDisplayKind::Agent, "Explore project")
            .with_subagent(first.clone()),
    ));
    assert!(transcript.commit_assistant());
    first.status = mimir_types::SubagentRunStatus::Completed;
    let mut first_completion =
        mimir_types::PromptCommandSubagentCompletion::from_run(first.clone(), "Initial preview");
    transcript.record_subagent_completion(first_completion.clone(), false);

    let mut second = first.clone();
    second.attempt = Some(2);
    second.continued = true;
    second.status = mimir_types::SubagentRunStatus::Running;
    transcript.start_tool(started(
        "continue",
        "agent",
        &input,
        ToolPresentation::new(ToolDisplayKind::Agent, "Explore project")
            .with_subagent(second.clone()),
    ));
    transcript.finish_tool(&finished(
        "continue",
        "agent",
        "Started",
        false,
        ToolPresentation::new(ToolDisplayKind::Agent, "Explore project")
            .with_subagent(second.clone()),
    ));
    first_completion.result_preview = "Exact delivered preview".into();
    transcript.push_subagent_completion(first_completion.clone());
    transcript.record_subagent_completion(first_completion, false);
    assert_eq!(
        tool_part(&transcript.progressing_parts()[0])
            .presentation
            .subagent
            .as_ref(),
        Some(&second)
    );
    assert!(
        matches!(&transcript.turns[1].parts[0], TurnPart::SubagentNotice(SubagentNotice::Completion { completion, delivered: true, .. })
        if completion.result_preview == "Exact delivered preview" && completion.run.attempt == Some(1))
    );
}

#[test]
fn explicit_retrieval_enriches_and_reuses_pending_completion() {
    use crate::state::SubagentNotice;
    let mut transcript = TranscriptState::default();
    let mut run = mimir_types::SubagentRunPresentation::new(
        "worker",
        "general-purpose",
        "Verify contracts",
        mimir_types::SubagentRunStatus::Completed,
    );
    run.attempt = Some(2);
    run.background = true;
    let mut pending = mimir_types::PromptCommandSubagentCompletion::from_run(
        run.clone(),
        "Earlier bounded preview",
    );
    pending.result_truncated = true;
    transcript.record_subagent_completion(pending, false);
    transcript.start_tool(started(
        "get",
        "get_subagent_result",
        &serde_json::json!({"agent_id":"worker"}),
        ToolPresentation::new(ToolDisplayKind::Agent, "Explore project").with_subagent(run.clone()),
    ));
    transcript.finish_tool(&finished(
        "get",
        "get_subagent_result",
        "Second result",
        false,
        ToolPresentation::new(ToolDisplayKind::Agent, "Explore project").with_subagent(run.clone()),
    ));
    assert!(
        transcript
            .progressing_parts()
            .iter()
            .any(|part| matches!(part,
                TurnPart::Tool(tool) if tool.id == "get" && tool.subagent_folded
            ))
    );
    assert!(transcript.turns.iter().flat_map(|turn| &turn.parts).any(|part| matches!(part,
        TurnPart::SubagentNotice(SubagentNotice::Completion { completion, delivered: true, .. })
        if completion.run.attempt == Some(2) && completion.result_preview == "Second result" && !completion.result_truncated
    )));
    transcript.push_subagent_completion(mimir_types::PromptCommandSubagentCompletion::from_run(
        run,
        "Second result",
    ));
    assert_eq!(
        transcript
            .turns
            .iter()
            .flat_map(|turn| &turn.parts)
            .chain(transcript.progressing_parts())
            .filter(|part| matches!(
                part,
                TurnPart::SubagentNotice(SubagentNotice::Completion { .. })
            ))
            .count(),
        1
    );
}

#[test]
fn repeated_terminal_retrievals_keep_one_completion_without_an_automatic_notice() {
    let mut transcript = TranscriptState::default();
    let mut run = mimir_types::SubagentRunPresentation::new(
        "worker",
        "explore",
        "Inspect",
        mimir_types::SubagentRunStatus::Completed,
    );
    run.attempt = Some(1);
    run.background = true;
    for (index, id) in ["first", "second", "third"].into_iter().enumerate() {
        transcript.start_tool(started(
            id,
            "get_subagent_result",
            &serde_json::json!({"agent_id":"worker"}),
            ToolPresentation::new(ToolDisplayKind::Agent, "Explore project")
                .with_subagent(run.clone()),
        ));
        transcript.finish_tool(&finished(
            id,
            "get_subagent_result",
            "Result",
            false,
            ToolPresentation::new(ToolDisplayKind::Agent, "Explore project")
                .with_subagent(run.clone()),
        ));
        assert_eq!(
            tool_part(transcript.progressing_parts().last().unwrap()).subagent_folded,
            index > 0
        );
    }
    transcript.push_subagent_completion(mimir_types::PromptCommandSubagentCompletion::from_run(
        run, "Result",
    ));
    assert_eq!(transcript.progressing_parts().len(), 3);
}
