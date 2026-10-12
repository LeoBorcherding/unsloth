use mimir_agent::events::{StreamEvent, ToolResultCompaction, ToolResultCompactionStage};
use mimir_tools::{ToolDisplayKind, ToolOutputProfile, ToolPresentation};

use std::time::Duration;

use crate::state::ToolStatus;

use super::*;

#[test]
fn pending_inputs_preserve_delivery_intent_and_default_to_realtime_follow_up() {
    use mimir_types::PromptIntent;
    let mut transcript = TranscriptState::default();
    transcript.push_pending_input("steer", "live steer");
    assert_eq!(
        transcript.pending_inputs()[0].intent(),
        PromptIntent::RealtimeFollowUp
    );
    transcript.replace_pending_inputs(vec![
        ("fresh".into(), "next turn".into(), PromptIntent::Fresh),
        (
            "steer".into(),
            "live steer".into(),
            PromptIntent::RealtimeFollowUp,
        ),
        ("fresh".into(), "duplicate".into(), PromptIntent::Ask),
    ]);
    let pending = transcript.pending_inputs();
    assert_eq!(pending.len(), 2);
    assert_eq!(pending[0].intent(), PromptIntent::Fresh);
    assert_eq!(pending[0].text(), "next turn");
    assert_eq!(pending[1].intent(), PromptIntent::RealtimeFollowUp);
    assert!(transcript.promote_pending_input("fresh"));
    assert_eq!(transcript.turns[0].text_content(), "next turn");
    assert_eq!(transcript.pending_inputs().len(), 1);
    assert_eq!(transcript.pending_inputs()[0].command_id(), "steer");
}

#[test]
fn pending_inspection_keeps_runtime_supplied_command() {
    use mimir_tools::Tool;
    let mut transcript = TranscriptState::default();
    let input =
        serde_json::json!({"action": "inspect", "session_id": 41, "command": "live command"});
    transcript.start_tool(started(
        "inspect",
        "shell",
        &input,
        mimir_tools::shell::ShellTool.presentation(&input),
    ));
    assert_eq!(
        tool_part(&transcript.progressing_parts()[0])
            .input
            .command
            .as_deref(),
        Some("live command")
    );
}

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

#[test]
fn pending_inspection_never_guesses_launch_from_historical_numeric_id() {
    use mimir_tools::Tool;
    use serde_json::json;
    let mut transcript = TranscriptState::default();
    for (id, session, command) in [
        ("first", 41, "printf '你好'\nprintf done"),
        ("newest", 42, "sleep 90"),
    ] {
        let input = json!({"command": command});
        let mut tool = ToolCall::running(
            id,
            "shell",
            &input,
            mimir_tools::shell::ShellTool.presentation(&input),
        );
        tool.status = ToolStatus::Done;
        tool.shell_execution = Some(
            serde_json::from_value(json!({"command": command, "sessionId": session})).unwrap(),
        );
        transcript.turns.push(Turn {
            role: TurnRole::Assistant,
            parts: vec![TurnPart::Tool(tool)],
        });
    }
    let input = json!({"action": "inspect", "session_id": 41});
    transcript.start_tool(started(
        "inspect",
        "shell",
        &input,
        mimir_tools::shell::ShellTool.presentation(&input),
    ));
    assert_eq!(transcript.progressing_parts().len(), 1);
    assert_eq!(
        tool_part(&transcript.progressing_parts()[0])
            .input
            .command
            .as_deref(),
        None
    );
    let input = json!({"action": "terminate", "session_id": 99});
    transcript.start_tool(started(
        "unknown",
        "shell",
        &input,
        mimir_tools::shell::ShellTool.presentation(&input),
    ));
    assert_eq!(
        tool_part(&transcript.progressing_parts()[1]).input.command,
        None
    );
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
fn details_survive_thinking_stop_and_commit_but_reset_with_history() {
    let mut transcript = TranscriptState::default();
    transcript.apply_stream_event(&StreamEvent::ThinkingDelta {
        index: 0,
        thinking: "raw reasoning".to_string(),
        kind: mimir_types::ThinkingKind::Hidden,
    });
    assert!(!transcript.details());

    let generations = (
        transcript.transcript_generation(),
        transcript.progressing_generation(),
    );
    transcript.toggle_details();
    assert!(transcript.details());
    assert!(transcript.transcript_generation() > generations.0);
    assert!(transcript.progressing_generation() > generations.1);
    transcript.apply_stream_event(&StreamEvent::ContentBlockStop { index: 0 });
    assert!(transcript.commit_assistant());
    assert!(transcript.details());

    transcript.replace_history(&[Message::assistant_blocks(vec![
        mimir_types::ContentBlock::Thinking {
            thinking: "restored reasoning".to_string(),
            signature: String::new(),
            kind: mimir_types::ThinkingKind::Hidden,
            duration_ms: 1_000,
            provider_metadata: mimir_types::ProviderMetadata::default(),
        },
    ])]);
    assert!(!transcript.details());
    transcript.toggle_details();
    assert!(transcript.details());
}

#[test]
fn commit_drops_brief_empty_thinking_and_unfinished_placeholder() {
    let mut stopped = TranscriptState::default();
    stopped.apply_stream_event(&StreamEvent::ContentBlockStart {
        index: 0,
        block_type: "thinking".to_string(),
        id: None,
        name: None,
        presentation: None,
        provider_data: serde_json::Value::Null,
    });
    stopped.apply_stream_event(&StreamEvent::ContentBlockStop { index: 0 });
    stream_text(&mut stopped, 1, "answer");
    assert!(stopped.commit_assistant());
    assert!(
        stopped.turns[0]
            .parts
            .iter()
            .all(|part| !matches!(part, TurnPart::Thinking(_))),
        "stopped empty sub-second thinking is noise"
    );

    let mut unfinished = TranscriptState::default();
    unfinished.apply_stream_event(&StreamEvent::ContentBlockStart {
        index: 0,
        block_type: "thinking".to_string(),
        id: None,
        name: None,
        presentation: None,
        provider_data: serde_json::Value::Null,
    });
    assert!(!unfinished.commit_assistant());
    assert!(unfinished.turns.is_empty());
}

#[test]
fn late_thinking_starts_its_visible_timer_at_zero_without_losing_reasoning_time() {
    for kind in [ThinkingKind::Hidden, ThinkingKind::Summary] {
        for explicit_start in [false, true] {
            let mut transcript = TranscriptState::default();
            transcript.begin_model_request();
            transcript.progressing.clock_origin =
                Instant::now().checked_sub(Duration::from_secs(10));
            if explicit_start {
                transcript.apply_stream_event(&StreamEvent::ContentBlockStart {
                    index: 0,
                    block_type: "thinking".into(),
                    id: None,
                    name: None,
                    presentation: None,
                    provider_data: serde_json::Value::Null,
                });
            }
            transcript.apply_stream_event(&StreamEvent::ThinkingDelta {
                index: 0,
                thinking: "reasoning arrives late".into(),
                kind,
            });
            assert_eq!(
                transcript.active_thinking_elapsed_secs(),
                Some(0),
                "the newly visible {kind:?} header must not start ten seconds old"
            );
            transcript.apply_stream_event(&StreamEvent::ContentBlockStop { index: 0 });
            assert!(transcript.commit_assistant());
            let TurnPart::Thinking(thinking) = &transcript.turns[0].parts[0] else {
                panic!("committed reasoning");
            };
            assert!(thinking.duration_ms() >= 10_000);
            assert_eq!(thinking.kind, kind);
            assert_eq!(thinking.content, "reasoning arrives late");
        }
    }
}

#[test]
fn live_thinking_is_timed_from_the_model_request_not_its_first_delta() {
    let mut transcript = TranscriptState::default();
    transcript.begin_model_request();
    // The model reasoned for four seconds before its summary streamed in one burst.
    transcript.progressing.clock_origin =
        std::time::Instant::now().checked_sub(Duration::from_secs(4));
    for index in [0, 1] {
        transcript.apply_stream_event(&StreamEvent::ContentBlockStart {
            index,
            block_type: "thinking".to_string(),
            id: None,
            name: None,
            presentation: None,
            provider_data: serde_json::Value::Null,
        });
        transcript.apply_stream_event(&StreamEvent::ThinkingDelta {
            index,
            thinking: "**Checking the plan**".to_string(),
            kind: ThinkingKind::Summary,
        });
        transcript.apply_stream_event(&StreamEvent::ContentBlockStop { index });
    }
    stream_text(&mut transcript, 2, "answer");
    assert!(transcript.commit_assistant());

    let durations = transcript.turns[0]
        .parts
        .iter()
        .filter_map(|part| match part {
            TurnPart::Thinking(thinking) => Some(thinking.duration_ms()),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert!(durations[0] >= 4_000, "{durations:?}");
    // The second block starts where the first ended, not at the request.
    assert!(durations[1] < 1_000, "{durations:?}");
}

#[test]
fn commit_assistant_moves_progressing_parts_to_ready_turn() {
    let mut transcript = TranscriptState::default();

    stream_text(&mut transcript, 0, "before");
    transcript.start_tool(started(
        "tool-1",
        "shell",
        &serde_json::json!({ "command": "echo ok" }),
        ToolPresentation::new(ToolDisplayKind::Shell, "Run shell"),
    ));
    transcript.finish_tool(&finished(
        "tool-1",
        "shell",
        "ok",
        false,
        ToolPresentation::new(ToolDisplayKind::Shell, "Run shell"),
    ));
    stream_text(&mut transcript, 2, "after");

    assert!(transcript.commit_assistant());

    assert!(transcript.progressing_parts().is_empty());
    assert_eq!(transcript.assistant_turn_count(), 1);
    assert_eq!(transcript.tool_count(), 1);
    assert_eq!(transcript.turns[0].role, TurnRole::Assistant);
    assert!(matches!(transcript.turns[0].parts[0], TurnPart::Text(_)));
    assert_eq!(
        tool_part(&transcript.turns[0].parts[1]).status,
        ToolStatus::Done
    );
    assert!(matches!(transcript.turns[0].parts[2], TurnPart::Text(_)));
}

#[test]
fn streamed_tool_arguments_create_no_row_until_execution() {
    let mut transcript = TranscriptState::default();
    let presentation = ToolPresentation::new(ToolDisplayKind::Shell, "Run shell");
    assert!(
        !transcript.apply_stream_event(&StreamEvent::ContentBlockStart {
            index: 0,
            block_type: "tool_use".into(),
            id: Some("tool-1".into()),
            name: Some("shell".into()),
            presentation: Some(presentation.clone()),
            provider_data: serde_json::Value::Null,
        })
    );
    assert!(transcript.progressing_parts().is_empty());
    for partial_json in ["{\"command\"", ":\"echo ok\"}"] {
        assert!(
            !transcript.apply_stream_event(&StreamEvent::InputJsonDelta {
                index: 0,
                partial_json: partial_json.into(),
            })
        );
        assert!(transcript.progressing_parts().is_empty());
    }

    assert!(transcript.start_tool(started(
        "tool-1",
        "shell",
        &serde_json::json!({ "command": "echo ok" }),
        presentation,
    )));
    assert_eq!(transcript.progressing_parts().len(), 1);
    let tool = tool_part(&transcript.progressing_parts()[0]);
    assert_eq!(tool.status, ToolStatus::Running);
    assert_eq!(tool.input.command.as_deref(), Some("echo ok"));

    assert!(transcript.finish_tool(&finished(
        "tool-1",
        "shell",
        "ok",
        false,
        ToolPresentation::new(ToolDisplayKind::Shell, "Run shell"),
    )));
    let tool = tool_part(&transcript.progressing_parts()[0]);
    assert_eq!(tool.status, ToolStatus::Done);
    assert_eq!(tool.output(), Some("ok".into()));
}

#[test]
fn done_background_agent_launch_becomes_the_live_task_card() {
    let mut transcript = TranscriptState::default();
    let presentation = ToolPresentation::new(ToolDisplayKind::Agent, "Explore project");
    transcript.start_tool(started(
        "agent-call",
        "agent",
        &serde_json::json!({
            "agent": "explore",
            "brief": {"objective": "Inspect auth"},
            "description": "Find auth files",
            "run_in_background": true
        }),
        presentation,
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
        "↻3≤30 · 2 tool uses\n⎿ searching…",
        &run,
    ));
    assert!(!update_live_subagent(
        &mut transcript,
        Some("missing-call"),
        "ignored",
        &mimir_types::SubagentRunPresentation::new(
            "agent-2",
            "explore",
            "Find auth files",
            mimir_types::SubagentRunStatus::Running,
        ),
    ));
    let tool = tool_part(&transcript.progressing_parts()[0]);
    assert_eq!(tool.status, ToolStatus::Done);
    assert_eq!(
        tool.output(),
        Some("↻3≤30 · 2 tool uses\n⎿ searching…".into())
    );
    assert_eq!(
        tool.presentation
            .subagent
            .as_ref()
            .map(|run| run.agent_id.as_str()),
        Some("agent-1")
    );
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
fn background_wait_progress_matches_the_preserved_run_id() {
    let mut transcript = TranscriptState::default();
    transcript.start_tool(started(
        "agent-call",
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

    assert!(update_live_subagent(
        &mut transcript,
        Some("agent-call"),
        "searching…",
        &run
    ));
    let tool = tool_part(&transcript.progressing_parts()[0]);
    assert_eq!(tool.presentation.subagent.as_ref(), Some(&run));
    assert_eq!(tool.output(), Some("searching…".into()));

    run.elapsed_ms = 200;
    assert!(update_live_subagent(
        &mut transcript,
        None,
        "testing…",
        &run
    ));
    let tool = tool_part(&transcript.progressing_parts()[0]);
    let stored = tool
        .presentation
        .subagent
        .as_ref()
        .expect("presentation should remain available");
    assert_eq!(stored.elapsed_ms, 100, "clock-only fields stay stable");
    assert_eq!(tool.output(), Some("testing…".into()));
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
fn committed_foreground_agent_progress_invalidates_only_its_render() {
    let mut transcript = TranscriptState::default();
    transcript.start_tool(started(
        "agent-call",
        "agent",
        &serde_json::json!({
            "agent": "explore",
            "brief": {"objective": "Inspect auth"},
            "description": "Find auth files",
            "run_in_background": false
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
    assert!(transcript.commit_assistant());
    transcript.push_system("stable row");
    let launch_version = transcript.turn_render_version(0);
    let stable_version = transcript.turn_render_version(1);

    assert!(update_live_subagent(
        &mut transcript,
        Some("agent-call"),
        "↻5≤30 · 4 tool uses\n⎿ testing…",
        &mimir_types::SubagentRunPresentation::new(
            "agent-1",
            "explore",
            "Find auth files",
            mimir_types::SubagentRunStatus::Running,
        ),
    ));

    let tool = tool_part(&transcript.turns[0].parts[0]);
    assert_eq!(tool.status, ToolStatus::Done);
    assert_eq!(
        tool.output(),
        Some("↻5≤30 · 4 tool uses\n⎿ testing…".into())
    );
    assert_ne!(transcript.turn_render_version(0), launch_version);
    assert_eq!(transcript.turn_render_version(1), stable_version);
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
fn unexecuted_tool_stream_creates_no_history_or_lost_pending_inputs() {
    let mut transcript = TranscriptState::default();
    transcript.push_pending_input("follow-up", "keep this queued prompt");

    assert!(
        !transcript.apply_stream_event(&StreamEvent::ContentBlockStart {
            index: 0,
            block_type: "tool_use".to_string(),
            id: Some("tool-1".to_string()),
            name: Some("shell".to_string()),
            presentation: Some(ToolPresentation::new(ToolDisplayKind::Shell, "Run shell")),
            provider_data: serde_json::Value::Null,
        })
    );
    assert!(
        !transcript.apply_stream_event(&StreamEvent::InputJsonDelta {
            index: 0,
            partial_json: "{\"command\":\"echo cancelled\"}".to_string(),
        })
    );

    assert!(!transcript.commit_assistant());

    assert!(transcript.turns.is_empty());
    assert!(transcript.progressing_parts().is_empty());
    assert_eq!(transcript.pending_inputs().len(), 1);
    assert_eq!(
        transcript.pending_inputs()[0].text(),
        "keep this queued prompt"
    );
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
fn pending_input_promotion_uses_command_id_for_duplicate_text() {
    let mut transcript = TranscriptState::default();

    transcript.push_pending_input("prompt-1", "same text");
    transcript.push_pending_input("prompt-2", "same text");

    assert!(transcript.promote_pending_input("prompt-2"));

    assert_eq!(transcript.turns.len(), 1);
    assert_eq!(transcript.turns[0].text_content(), "same text");
    assert_eq!(transcript.pending_inputs().len(), 1);
    assert_eq!(transcript.pending_inputs()[0].command_id(), "prompt-1");
    assert_eq!(transcript.pending_inputs()[0].text(), "same text");
}

#[test]
fn work_duration_footer_is_gated_and_not_duplicated() {
    let mut transcript = TranscriptState::default();
    stream_text(&mut transcript, 0, "done");
    assert!(transcript.commit_assistant());

    assert!(!transcript.append_work_duration_to_latest_assistant(Some(Duration::from_mins(1))));
    assert_eq!(transcript.turns[0].parts.len(), 1);

    assert!(transcript.append_work_duration_to_latest_assistant(Some(Duration::from_secs(61))));
    assert_eq!(transcript.turns[0].parts.len(), 2);
    assert!(!transcript.append_work_duration_to_latest_assistant(Some(Duration::from_mins(2))));
    assert_eq!(transcript.turns[0].parts.len(), 2);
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
fn duplicate_tool_start_by_id_is_ignored() {
    let mut transcript = TranscriptState::default();

    transcript.start_tool(started(
        "tool-1",
        "Read",
        &serde_json::json!({ "file_path": "src/main.rs" }),
        ToolPresentation::new(ToolDisplayKind::FileRead, "Read source"),
    ));
    transcript.start_tool(started(
        "tool-1",
        "Read",
        &serde_json::json!({ "file_path": "src/lib.rs" }),
        ToolPresentation::new(ToolDisplayKind::FileRead, "Read source"),
    ));

    assert_eq!(transcript.progressing_parts().len(), 1);
    let tool = tool_part(&transcript.progressing_parts()[0]);
    assert_eq!(tool.id, "tool-1");
    assert_eq!(tool.input.path.as_deref(), Some("src/main.rs"));
}

#[test]
fn tool_progress_updates_only_the_matching_running_tool() {
    let mut transcript = TranscriptState::default();
    transcript.start_tool(started(
        "tool-1",
        "mcp",
        &serde_json::json!({}),
        ToolPresentation::new(ToolDisplayKind::Mcp, "Build MCP assets"),
    ));

    assert!(transcript.update_tool_progress("tool-1", "Building assets"));
    assert!(!transcript.update_tool_progress("other", "Wrong tool"));
    assert_eq!(
        tool_part(&transcript.progressing_parts()[0]).output(),
        Some("Building assets".into())
    );

    transcript.finish_tool(&finished(
        "tool-1",
        "mcp",
        "complete",
        false,
        ToolPresentation::new(ToolDisplayKind::Mcp, "Build MCP assets"),
    ));
    assert!(!transcript.update_tool_progress("tool-1", "late progress"));
    assert_eq!(
        tool_part(&transcript.progressing_parts()[0]).output(),
        Some("complete".into())
    );
}

#[test]
fn duplicate_tool_finish_by_id_is_ignored() {
    let mut transcript = TranscriptState::default();

    transcript.start_tool(started(
        "tool-1",
        "shell",
        &serde_json::json!({ "command": "echo ok" }),
        ToolPresentation::new(ToolDisplayKind::Shell, "Run shell"),
    ));
    transcript.finish_tool(&finished(
        "tool-1",
        "shell",
        "first",
        false,
        ToolPresentation::new(ToolDisplayKind::Shell, "Run shell"),
    ));
    transcript.finish_tool(&finished(
        "tool-1",
        "shell",
        "second",
        true,
        ToolPresentation::new(ToolDisplayKind::Shell, "Run shell"),
    ));

    assert_eq!(transcript.progressing_parts().len(), 1);
    let tool = tool_part(&transcript.progressing_parts()[0]);
    assert_eq!(tool.status, ToolStatus::Done);
    assert_eq!(tool.output(), Some("first".into()));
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
fn empty_tool_ids_finish_same_name_starts_in_order() {
    let mut transcript = TranscriptState::default();

    transcript.start_tool(started(
        "",
        "Grep",
        &serde_json::json!({ "query": "first" }),
        ToolPresentation::new(ToolDisplayKind::FileContentSearch, "Search source"),
    ));
    transcript.start_tool(started(
        "",
        "Grep",
        &serde_json::json!({ "query": "second" }),
        ToolPresentation::new(ToolDisplayKind::FileContentSearch, "Search source"),
    ));

    assert!(transcript.finish_tool(&finished(
        "",
        "Grep",
        "first result",
        false,
        ToolPresentation::new(ToolDisplayKind::FileContentSearch, "Search source"),
    )));

    let first = tool_part(&transcript.progressing_parts()[0]);
    let second = tool_part(&transcript.progressing_parts()[1]);
    assert_eq!(first.status, ToolStatus::Done);
    assert_eq!(first.output(), Some("first result".into()));
    assert_eq!(second.status, ToolStatus::Running);
    assert!(second.output().is_none());

    assert!(transcript.finish_tool(&finished(
        "",
        "Grep",
        "second result",
        false,
        ToolPresentation::new(ToolDisplayKind::FileContentSearch, "Search source"),
    )));

    let first = tool_part(&transcript.progressing_parts()[0]);
    let second = tool_part(&transcript.progressing_parts()[1]);
    assert_eq!(first.status, ToolStatus::Done);
    assert_eq!(first.output(), Some("first result".into()));
    assert_eq!(second.status, ToolStatus::Done);
    assert_eq!(second.output(), Some("second result".into()));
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

#[test]
fn shell_call_stays_running_until_its_finish_carries_the_outcome() {
    let mut transcript = TranscriptState::default();
    transcript.start_tool(started(
        "run",
        "shell",
        &serde_json::json!({ "command": "sleep 1" }),
        ToolPresentation::new(ToolDisplayKind::Shell, "Run command"),
    ));

    assert!(!transcript.update_tool_completion_status("run", false));
    let tool = tool_part(&transcript.progressing_parts()[0]);
    assert_eq!(tool.status, ToolStatus::Running);
    assert!(!tool.is_provisionally_completed());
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
fn streamed_user_request_opens_prompt_without_inline_tool_row() {
    let mut transcript = TranscriptState::default();
    let presentation = user_request_presentation();
    let input = serde_json::json!({
        "questions": [{
            "id": "target_file",
            "prompt": "Which file should I edit?",
            "options": [
                {"label": "Current file", "description": "Use the file already under discussion."},
                {"label": "Nearest match", "description": "Use the closest codebase match."}
            ]
        }]
    });

    assert!(
        !transcript.apply_stream_event(&StreamEvent::ContentBlockStart {
            index: 0,
            block_type: "tool_use".to_string(),
            id: Some("ask-1".to_string()),
            name: Some("ask_user".to_string()),
            presentation: Some(presentation.clone()),
            provider_data: serde_json::Value::Null,
        })
    );
    assert!(
        !transcript.apply_stream_event(&StreamEvent::InputJsonDelta {
            index: 0,
            partial_json: input.to_string(),
        })
    );
    assert!(transcript.progressing_parts().is_empty());
    assert!(transcript.active_requests().is_empty());

    assert!(transcript.start_tool(started("ask-1", "ask_user", &input, presentation,)));

    assert!(transcript.progressing_parts().is_empty());
    assert_eq!(transcript.active_requests().len(), 1);
    assert_eq!(
        transcript.active_requests()[0]
            .tool()
            .input
            .question
            .as_deref(),
        Some("Which file should I edit?")
    );
}

#[test]
fn answered_user_request_is_removed_when_completed() {
    let mut transcript = TranscriptState::default();
    let presentation = user_request_presentation();

    assert!(transcript.start_tool(started(
        "ask-1",
        "ask_user",
        &serde_json::json!({
            "questions": [{
                "id": "target_file",
                "prompt": "Which file should I edit?",
                "options": [
                    {"label": "Current file", "description": "Use the file already under discussion."},
                    {"label": "Nearest match", "description": "Use the closest codebase match."}
                ]
            }]
        }),
        presentation.clone(),
    )));

    assert!(transcript.progressing_parts().is_empty());
    assert_eq!(transcript.active_requests().len(), 1);
    assert_eq!(transcript.active_requests()[0].id(), "ask-1");
    assert!(transcript.select_highlighted_user_request_option());
    assert!(transcript.commit_current_user_request_answer());
    let response = transcript
        .selected_user_request_response()
        .expect("committed request should have a response");
    assert_eq!(response.answers[0].question_id, "target_file");
    assert_eq!(response.answers[0].selected_options, ["Current file"]);
    assert!(transcript.promote_answered_user_request(response.clone()));

    assert!(transcript.active_requests().is_empty());
    let tool = tool_part(&transcript.progressing_parts()[0]);
    assert_eq!(tool.status, ToolStatus::Done);
    assert_eq!(tool.ask_user_response.as_ref(), Some(&response));

    assert!(transcript.finish_tool(&finished(
        "ask-1",
        "ask_user",
        "User replied:\nCurrent file",
        false,
        presentation,
    )));

    assert!(transcript.commit_assistant());
    assert_eq!(transcript.turns.len(), 1);
    assert_eq!(transcript.turns[0].role, TurnRole::Assistant);
    assert_eq!(
        tool_part(&transcript.turns[0].parts[0])
            .ask_user_response
            .as_ref(),
        Some(&response)
    );
}

#[test]
fn completing_user_requests_preserves_queue_order() {
    let mut transcript = TranscriptState::default();
    let presentation = user_request_presentation();

    for (id, prompt) in [("ask-1", "First question?"), ("ask-2", "Second question?")] {
        assert!(transcript.start_tool(started(
            id,
            "ask_user",
            &serde_json::json!({
                "questions": [{
                    "id": id,
                    "prompt": prompt
                }]
            }),
            presentation.clone(),
        )));
    }

    assert_eq!(
        transcript
            .active_requests()
            .iter()
            .map(ActiveRequest::id)
            .collect::<Vec<_>>(),
        ["ask-1", "ask-2"]
    );

    assert!(transcript.finish_tool(&finished(
        "ask-1",
        "ask_user",
        "first answer",
        false,
        presentation.clone(),
    )));
    assert_eq!(
        transcript.active_user_request().map(ActiveRequest::id),
        Some("ask-2")
    );

    assert!(transcript.finish_tool(&finished(
        "ask-2",
        "ask_user",
        "second answer",
        false,
        presentation,
    )));
    assert!(transcript.active_requests().is_empty());
}

#[test]
fn multi_question_user_request_aggregates_committed_answers() {
    let mut transcript = TranscriptState::default();

    transcript.start_tool(started(
        "ask-1",
        "ask_user",
        &serde_json::json!({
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
        }),
        user_request_presentation(),
    ));

    assert!(transcript.commit_current_user_request_answer());
    assert!(transcript.move_to_next_user_request_question());
    assert!(
        transcript
            .set_current_user_request_freeform_answer("preserve current CLI flags".to_string())
    );
    assert!(transcript.commit_current_user_request_answer());

    let response = transcript.selected_user_request_response().unwrap();
    assert_eq!(response.answers.len(), 2);
    assert_eq!(response.answers[0].question_id, "provider");
    assert_eq!(response.answers[0].selected_options, ["Both"]);
    assert_eq!(response.answers[0].freeform_text, None);
    assert_eq!(response.answers[1].question_id, "details");
    assert!(response.answers[1].selected_options.is_empty());
    assert_eq!(
        response.answers[1].freeform_text.as_deref(),
        Some("preserve current CLI flags")
    );
    assert!(transcript.all_user_request_answers_committed());
}

#[test]
fn user_request_response_preserves_option_notes_verbatim() {
    let mut transcript = TranscriptState::default();

    transcript.start_tool(started(
        "ask-1",
        "ask_user",
        &serde_json::json!({
            "questions": [{
                "id": "provider",
                "prompt": "Which provider?",
                "options": [
                    {"label": "Both", "description": "Cover both providers."},
                    {"label": "RunPod", "description": "RunPod only."}
                ]
            }]
        }),
        user_request_presentation(),
    ));

    let note = "  keep commas, exactly,\nand trailing content  ";
    assert!(transcript.set_current_user_request_freeform_answer(note.to_string()));
    assert!(transcript.commit_current_user_request_answer());

    let response = transcript.selected_user_request_response().unwrap();
    assert_eq!(response.answers[0].selected_options, ["Both"]);
    assert_eq!(response.answers[0].freeform_text.as_deref(), Some(note));
}

#[test]
fn user_reply_dismisses_request_without_losing_its_finish() {
    let mut transcript = TranscriptState::default();

    transcript.start_tool(started(
        "ask-1",
        "ask_user",
        &serde_json::json!({
            "questions": [{
                "id": "proceed",
                "prompt": "Proceed?"
            }]
        }),
        user_request_presentation(),
    ));
    transcript.push_user("yes");

    assert!(transcript.active_requests().is_empty());
    assert!(transcript.finish_tool(&finished(
        "ask-1",
        "ask_user",
        "User replied:\nyes",
        false,
        user_request_presentation(),
    )));
    assert!(transcript.progressing_parts().is_empty());
    assert_eq!(transcript.turns.len(), 1);
    assert_eq!(transcript.turns[0].role, TurnRole::User);
    assert_eq!(transcript.turns[0].text_content(), "yes");
}

#[test]
fn duplicate_user_request_start_by_id_is_ignored() {
    let mut transcript = TranscriptState::default();

    transcript.start_tool(started(
        "ask-1",
        "ask_user",
        &serde_json::json!({
            "questions": [{
                "id": "first",
                "prompt": "First?"
            }]
        }),
        user_request_presentation(),
    ));
    assert!(!transcript.start_tool(started(
        "ask-1",
        "ask_user",
        &serde_json::json!({
            "questions": [{
                "id": "second",
                "prompt": "Second?"
            }]
        }),
        user_request_presentation(),
    )));

    assert_eq!(transcript.active_requests().len(), 1);
    assert_eq!(
        transcript.active_requests()[0]
            .tool()
            .input
            .question
            .as_deref(),
        Some("First?")
    );
    assert!(transcript.progressing_parts().is_empty());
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
fn subagent_notices_preserve_delivery_identity_wait_tail_and_scroll() {
    use crate::state::SubagentNotice;
    let mut transcript = TranscriptState::default();
    transcript.transcript_scroll.update_dimensions(300, 20);
    transcript.transcript_scroll.scroll_up(60);
    let offset = transcript.transcript_scroll.offset();
    let completion = mimir_types::PromptCommandSubagentCompletion::new(
        "run",
        "explore",
        "Inspect",
        mimir_types::SubagentRunStatus::Completed,
        "Delivered answer",
    );
    transcript.set_subagent_waiting(2);
    transcript.set_subagent_waiting(1);
    transcript.begin_model_attempt();
    transcript.record_subagent_completion(completion.clone(), false);
    transcript.record_subagent_completion(completion.clone(), false);
    assert!(matches!(
        transcript.progressing_parts().last(),
        Some(TurnPart::SubagentNotice(SubagentNotice::Waiting(1)))
    ));
    transcript.set_subagent_waiting(0);
    transcript.push_subagent_completion(completion.clone());
    transcript.push_subagent_completion(completion);
    // Delivery enriches the existing completion without adding another row.
    assert_eq!(
        transcript
            .progressing_parts()
            .iter()
            .filter(|part| matches!(
                part,
                TurnPart::SubagentNotice(SubagentNotice::Completion { .. })
            ))
            .count(),
        1
    );
    transcript.reset_model_attempt();
    assert_eq!(transcript.progressing_parts().len(), 1);
    assert_eq!(transcript.transcript_scroll.offset(), offset);
    assert!(!transcript.transcript_scroll.is_sticky_bottom());
    transcript.replace_history(&[]);
    assert!(!transcript.has_progressing_parts());
}

#[test]
fn subagent_explicit_retrieval_keeps_model_result_separate_from_raw_output() {
    let mut transcript = TranscriptState::default();
    transcript.start_tool(started(
        "get",
        "get_subagent_result",
        &serde_json::json!({"agent_id":"run"}),
        ToolPresentation::new(ToolDisplayKind::Agent, "Explore project"),
    ));
    let mut result = finished(
        "get",
        "get_subagent_result",
        "Longer retained response never delivered",
        false,
        ToolPresentation::new(ToolDisplayKind::Agent, "Explore project"),
    );
    result.model_result = "Actual delivered response\n".repeat(300);
    assert!(transcript.finish_tool(&result));
    assert_eq!(
        tool_part(&transcript.progressing_parts()[0])
            .output_projection
            .as_ref()
            .map(|projection| projection.model_text.as_str()),
        Some(result.model_result.as_str())
    );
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

#[test]
fn only_the_latest_plan_card_is_current_live_and_after_restore() {
    let plan = |name: &str| {
        format!(
            "<proposed_plan>\n# {name}\n## Delivery Plan\n### 1. Build\nDo it.\n</proposed_plan>"
        )
    };
    let cards = |transcript: &TranscriptState| {
        transcript
            .turns
            .iter()
            .flat_map(|turn| &turn.parts)
            .filter_map(|part| match part {
                TurnPart::Plan(card) => Some(card.superseded),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    let messages = vec![
        Message::user("plan it"),
        Message::assistant(plan("First")),
        Message::user("revise"),
        Message::assistant(plan("Second")),
    ];
    let mut transcript = TranscriptState::default();
    transcript.replace_history(&messages);
    assert_eq!(cards(&transcript), [true, false]);

    transcript.apply_stream_event(&StreamEvent::TextDelta {
        index: 0,
        text: plan("Third"),
    });
    assert!(transcript.commit_assistant());
    assert_eq!(cards(&transcript), [true, true, false]);
}
