use std::time::Duration;

use mimir_agent::events::StreamEvent;
use mimir_memory::{SessionCompaction, SessionEntry, SessionTranscript};
use mimir_tools::{ToolDisplayKind, ToolOutputProfile, ToolPresentation};
use mimir_types::{
    ContentBlock, ImageSource, Message, MessageContent, MessageMetadata, ThinkingKind,
    ToolResultContent, Usage,
};

use super::AppState;
use crate::state::{
    CumulativeUsage, InputSurface, ToolCall, ToolStartedUpdate, ToolStatus, TranscriptExpansion,
    TurnPart, TurnRole, finished_tool_for_test,
};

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
        | TurnPart::BranchSummary(_) => panic!("expected tool part"),
    }
}

fn started(
    id: &str,
    name: &str,
    input: &serde_json::Value,
    presentation: ToolPresentation,
) -> ToolStartedUpdate {
    ToolStartedUpdate::from_arguments(id, name, input, presentation)
}

fn finished(
    id: &str,
    name: &str,
    output: &str,
    is_error: bool,
    presentation: ToolPresentation,
    duration: Option<Duration>,
) -> mimir_agent::FinishedTool {
    finished_tool_for_test(
        id,
        name,
        output,
        is_error,
        ToolOutputProfile::default(),
        presentation,
        duration,
    )
}

fn stream_text(state: &mut AppState, index: usize, text: &str) {
    state.apply_stream_event(&StreamEvent::TextDelta {
        index,
        text: text.to_string(),
    });
}

fn stream_thinking(state: &mut AppState, index: usize, thinking: &str, kind: ThinkingKind) {
    state.apply_stream_event(&StreamEvent::ThinkingDelta {
        index,
        thinking: thinking.to_string(),
        kind,
    });
}

#[test]
fn streaming_text_commits_to_assistant_turn() {
    let mut state = AppState::new();

    stream_text(&mut state, 0, "hello");
    stream_thinking(&mut state, 1, "thinking", ThinkingKind::Hidden);
    state.commit_assistant();

    assert!(!state.view.is_streaming);
    assert_eq!(state.transcript.turns.len(), 1);
    assert_eq!(state.transcript.turns[0].role, TurnRole::Assistant);
    assert!(matches!(
        state.transcript.turns[0].parts.as_slice(),
        [TurnPart::Text(text), TurnPart::Thinking(thinking)]
            if text.content() == "hello"
                && thinking.content == "thinking"
                && thinking.kind == ThinkingKind::Hidden
                && !thinking.is_active()
                && !thinking.is_stopped()
    ));
    assert!(state.transcript.progressing_parts().is_empty());
}

#[test]
fn tool_finish_matches_by_id() {
    let mut state = AppState::new();

    state.start_tool(started(
        "tool-1",
        "Read",
        &serde_json::json!({ "file_path": "src/main.rs" }),
        ToolPresentation::new(ToolDisplayKind::Generic, "Test tool"),
    ));
    state.finish_tool(&finished(
        "tool-1",
        "OtherName",
        "done",
        false,
        ToolPresentation::new(ToolDisplayKind::Generic, "Test tool"),
        Some(Duration::from_millis(12)),
    ));

    assert_eq!(state.transcript.progressing_parts().len(), 1);
    let tool = tool_part(&state.transcript.progressing_parts()[0]);
    assert_eq!(tool.status, ToolStatus::Done);
    assert_eq!(tool.duration_ms, Some(12));
    assert_eq!(tool.output(), Some("done".into()));
}

#[test]
fn tool_row_and_stats_appear_only_at_execution_start() {
    let mut state = AppState::new();

    state.apply_stream_event(&StreamEvent::ContentBlockStart {
        index: 0,
        block_type: "tool_use".to_string(),
        id: Some("tool-1".to_string()),
        name: Some("shell".to_string()),
        presentation: Some(ToolPresentation::new(ToolDisplayKind::Shell, "Run command")),
        provider_data: serde_json::Value::Null,
    });
    state.apply_stream_event(&StreamEvent::InputJsonDelta {
        index: 0,
        partial_json: "{\"command\":\"echo ok\"}".to_string(),
    });

    assert_eq!(state.stats.tool_count, 0);
    assert!(state.transcript.progressing_parts().is_empty());

    state.start_tool(started(
        "tool-1",
        "shell",
        &serde_json::json!({ "command": "echo ok" }),
        ToolPresentation::new(ToolDisplayKind::Shell, "Run command"),
    ));

    assert_eq!(state.stats.tool_count, 1);
    assert_eq!(state.transcript.progressing_parts().len(), 1);
    assert_eq!(
        tool_part(&state.transcript.progressing_parts()[0]).status,
        ToolStatus::Running
    );
}

#[test]
fn duplicate_tool_start_by_id_does_not_increment_stats() {
    let mut state = AppState::new();

    state.start_tool(started(
        "tool-1",
        "Read",
        &serde_json::json!({ "file_path": "src/main.rs" }),
        ToolPresentation::new(ToolDisplayKind::Generic, "Test tool"),
    ));
    state.start_tool(started(
        "tool-1",
        "Read",
        &serde_json::json!({ "file_path": "src/lib.rs" }),
        ToolPresentation::new(ToolDisplayKind::Generic, "Test tool"),
    ));

    assert_eq!(state.transcript.progressing_parts().len(), 1);
    assert_eq!(state.stats.tool_count, 1);
}

#[test]
fn independent_tool_activity_never_starts_a_parent_stream() {
    let mut state = AppState::new();
    let presentation = ToolPresentation::new(ToolDisplayKind::Generic, "Plugin query");
    for id in ["list", "wait"] {
        state.start_tool(started(
            id,
            "query",
            &serde_json::json!({}),
            presentation.clone(),
        ));
        assert!(!state.view.is_streaming);
        assert!(state.view.stream_started_at.is_none());
    }
    assert_eq!(state.stats.tool_count, 2);
    assert!(
        state
            .transcript
            .progressing_parts()
            .iter()
            .all(|part| tool_part(part).status == ToolStatus::Running)
    );
    for (id, is_error) in [("list", false), ("wait", true), ("late-result", false)] {
        state.finish_tool(&finished(
            id,
            "query",
            "settled",
            is_error,
            presentation.clone(),
            None,
        ));
        assert!(!state.view.is_streaming);
        assert!(state.view.stream_started_at.is_none());
    }
    assert_eq!(
        tool_part(&state.transcript.progressing_parts()[0]).status,
        ToolStatus::Done
    );
    assert_eq!(
        tool_part(&state.transcript.progressing_parts()[1]).status,
        ToolStatus::Error
    );
}

#[test]
fn independent_tool_completion_preserves_an_active_parent_stream() {
    let mut state = AppState::new();
    state.begin_stream();
    let started_at = state.view.stream_started_at;
    let presentation = ToolPresentation::new(ToolDisplayKind::Generic, "Plugin query");
    state.start_tool(started(
        "wait",
        "query",
        &serde_json::json!({}),
        presentation.clone(),
    ));
    state.cancel_stream();
    state.finish_tool(&finished(
        "wait",
        "query",
        "cancelled",
        true,
        presentation.clone(),
        None,
    ));
    assert!(state.view.is_cancelling_stream());
    assert_eq!(state.view.stream_started_at, started_at);
    state.commit_assistant();
    state.finish_tool(&finished(
        "late",
        "query",
        "done",
        false,
        presentation,
        None,
    ));
    assert!(!state.view.is_streaming);
    assert!(state.view.stream_started_at.is_none());
}

#[test]
fn cancel_stream_clears_active_user_request_and_draft() {
    let mut state = AppState::new();
    state.begin_stream();
    state.start_tool(started(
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
        ToolPresentation::new(mimir_tools::ToolDisplayKind::UserRequest, "Ask user"),
    ));
    state.insert_str("draft notes");

    assert_eq!(state.input_surface(), InputSurface::UserRequest);

    state.cancel_stream();

    assert!(state.transcript.active_user_request().is_none());
    assert_eq!(state.input_surface(), InputSurface::Prompt);
    assert!(state.prompt.is_empty());
    assert!(state.view.is_cancelling_stream());
    assert!(state.transcript.turns.is_empty());
}

#[test]
fn progressing_parts_preserve_text_tool_text_order() {
    let mut state = AppState::new();

    stream_text(&mut state, 0, "before");
    state.start_tool(started(
        "tool-1",
        "shell",
        &serde_json::json!({ "command": "echo ok" }),
        ToolPresentation::new(ToolDisplayKind::Generic, "Test tool"),
    ));
    state.finish_tool(&finished(
        "tool-1",
        "shell",
        "ok",
        false,
        ToolPresentation::new(ToolDisplayKind::Generic, "Test tool"),
        None,
    ));
    stream_text(&mut state, 2, "after");
    state.commit_assistant();

    assert_eq!(state.transcript.turns.len(), 1);
    assert!(matches!(
        state.transcript.turns[0].parts[0],
        TurnPart::Text(_)
    ));
    assert!(matches!(
        state.transcript.turns[0].parts[1],
        TurnPart::Tool(_)
    ));
    assert!(matches!(
        state.transcript.turns[0].parts[2],
        TurnPart::Text(_)
    ));
}

#[test]
fn prepare_input_submission_keeps_draft_until_commit() {
    let mut state = AppState::new();
    state.insert_image(ImageSource::base64("image/png", "abc123", None));

    let submitted = state
        .prepare_input_submission()
        .expect("image placeholder should prepare");

    assert_eq!(submitted.text(), "[Image #1]");
    assert_eq!(submitted.images().len(), 1);
    assert_eq!(state.prompt.text(), "[Image #1]");
    assert!(!state.input_is_empty());

    state.commit_input_submission(&submitted);

    assert!(state.input_is_empty());
    assert!(state.prompt.history().is_empty());
}

#[derive(Default)]
struct CommittedTranscriptProjectionCache {
    revision: Option<u64>,
    rows: Vec<String>,
    rebuilds: usize,
}

impl CommittedTranscriptProjectionCache {
    fn rows<'a>(&'a mut self, state: &AppState) -> &'a [String] {
        let revision = state.transcript_generation();
        if self.revision != Some(revision) {
            self.rows = state
                .transcript
                .turns
                .iter()
                .map(crate::state::Turn::text_content)
                .collect();
            self.revision = Some(revision);
            self.rebuilds += 1;
        }
        &self.rows
    }
}

#[test]
fn committed_transcript_owner_invalidates_cached_projection_on_meaningful_paths() {
    let mut state = AppState::new();
    let mut consumer = CommittedTranscriptProjectionCache::default();

    assert!(consumer.rows(&state).is_empty());
    assert_eq!(consumer.rebuilds, 1);

    state.push_user("hello");
    assert_eq!(consumer.rows(&state), ["hello"]);
    assert_eq!(
        consumer.rebuilds, 2,
        "user commit must rebuild the projection"
    );

    stream_text(&mut state, 0, "partial");
    assert_eq!(consumer.rows(&state), ["hello"]);
    assert_eq!(
        consumer.rebuilds, 2,
        "progressing text must not invalidate the committed-turn consumer"
    );

    assert!(state.commit_assistant());
    assert_eq!(consumer.rows(&state), ["hello", "partial"]);
    assert_eq!(
        consumer.rebuilds, 3,
        "assistant commit must expose the newly committed row"
    );

    state.replace_history(&[
        Message::user("restored request"),
        Message::assistant("restored answer"),
    ]);
    assert_eq!(
        consumer.rows(&state),
        ["restored request", "restored answer"]
    );
    assert_eq!(
        consumer.rebuilds, 4,
        "cold history replacement must discard the cached projection"
    );
}

#[test]
fn replace_history_maps_runtime_messages_to_turns() {
    let mut state = AppState::new();
    let generation = state.transcript.transcript_generation();

    state.replace_history(&[
        Message::user("hello"),
        Message::assistant("hi"),
        Message::system("note"),
    ]);

    assert_eq!(state.transcript.turns.len(), 3);
    assert_eq!(state.transcript.turns[0].role, TurnRole::User);
    assert_eq!(state.transcript.turns[1].role, TurnRole::Assistant);
    assert_eq!(state.stats.turn_count, 1);
    assert!(state.is_sticky_bottom());
    assert!(state.transcript.transcript_generation() > generation);
}

#[test]
fn replace_history_transcript_restores_compaction_entries() {
    let mut state = AppState::new();
    let transcript = SessionTranscript {
        header: None,
        entries: vec![
            SessionEntry::new_message(
                "old".to_string(),
                None,
                "2026-06-02T08:23:49.000Z".to_string(),
                Message::user("old request"),
            ),
            SessionEntry::new_compaction(
                "compact".to_string(),
                Some("old".to_string()),
                "2026-06-02T08:23:51.000Z".to_string(),
                SessionCompaction {
                    trigger: mimir_memory::SessionCompactionTrigger::Manual,
                    source_revision: mimir_memory::SessionRevision::new(
                        1,
                        mimir_memory::SessionRevisionLeaf::entry("old"),
                    ),
                    source_boundary: "run-boundary".to_string(),
                    usage: mimir_types::Usage::default(),
                    messages: vec![Message::user("History processor:\nsummary")],
                },
            ),
        ],
        path: None,
    };

    let messages = state
        .replace_history_transcript(&transcript)
        .expect("typed transcript should restore");

    assert_eq!(messages.len(), 1);
    assert_eq!(state.transcript.turns.len(), 2);
    assert!(matches!(
        state.transcript.turns[1].parts.as_slice(),
        [TurnPart::Checkpoint(outcome)]
            if outcome.trigger == mimir_memory::SessionCompactionTrigger::Manual
    ));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "the live lifecycle and its persisted projection are compared in one scenario"
)]
fn lifecycle_and_persisted_projection_share_one_checkpoint_notice() {
    let mut state = AppState::new();
    for phase in [
        mimir_agent::HistoryCheckpointPhase::Running,
        mimir_agent::HistoryCheckpointPhase::Applied,
    ] {
        state.apply_history_checkpoint(&mimir_agent::HistoryCheckpointEvent {
            checkpoint_id: (phase == mimir_agent::HistoryCheckpointPhase::Applied)
                .then(|| "compact".to_string()),
            trigger: mimir_memory::SessionCompactionTrigger::Manual,
            phase,
            reason: None,
            duration_ms: None,
            execution: None,
        });
    }
    let transcript = SessionTranscript {
        entries: vec![
            SessionEntry::new_message(
                "old".to_string(),
                None,
                "2026-06-02T08:23:49.000Z".to_string(),
                Message::user("old request"),
            ),
            SessionEntry::new_compaction(
                "compact".to_string(),
                Some("old".to_string()),
                "2026-06-02T08:23:51.000Z".to_string(),
                SessionCompaction {
                    trigger: mimir_memory::SessionCompactionTrigger::Manual,
                    source_revision: mimir_memory::SessionRevision::new(
                        1,
                        mimir_memory::SessionRevisionLeaf::entry("old"),
                    ),
                    source_boundary: "run-boundary".to_string(),
                    usage: mimir_types::Usage::default(),
                    messages: vec![Message::user("exact persisted summary")],
                },
            ),
        ],
        ..SessionTranscript::default()
    };
    let projection = mimir_memory::SessionProjectionSnapshot::from_transcript(
        "session-a".to_string(),
        1,
        &transcript,
        &mimir_memory::SessionLeafTarget::Default,
    )
    .expect("projection should build");

    state.apply_live_history_projection(&projection);

    let notices = state
        .transcript
        .turns
        .iter()
        .flat_map(|turn| &turn.parts)
        .filter_map(|part| match part {
            TurnPart::Checkpoint(notice) => Some(notice),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(notices.len(), 1);
    assert_eq!(notices[0].checkpoint_id.as_deref(), Some("compact"));
    assert_eq!(
        notices[0].messages[0].display_text(),
        "exact persisted summary"
    );

    let mut reversed = AppState::new();
    reversed.apply_live_history_projection(&projection);
    reversed.apply_history_checkpoint(&mimir_agent::HistoryCheckpointEvent {
        checkpoint_id: Some("compact".to_string()),
        trigger: mimir_memory::SessionCompactionTrigger::Manual,
        phase: mimir_agent::HistoryCheckpointPhase::Applied,
        reason: None,
        duration_ms: None,
        execution: None,
    });
    assert_eq!(
        reversed
            .transcript
            .turns
            .iter()
            .flat_map(|turn| &turn.parts)
            .filter(|part| matches!(part, TurnPart::Checkpoint(_)))
            .count(),
        1
    );

    for (phase, checkpoint_id) in [
        (mimir_agent::HistoryCheckpointPhase::Running, None),
        (
            mimir_agent::HistoryCheckpointPhase::Applied,
            Some("compact-2".to_string()),
        ),
    ] {
        reversed.apply_history_checkpoint(&mimir_agent::HistoryCheckpointEvent {
            checkpoint_id,
            trigger: mimir_memory::SessionCompactionTrigger::Manual,
            phase,
            reason: None,
            duration_ms: None,
            execution: None,
        });
    }
    let ids = reversed
        .transcript
        .turns
        .iter()
        .flat_map(|turn| &turn.parts)
        .filter_map(|part| match part {
            TurnPart::Checkpoint(notice) => notice.checkpoint_id.as_deref(),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(ids, ["compact", "compact-2"]);
    assert!(reversed.transcript.turns.iter().flat_map(|turn| &turn.parts).all(|part| {
        !matches!(part, TurnPart::Checkpoint(notice) if notice.phase != mimir_agent::HistoryCheckpointPhase::Applied)
    }), "starting a new checkpoint must not revert the previous checkpoint to running");
}

#[test]
fn replace_history_rebuilds_cumulative_usage_from_assistant_metadata() {
    let mut state = AppState::new();
    state.stats.update_cumulative_usage(CumulativeUsage {
        input_tokens: 999,
        output_tokens: 888,
        reasoning_tokens: 777,
        ..CumulativeUsage::default()
    });

    state.replace_history(&[
        Message::assistant_with_metadata(
            MessageContent::Text("first".to_string()),
            MessageMetadata {
                model: Some("claude-sonnet-4-6".to_string()),
                usage: Some(Usage {
                    input_tokens: 10,
                    output_tokens: 5,
                    ..Default::default()
                }),
                ..Default::default()
            },
        ),
        Message::assistant_with_metadata(
            MessageContent::Text("second".to_string()),
            MessageMetadata {
                usage: Some(Usage {
                    input_tokens: 7,
                    output_tokens: 3,
                    reasoning_tokens: 2,
                    ..Default::default()
                }),
                ..Default::default()
            },
        ),
    ]);

    assert_eq!(state.stats.cumulative_input_tokens, 17);
    assert_eq!(state.stats.cumulative_output_tokens, 8);
    assert_eq!(state.stats.cumulative_reasoning_tokens, 2);
}

#[test]
fn replace_history_restores_status_snapshot() {
    let mut state = AppState::new();

    state.replace_history(&[
        Message::assistant_blocks(vec![ContentBlock::ToolCall {
            raw_arguments: None,
            invocation: None,
            id: "status-1".to_string(),
            name: mimir_tools::tool_names::UPDATE_STATUS.to_string(),
            arguments: serde_json::json!({
                "items": [
                    {"step": "Old", "active_form": "Working on old status", "status": "pending", "blocked_by": []}
                ]
            }),
            provider_data: serde_json::Value::Null,

            provider_metadata: mimir_types::ProviderMetadata::default(),
        }]),
        Message::tool_result_with_details(
            "status-1",
            mimir_tools::tool_names::UPDATE_STATUS,
            ToolResultContent::Text("Status updated".to_string()),
            false,
            serde_json::json!({
                "tool": mimir_tools::tool_names::UPDATE_STATUS,
                "items": [
                    {"step": "Map repository", "active_form": "Mapping the repository", "status": "completed", "blocked_by": []},
                    {"step": "Inspect package", "active_form": "Inspecting the package", "status": "in_progress", "blocked_by": [1]}
                ],
                "completed": 1,
                "total": 2
            }),
        ),
    ]);

    assert_eq!(state.status.total_count(), 2);
    assert_eq!(
        state.status.items()[0].status,
        mimir_tools::status_update::StatusItemStatus::Completed
    );
    assert_eq!(state.status.items()[1].step, "Inspect package");
}

#[test]
fn live_automatic_checkpoint_lifecycle_updates_one_transcript_notice() {
    let mut state = AppState::new();
    for phase in [
        mimir_agent::HistoryCheckpointPhase::Running,
        mimir_agent::HistoryCheckpointPhase::Skipped,
    ] {
        state.apply_history_checkpoint(&mimir_agent::HistoryCheckpointEvent {
            checkpoint_id: None,
            trigger: mimir_memory::SessionCompactionTrigger::Automatic,
            phase,
            reason: (phase == mimir_agent::HistoryCheckpointPhase::Skipped)
                .then(|| "session revision changed".to_string()),

            duration_ms: None,
            execution: None,
        });
    }

    assert_eq!(state.transcript.turns.len(), 1);
    assert!(matches!(
        state.transcript.turns[0].parts[0],
        TurnPart::Checkpoint(ref notice)
            if notice.phase == mimir_agent::HistoryCheckpointPhase::Skipped
    ));
    assert_eq!(
        state.checkpoint.latest().map(|notice| notice.phase),
        Some(mimir_agent::HistoryCheckpointPhase::Skipped)
    );
}

#[test]
fn streaming_live_projection_preserves_context_until_next_snapshot() {
    let mut state = AppState::new();
    state.stats.context_usage = mimir_agent::context_analyzer::PromptTokenUsage {
        used_prompt_tokens: 185_000,
        confirmed_prompt_tokens: 180_000,
        estimated_tail_tokens: 5_000,
        provider_confirmed: true,
    };
    state.stats.context_message_count = 99;
    state.stats.context_window = 200_000;
    state.stats.tool_result_chars = 500_000;
    let transcript = SessionTranscript {
        entries: vec![SessionEntry::new_message(
            "message-1".to_string(),
            None,
            "2026-07-11T00:00:00.000Z".to_string(),
            Message::user("projected history"),
        )],
        ..Default::default()
    };
    let projection = mimir_memory::SessionProjectionSnapshot::from_transcript(
        "session-a".to_string(),
        1,
        &transcript,
        &mimir_memory::SessionLeafTarget::Default,
    )
    .expect("projection should build");

    state.begin_stream();
    state.apply_live_history_projection(&projection);

    assert_eq!(state.stats.context_usage.used_prompt_tokens, 185_000);
    assert_eq!(state.stats.context_usage.confirmed_prompt_tokens, 180_000);
    assert_eq!(state.stats.context_usage.estimated_tail_tokens, 5_000);
    assert_eq!(state.stats.context_message_count, 99);
    assert_eq!(state.stats.context_window, 200_000);
    assert_eq!(state.stats.tool_result_chars, 500_000);

    state
        .stats
        .update_context_snapshot(&mimir_agent::events::ContextSnapshot {
            usage: mimir_agent::context_analyzer::PromptTokenUsage {
                used_prompt_tokens: 38_000,
                confirmed_prompt_tokens: 36_000,
                estimated_tail_tokens: 2_000,
                provider_confirmed: true,
            },
            context_window: 200_000,
            message_count: 12,
            tool_result_chars: 100,
            ..Default::default()
        });
    assert_eq!(state.stats.context_usage.used_prompt_tokens, 38_000);
}

#[test]
fn idle_live_projection_clears_stale_context_meter_estimate() {
    let mut state = AppState::new();
    state.stats.context_usage.used_prompt_tokens = 185_000;
    state.stats.context_window = 200_000;
    let projection = mimir_memory::SessionProjectionSnapshot::from_transcript(
        "session-a".to_string(),
        0,
        &SessionTranscript::default(),
        &mimir_memory::SessionLeafTarget::Default,
    )
    .expect("projection should build");

    state.apply_live_history_projection(&projection);

    assert_eq!(state.stats.context_usage.used_prompt_tokens, 0);
    assert_eq!(state.stats.context_window, 200_000);
}

#[test]
fn transcript_expansion_state_opens_full_session_and_closes() {
    let mut state = AppState::new();

    state.open_latest_assistant_transcript();
    assert_eq!(
        state.transcript.transcript_expansion(),
        TranscriptExpansion::LatestAssistant
    );

    state.show_full_session_transcript();
    assert_eq!(
        state.transcript.transcript_expansion(),
        TranscriptExpansion::FullSession
    );

    state.close_transcript_expansion();
    assert_eq!(
        state.transcript.transcript_expansion(),
        TranscriptExpansion::None
    );
}

#[test]
fn transcript_scroll_state_is_separate_per_expansion_mode() {
    let mut state = AppState::new();
    state.update_transcript_scroll_dimensions(100, 10);
    state.scroll_up(5);
    assert_eq!(state.transcript.transcript_scroll_offset(), 85);

    state.open_latest_assistant_transcript();
    state.update_transcript_scroll_dimensions(30, 10);
    assert_eq!(state.transcript.transcript_scroll_offset(), 20);
    state.scroll_up(3);
    assert_eq!(state.transcript.transcript_scroll_offset(), 17);

    state.show_full_session_transcript();
    state.update_transcript_scroll_dimensions(50, 10);
    assert_eq!(state.transcript.transcript_scroll_offset(), 40);

    state.close_transcript_expansion();
    assert_eq!(state.transcript.transcript_scroll_offset(), 85);
}

#[test]
fn warnings_are_unique_and_bounded_oldest_first() {
    let mut state = AppState::new();
    state.add_warning("first");
    state.add_warning("second");
    state.add_warning("first");
    assert_eq!(state.view.warnings, ["first", "second"]);

    for index in 0..super::MAX_WARNINGS {
        state.add_warning(format!("warning {index}"));
    }
    assert_eq!(state.view.warnings.len(), super::MAX_WARNINGS);
    assert_eq!(state.view.warnings[0], "warning 0");
    assert_eq!(
        state.view.warnings.last().map(String::as_str),
        Some("warning 49")
    );
}
