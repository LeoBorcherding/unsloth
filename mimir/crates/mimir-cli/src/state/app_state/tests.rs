use std::time::Duration;

use mimir_agent::events::StreamEvent;
use mimir_memory::{SessionCompaction, SessionEntry, SessionTranscript};
use mimir_tools::{ToolDisplayKind, ToolOutputProfile, ToolPresentation};
use mimir_types::Message;

use super::AppState;
use crate::state::{InputSurface, ToolStartedUpdate, TurnPart, finished_tool_for_test};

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
