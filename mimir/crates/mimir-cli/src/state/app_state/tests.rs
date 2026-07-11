use std::time::Duration;

use cersei_agent::events::StreamEvent;
use cersei_memory::{SessionCompaction, SessionCompactionDetails, SessionEntry, SessionTranscript};
use cersei_tools::{ToolDisplayKind, ToolOutputProfile, ToolPresentation};
use cersei_types::{
    ContentBlock, ImageSource, Message, MessageContent, MessageMetadata, ThinkingKind,
    ToolResultContent, Usage,
};

use super::AppState;
use crate::state::{
    CumulativeUsage, InputSurface, SubmittedPrompt, ThinkingPart, ToolCall, ToolFinishedUpdate,
    ToolStartedUpdate, ToolStatus, TranscriptExpansion, TreeActionTarget, TurnPart, TurnRole,
};

fn tool_part(part: &TurnPart) -> &ToolCall {
    match part {
        TurnPart::Tool(tool) => tool,
        TurnPart::Text(_)
        | TurnPart::SubagentCompletion(_)
        | TurnPart::Thinking(_)
        | TurnPart::PlanReady(_)
        | TurnPart::WorkDuration(_)
        | TurnPart::Shell(_)
        | TurnPart::Checkpoint(_)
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
) -> ToolFinishedUpdate {
    ToolFinishedUpdate::from_event(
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
fn push_user_marks_state_dirty() {
    let mut state = AppState::new();
    state.view.dirty = false;

    state.push_user("hello");

    assert!(state.view.dirty);
    assert_eq!(state.transcript.turns.len(), 1);
    assert_eq!(state.transcript.turns[0].role, TurnRole::User);
    assert_eq!(state.transcript.turns[0].text_content(), "hello");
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
    assert_eq!(
        state.transcript.turns[0].parts,
        vec![
            TurnPart::Text("hello".to_string()),
            TurnPart::Thinking(ThinkingPart::hidden("thinking"))
        ]
    );
    assert!(state.transcript.progressing_parts().is_empty());
}

#[test]
fn tool_finish_matches_by_id() {
    let mut state = AppState::new();

    state.start_tool(started(
        "tool-1",
        "Read",
        &serde_json::json!({ "file_path": "src/main.rs" }),
        ToolPresentation::default(),
    ));
    state.finish_tool(&finished(
        "tool-1",
        "OtherName",
        "done",
        false,
        ToolPresentation::default(),
        Some(Duration::from_millis(12)),
    ));

    assert_eq!(state.transcript.progressing_parts().len(), 1);
    let tool = tool_part(&state.transcript.progressing_parts()[0]);
    assert_eq!(tool.status, ToolStatus::Done);
    assert_eq!(tool.duration_ms, Some(12));
    assert_eq!(tool.output_full(), Some("done"));
}

#[test]
fn preparing_tool_row_transitions_to_running_without_double_counting_stats() {
    let mut state = AppState::new();

    state.apply_stream_event(&StreamEvent::ContentBlockStart {
        index: 0,
        block_type: "tool_use".to_string(),
        id: Some("tool-1".to_string()),
        name: Some("shell".to_string()),
        presentation: Some(ToolPresentation::new(ToolDisplayKind::Shell)),
        provider_data: serde_json::Value::Null,
    });
    state.apply_stream_event(&StreamEvent::InputJsonDelta {
        index: 0,
        partial_json: "{\"command\":\"echo ok\"}".to_string(),
    });

    assert_eq!(state.stats.tool_count, 0);
    assert_eq!(state.transcript.progressing_parts().len(), 1);
    assert_eq!(
        tool_part(&state.transcript.progressing_parts()[0]).status,
        ToolStatus::Preparing
    );

    state.start_tool(started(
        "tool-1",
        "shell",
        &serde_json::json!({ "command": "echo ok" }),
        ToolPresentation::new(ToolDisplayKind::Shell),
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
        ToolPresentation::default(),
    ));
    state.start_tool(started(
        "tool-1",
        "Read",
        &serde_json::json!({ "file_path": "src/lib.rs" }),
        ToolPresentation::default(),
    ));

    assert_eq!(state.transcript.progressing_parts().len(), 1);
    assert_eq!(state.stats.tool_count, 1);
}

#[test]
fn cancel_stream_clears_active_user_request_and_draft() {
    let mut state = AppState::new();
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
        ToolPresentation::new(cersei_tools::ToolDisplayKind::UserRequest),
    ));
    state.insert_str("draft notes");

    assert_eq!(state.input_surface(), InputSurface::UserRequest);

    state.cancel_stream();

    assert!(state.transcript.active_user_request().is_none());
    assert_eq!(state.input_surface(), InputSurface::Prompt);
    assert!(state.prompt.is_empty());
    assert!(state.view.is_streaming);
    assert_eq!(state.view.status, "Cancelling");
    assert!(state.transcript.turns.is_empty());
}

#[test]
fn tree_action_cancel_restores_prompt_draft() {
    let mut state = AppState::new();
    state.insert_str("draft prompt");

    state.start_tree_action(TreeActionTarget {
        selected_entry_id: "user-1".to_string(),
    });

    assert_eq!(
        state.input_surface(),
        InputSurface::TreeAction {
            prompt_empty: true,
            custom_selected: false
        }
    );
    assert!(state.prompt.is_empty());

    state.cancel_tree_action();

    assert_eq!(state.input_surface(), InputSurface::Prompt);
    assert_eq!(state.prompt.text(), "draft prompt");
}

#[test]
fn tree_action_accepts_selected_fork_without_restoring_custom_prompt() {
    let mut state = AppState::new();
    state.start_tree_action(TreeActionTarget {
        selected_entry_id: "assistant-1".to_string(),
    });
    state
        .pending_tree_action_mut()
        .expect("tree action should be pending")
        .select_index(3);
    state.insert_str("ignored custom text");

    let selection = state
        .finish_tree_action_fork()
        .expect("fork selection should be available");

    assert_eq!(state.selected_tree_action(), None);
    assert!(state.prompt.is_empty());
    assert_eq!(selection.selected_entry_id, "assistant-1");
}

#[test]
fn tree_action_custom_summary_consumes_prompt_text() {
    let mut state = AppState::new();
    state.start_tree_action(TreeActionTarget {
        selected_entry_id: "assistant-1".to_string(),
    });
    state
        .pending_tree_action_mut()
        .expect("tree action should be pending")
        .select_index(2);
    state.insert_str("focus on decisions");

    let selection = state
        .finish_tree_action_navigation()
        .expect("navigation selection should be available");

    assert_eq!(state.selected_tree_action(), None);
    assert!(state.prompt.is_empty());
    assert_eq!(
        selection.summary,
        cersei_agent::TreeSummaryMode::Summarize {
            custom_instructions: Some("focus on decisions".to_string())
        }
    );
}

#[test]
fn progressing_parts_preserve_text_tool_text_order() {
    let mut state = AppState::new();

    stream_text(&mut state, 0, "before");
    state.start_tool(started(
        "tool-1",
        "shell",
        &serde_json::json!({ "command": "echo ok" }),
        ToolPresentation::default(),
    ));
    state.finish_tool(&finished(
        "tool-1",
        "shell",
        "ok",
        false,
        ToolPresentation::default(),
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
fn prompt_input_accepts_utf8_text() {
    let mut state = AppState::new();

    state.insert_str("aé");

    assert_eq!(state.prompt.text(), "aé");
}

#[test]
fn submit_input_trims_and_records_history() {
    let mut state = AppState::new();
    state.insert_str("  hello agent  ");

    let submitted = state.submit_input();

    assert_eq!(
        submitted.as_ref().map(SubmittedPrompt::text),
        Some("hello agent")
    );
    assert!(state.input_is_empty());
    assert_eq!(state.prompt.history(), ["hello agent"]);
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

#[test]
fn request_redraw_marks_state_dirty() {
    let mut state = AppState::new();
    state.mark_clean();

    state.request_redraw();

    assert!(state.view.dirty);
}

#[test]
fn committed_turns_increment_transcript_generation() {
    let mut state = AppState::new();
    let initial_generation = state.transcript.transcript_generation();

    state.push_user("hello");
    let user_generation = state.transcript.transcript_generation();
    stream_text(&mut state, 0, "hi");
    state.commit_assistant();
    let assistant_generation = state.transcript.transcript_generation();

    assert!(user_generation > initial_generation);
    assert!(assistant_generation > user_generation);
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
            SessionEntry::new_message(
                "kept".to_string(),
                Some("old".to_string()),
                "2026-06-02T08:23:50.000Z".to_string(),
                Message::assistant("kept answer"),
            ),
            SessionEntry::new_compaction(
                "compact".to_string(),
                Some("kept".to_string()),
                "2026-06-02T08:23:51.000Z".to_string(),
                SessionCompaction {
                    summary: "summary".to_string(),
                    first_kept_entry_id: Some("kept".to_string()),
                    tokens_before: 120,
                    details: Some(SessionCompactionDetails {
                        origin: Some(cersei_memory::SessionCompactionOrigin::ManualQueued),
                        turn: Some(7),
                        status: Some(cersei_agent::ContextCompactionStatus::Succeeded),
                        strategy: Some(cersei_agent::ContextCompactionStrategy::LlmSummary),
                        tokens_after: Some(40),
                        input_token_estimate: Some(20),
                        output_token_estimate: Some(5),
                        messages_before: Some(2),
                        messages_after: Some(2),
                        context_window: Some(200),
                        kept_message_count: Some(1),
                        kept_token_estimate: Some(3),
                        before_breakdown: Some(cersei_agent::ContextTokenBreakdown::default()),
                        after_breakdown: Some(cersei_agent::ContextTokenBreakdown::default()),
                        ..Default::default()
                    }),
                },
            ),
        ],
        path: None,
    };

    let messages = state
        .replace_history_transcript(&transcript)
        .expect("typed transcript should restore");

    assert_eq!(
        messages
            .iter()
            .map(Message::display_text)
            .collect::<Vec<_>>(),
        ["summary", "kept answer"]
    );
    assert_eq!(state.transcript.turns.len(), 3);
    assert_eq!(state.transcript.turns[0].role, TurnRole::User);
    assert_eq!(state.transcript.turns[0].text_content(), "old request");
    assert_eq!(state.transcript.turns[1].role, TurnRole::Assistant);
    assert_eq!(state.transcript.turns[1].text_content(), "kept answer");
    assert_eq!(state.transcript.turns[2].role, TurnRole::System);
    assert!(
        matches!(state.transcript.turns[2].parts.as_slice(), [TurnPart::Checkpoint(outcome)] if outcome.checkpoint_id.as_deref() == Some("compact"))
    );
}

#[test]
fn replace_history_transcript_hides_automatic_compaction_without_details() {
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
            SessionEntry::new_message(
                "kept".to_string(),
                Some("old".to_string()),
                "2026-06-02T08:23:50.000Z".to_string(),
                Message::assistant("kept answer"),
            ),
            SessionEntry::new_compaction(
                "compact".to_string(),
                Some("kept".to_string()),
                "2026-06-02T08:23:51.000Z".to_string(),
                SessionCompaction {
                    summary: "summary".to_string(),
                    first_kept_entry_id: Some("kept".to_string()),
                    tokens_before: 120,
                    details: None,
                },
            ),
        ],
        path: None,
    };

    state
        .replace_history_transcript(&transcript)
        .expect("details-free compaction should restore");

    assert_eq!(state.transcript.turns.len(), 2);
    assert!(
        state
            .transcript
            .turns
            .iter()
            .flat_map(|turn| &turn.parts)
            .all(|part| !matches!(part, TurnPart::Checkpoint(_)))
    );
    assert_eq!(state.transcript.turns[0].text_content(), "old request");
}

#[test]
fn replace_history_rebuilds_cumulative_usage_from_assistant_metadata() {
    let mut state = AppState::new();
    state.stats.update_cumulative_usage(CumulativeUsage {
        input_tokens: 999,
        output_tokens: 888,
        reasoning_tokens: 777,
        cost_usd: 1.0,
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
                    cost_usd: Some(0.5),
                    ..Default::default()
                }),
                ..Default::default()
            },
        ),
    ]);

    assert_eq!(state.stats.cumulative_input_tokens, 17);
    assert_eq!(state.stats.cumulative_output_tokens, 8);
    assert_eq!(state.stats.cumulative_reasoning_tokens, 2);
    assert!((state.stats.cost_usd - 0.5).abs() < 1e-12);
}

#[test]
fn replace_history_pairs_tool_result_to_original_tool_call() {
    let mut state = AppState::new();

    state.replace_history(&[
        Message::assistant_blocks(vec![
            ContentBlock::Text {
                text: "before".to_string(),

                provider_metadata: cersei_types::ProviderMetadata::default(),
            },
            ContentBlock::ToolCall {
                id: "tool-1".to_string(),
                name: "shell".to_string(),
                arguments: serde_json::json!({ "command": "echo ok" }),
                provider_data: serde_json::Value::Null,

                provider_metadata: cersei_types::ProviderMetadata::default(),
            },
            ContentBlock::Text {
                text: "after".to_string(),

                provider_metadata: cersei_types::ProviderMetadata::default(),
            },
        ]),
        Message::tool_result("tool-1", "shell", "ok", false),
    ]);

    assert_eq!(state.transcript.turns.len(), 1);
    assert_eq!(state.transcript.turns[0].parts.len(), 3);
    assert!(matches!(
        state.transcript.turns[0].parts[0],
        TurnPart::Text(_)
    ));
    let tool = tool_part(&state.transcript.turns[0].parts[1]);
    assert_eq!(tool.input.summary, "echo ok");
    assert_eq!(tool.status, ToolStatus::MetadataUnavailable);
    assert_eq!(tool.output_full(), Some("ok"));
    assert!(matches!(
        state.transcript.turns[0].parts[2],
        TurnPart::Text(_)
    ));
}

#[test]
fn replace_history_restores_status_snapshot() {
    let mut state = AppState::new();

    state.replace_history(&[
        Message::assistant_blocks(vec![ContentBlock::ToolCall {
            id: "status-1".to_string(),
            name: cersei_tools::tool_names::UPDATE_STATUS.to_string(),
            arguments: serde_json::json!({
                "items": [
                    {"step": "Old", "status": "pending"}
                ]
            }),
            provider_data: serde_json::Value::Null,

            provider_metadata: cersei_types::ProviderMetadata::default(),
        }]),
        Message::tool_result_with_details(
            "status-1",
            cersei_tools::tool_names::UPDATE_STATUS,
            ToolResultContent::Text("Status updated".to_string()),
            false,
            serde_json::json!({
                "tool": cersei_tools::tool_names::UPDATE_STATUS,
                "items": [
                    {"step": "Map repository", "status": "completed"},
                    {"step": "Inspect package", "status": "in_progress"}
                ],
                "completed": 1,
                "total": 2
            }),
        ),
    ]);

    assert_eq!(state.status.total_count(), 2);
    assert_eq!(state.status.completed_count(), 1);
    assert_eq!(state.status.items()[1].step, "Inspect package");
}

#[test]
fn automatic_checkpoint_lifecycle_never_creates_transcript_rows() {
    let mut state = AppState::new();
    let ordering = cersei_agent::HistoryCheckpointOrder::live(1, 1);
    for phase in [
        cersei_agent::HistoryCheckpointPhase::Preparing,
        cersei_agent::HistoryCheckpointPhase::Running,
        cersei_agent::HistoryCheckpointPhase::Skipped,
    ] {
        state.apply_history_checkpoint(cersei_agent::HistoryCheckpointEvent {
            origin: cersei_memory::SessionCompactionOrigin::AutomaticTaskBoundary,
            phase,
            ordering,
            source_run_id: Some("run-automatic".to_string()),
            intent_id: None,
            checkpoint_id: None,
            reason: (phase == cersei_agent::HistoryCheckpointPhase::Skipped)
                .then(|| "prepared checkpoint would not reduce history".to_string()),
        });
    }

    assert!(state.transcript.turns.is_empty());
    assert_eq!(
        state.checkpoint.latest().map(|notice| notice.phase),
        Some(cersei_agent::HistoryCheckpointPhase::Skipped)
    );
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
