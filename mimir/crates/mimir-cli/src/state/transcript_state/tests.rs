use cersei_agent::events::{ToolResultCompaction, ToolResultCompactionStage};
use cersei_tools::{ToolDisplayKind, ToolDisplayLabels, ToolOutputProfile, ToolPresentation};

use std::time::Duration;

use crate::state::ToolStatus;

use super::*;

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
) -> ToolFinishedUpdate {
    ToolFinishedUpdate::from_event(
        id,
        name,
        output,
        is_error,
        ToolOutputProfile::default(),
        presentation,
        None,
    )
}

#[test]
fn commit_assistant_moves_progressing_parts_to_ready_turn() {
    let mut transcript = TranscriptState::default();

    transcript.push_text_delta("before");
    transcript.start_tool(started(
        "tool-1",
        "bash",
        &serde_json::json!({ "command": "echo ok" }),
        ToolPresentation::default(),
    ));
    transcript.finish_tool(&finished(
        "tool-1",
        "bash",
        "ok",
        false,
        ToolPresentation::default(),
    ));
    transcript.push_text_delta("after");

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
fn optimistic_user_promotion_uses_command_id_for_duplicate_text() {
    let mut transcript = TranscriptState::default();

    transcript.push_optimistic_user("prompt-1", "same text");
    transcript.push_optimistic_user("prompt-2", "same text");

    assert!(transcript.promote_optimistic_user("prompt-2"));

    assert_eq!(transcript.turns.len(), 1);
    assert_eq!(transcript.turns[0].text_content(), "same text");
    assert_eq!(transcript.optimistic_user_turns().len(), 1);
    assert_eq!(
        transcript.optimistic_user_turns()[0].command_id(),
        "prompt-1"
    );
    assert_eq!(
        transcript.optimistic_user_turns()[0].text_content(),
        "same text"
    );
}

#[test]
fn work_duration_footer_is_gated_and_not_duplicated() {
    let mut transcript = TranscriptState::default();
    transcript.push_text_delta("done");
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
        ToolPresentation::default(),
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
        ToolPresentation::default(),
    ));
    transcript.start_tool(started(
        "tool-1",
        "Read",
        &serde_json::json!({ "file_path": "src/lib.rs" }),
        ToolPresentation::default(),
    ));

    assert_eq!(transcript.progressing_parts().len(), 1);
    let tool = tool_part(&transcript.progressing_parts()[0]);
    assert_eq!(tool.id, "tool-1");
    assert_eq!(tool.input.path.as_deref(), Some("src/main.rs"));
}

#[test]
fn duplicate_tool_finish_by_id_is_ignored() {
    let mut transcript = TranscriptState::default();

    transcript.start_tool(started(
        "tool-1",
        "bash",
        &serde_json::json!({ "command": "echo ok" }),
        ToolPresentation::default(),
    ));
    transcript.finish_tool(&finished(
        "tool-1",
        "bash",
        "first",
        false,
        ToolPresentation::default(),
    ));
    transcript.finish_tool(&finished(
        "tool-1",
        "bash",
        "second",
        true,
        ToolPresentation::default(),
    ));

    assert_eq!(transcript.progressing_parts().len(), 1);
    let tool = tool_part(&transcript.progressing_parts()[0]);
    assert_eq!(tool.status, ToolStatus::Done);
    assert_eq!(tool.output_full(), Some("first"));
}

#[test]
fn empty_tool_ids_finish_same_name_starts_in_order() {
    let mut transcript = TranscriptState::default();

    transcript.start_tool(started(
        "",
        "CodeSearch",
        &serde_json::json!({ "query": "first" }),
        ToolPresentation::default(),
    ));
    transcript.start_tool(started(
        "",
        "CodeSearch",
        &serde_json::json!({ "query": "second" }),
        ToolPresentation::default(),
    ));

    assert!(transcript.finish_tool(&finished(
        "",
        "CodeSearch",
        "first result",
        false,
        ToolPresentation::default(),
    )));

    let first = tool_part(&transcript.progressing_parts()[0]);
    let second = tool_part(&transcript.progressing_parts()[1]);
    assert_eq!(first.status, ToolStatus::Done);
    assert_eq!(first.output_full(), Some("first result"));
    assert_eq!(second.status, ToolStatus::Running);
    assert!(second.output_full().is_none());

    assert!(transcript.finish_tool(&finished(
        "",
        "CodeSearch",
        "second result",
        false,
        ToolPresentation::default(),
    )));

    let first = tool_part(&transcript.progressing_parts()[0]);
    let second = tool_part(&transcript.progressing_parts()[1]);
    assert_eq!(first.status, ToolStatus::Done);
    assert_eq!(first.output_full(), Some("first result"));
    assert_eq!(second.status, ToolStatus::Done);
    assert_eq!(second.output_full(), Some("second result"));
}

fn user_request_presentation() -> ToolPresentation {
    ToolPresentation::new(ToolDisplayKind::UserRequest).with_labels(
        ToolDisplayLabels::new()
            .running("Awaiting user response")
            .success("Asked user"),
    )
}

#[test]
fn user_request_stays_active_and_out_of_ready_transcript() {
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
    assert_eq!(
        transcript.active_requests()[0]
            .tool()
            .input
            .question
            .as_deref(),
        Some("Which file should I edit?")
    );
    assert_eq!(
        transcript.active_requests()[0]
            .tool()
            .input
            .ask_questions
            .len(),
        1
    );
    assert_eq!(
        transcript.active_requests()[0].tool().input.ask_questions[0].options[0].label,
        "Current file"
    );

    assert!(transcript.finish_tool(&finished(
        "ask-1",
        "ask_user",
        "User replied:\nCurrent file",
        false,
        presentation,
    )));

    assert_eq!(transcript.active_requests().len(), 1);
    assert!(!transcript.commit_assistant());
    assert!(transcript.turns.is_empty());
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
    assert!(response.contains("provider: Both"));
    assert!(response.contains("details: preserve current CLI flags"));
    let display = transcript.selected_user_request_transcript().unwrap();
    assert!(display.contains("Questions 2/2 answered"));
    assert!(display.contains("- Which provider?"));
    assert!(display.contains("  answer: Both"));
    assert!(display.contains("- What should I preserve?"));
    assert!(display.contains("  answer: preserve current CLI flags"));
    assert!(transcript.all_user_request_answers_committed());
}

#[test]
fn user_request_transcript_separates_option_answers_from_notes() {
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

    assert!(
        transcript.set_current_user_request_freeform_answer("keep existing defaults".to_string())
    );
    assert!(transcript.commit_current_user_request_answer());

    assert_eq!(
        transcript.selected_user_request_transcript().as_deref(),
        Some(
            "Questions 1/1 answered\n- Which provider?\n  answer: Both\n  note: keep existing defaults"
        )
    );
}

#[test]
fn user_reply_clears_active_requests() {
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
