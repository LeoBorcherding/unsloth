use ratatui::text::Line;

use cersei::events::ContextCompactionOutcome;
use cersei::tools::{ToolDisplayKind, ToolOutputProfile, ToolPresentation};
use cersei::{ContextCompactionStatus, ContextCompactionStrategy, ContextTokenBreakdown};

use crate::{
    app::App,
    state::{ToolCall, ToolFinishedUpdate, ToolStartedUpdate, Turn, TurnPart, TurnRole},
};

use super::{TranscriptRenderCache, transcript_lines, turn::turn_lines, visible_transcript_lines};

fn rendered_text(lines: &[Line<'_>]) -> String {
    lines
        .iter()
        .flat_map(|line| line.spans.iter())
        .map(|span| span.content.as_ref())
        .collect()
}

fn line_text(line: &Line<'_>) -> String {
    line.spans
        .iter()
        .map(|span| span.content.as_ref())
        .collect()
}

fn finished_tool(id: &str, name: &str, input: &serde_json::Value, output: &str) -> ToolCall {
    let presentation = ToolPresentation::new(ToolDisplayKind::Generic);
    let mut tool = ToolCall::running(id, name, input, presentation.clone());
    tool.finish(&ToolFinishedUpdate::from_event(
        id,
        name,
        output,
        false,
        ToolOutputProfile::default(),
        presentation,
        None,
    ));
    tool
}

fn started(
    id: &str,
    name: &str,
    input: &serde_json::Value,
    presentation: cersei::tools::ToolPresentation,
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

fn compaction_outcome() -> ContextCompactionOutcome {
    ContextCompactionOutcome {
        turn: 2,
        tokens_before: 233_509,
        tokens_after: 21_004,
        input_token_estimate: 18_000,
        output_token_estimate: 3_004,
        messages_before: 44,
        messages_after: 11,
        context_window: 200_000,
        target_tokens_after: 180_000,
        retained_message_count: 2,
        retained_token_estimate: 512,
        status: ContextCompactionStatus::Succeeded,
        reason: None,
        strategy: Some(ContextCompactionStrategy::LlmSummary),
        before_breakdown: ContextTokenBreakdown {
            total_tokens: 233_509,
            system_prompt_tokens: 8_000,
            tool_definitions_tokens: 6_000,
            conversation_history_tokens: 200_000,
            tool_results_tokens: 19_509,
            attachments_tokens: 0,
        },
        after_breakdown: ContextTokenBreakdown {
            total_tokens: 21_004,
            system_prompt_tokens: 8_000,
            tool_definitions_tokens: 6_000,
            conversation_history_tokens: 7_004,
            tool_results_tokens: 0,
            attachments_tokens: 0,
        },
        summary: "- Preserved repository findings.".to_string(),
    }
}

#[tokio::test]
async fn transcript_cache_reuses_committed_lines_while_streaming() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();
    app.state.push_user("hello");

    let _ = transcript_lines(&app, 40, &mut cache);
    assert_eq!(cache.rebuild_count(), 1);

    app.state.begin_stream();
    app.state.push_text_delta("a");
    let _ = transcript_lines(&app, 40, &mut cache);
    assert_eq!(cache.rebuild_count(), 1);

    app.state.push_text_delta("b");
    let lines = transcript_lines(&app, 40, &mut cache);
    assert_eq!(cache.rebuild_count(), 1);
    assert!(rendered_text(&lines).contains("ab"));
}

#[tokio::test]
async fn transcript_cache_invalidates_on_width_or_generation_change() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();
    app.state.push_user("hello");

    let _ = transcript_lines(&app, 40, &mut cache);
    let _ = transcript_lines(&app, 40, &mut cache);
    assert_eq!(cache.rebuild_count(), 1);

    let _ = transcript_lines(&app, 41, &mut cache);
    assert_eq!(cache.rebuild_count(), 2);

    app.state.push_system("changed");
    let _ = transcript_lines(&app, 41, &mut cache);
    assert_eq!(cache.rebuild_count(), 3);
}

#[tokio::test]
async fn transcript_lines_render_streaming_thinking_disclosure() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();

    app.state.push_thinking_delta("checking context");
    let rendered = transcript_lines(&app, 80, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered.iter().any(|line| line.contains("+ Thinking")));
    assert!(
        !rendered
            .iter()
            .any(|line| line.contains("checking context"))
    );
    let thinking_index = rendered
        .iter()
        .position(|line| line.contains("+ Thinking"))
        .expect("streaming thinking disclosure should render");
    assert_eq!(
        rendered.get(thinking_index + 1).map(String::as_str),
        Some("")
    );
}

#[tokio::test]
async fn active_user_request_is_not_rendered_inline() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();
    let presentation =
        cersei::tools::ToolPresentation::new(cersei::tools::ToolDisplayKind::UserRequest)
            .with_labels(cersei::tools::ToolDisplayLabels::new().running("Awaiting user response"));

    app.state.start_tool(started(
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
    ));
    app.state.finish_tool(&finished(
        "ask-1",
        "ask_user",
        "User replied:\nCurrent file",
        false,
        presentation,
    ));
    app.state.view.finish_stream("Ready");

    let rendered = transcript_lines(&app, 80, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(
        !rendered
            .iter()
            .any(|line| line.contains("Awaiting user response"))
    );
    assert!(
        !rendered
            .iter()
            .any(|line| line.contains("Which file should I edit?"))
    );
    assert!(!rendered.iter().any(|line| line.contains("Current file")));
    assert!(!rendered.iter().any(|line| line.contains("Nearest match")));
    assert!(!rendered.iter().any(|line| line.contains("User replied:")));
}

#[test]
fn turn_lines_render_committed_thinking_disclosure() {
    let turn = Turn {
        role: TurnRole::Assistant,
        parts: vec![
            TurnPart::Thinking("checking context".to_string()),
            TurnPart::Text("done".to_string()),
        ],
    };

    let rendered = turn_lines(&turn, 80)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered.iter().any(|line| line.contains("+ Thought")));
    assert!(
        !rendered
            .iter()
            .any(|line| line.contains("checking context"))
    );
    let thought_index = rendered
        .iter()
        .position(|line| line.contains("+ Thought"))
        .expect("thinking disclosure should render");
    assert_eq!(
        rendered.get(thought_index + 1).map(String::as_str),
        Some("")
    );
    assert!(rendered.iter().any(|line| line.contains("done")));
}

#[test]
fn turn_lines_gap_thinking_disclosure_above_and_below() {
    let turn = Turn {
        role: TurnRole::Assistant,
        parts: vec![
            TurnPart::Text("before".to_string()),
            TurnPart::Thinking("checking context".to_string()),
            TurnPart::Text("after".to_string()),
        ],
    };

    let rendered = turn_lines(&turn, 80)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let thought_index = rendered
        .iter()
        .position(|line| line.contains("+ Thought"))
        .expect("thinking disclosure should render");
    let line_before_thought = thought_index
        .checked_sub(1)
        .expect("thinking disclosure should have a line above");

    assert_eq!(
        rendered.get(line_before_thought).map(String::as_str),
        Some("")
    );
    assert_eq!(
        rendered.get(thought_index + 1).map(String::as_str),
        Some("")
    );
    assert!(rendered.iter().any(|line| line.contains("before")));
    assert!(rendered.iter().any(|line| line.contains("after")));
}

#[test]
fn turn_lines_preserves_text_tool_text_order() {
    let turn = Turn {
        role: TurnRole::Assistant,
        parts: vec![
            TurnPart::Text("before".to_string()),
            TurnPart::Tool(finished_tool(
                "tool-1",
                "Bash",
                &serde_json::json!({ "command": "echo ok" }),
                "ok",
            )),
            TurnPart::Text("after".to_string()),
        ],
    };

    let rendered = turn_lines(&turn, 80)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    let before = rendered
        .iter()
        .position(|line| line.contains("before"))
        .expect("assistant text before tool should render");
    let tool = rendered
        .iter()
        .position(|line| line.contains("Bash"))
        .expect("tool should render");
    let after = rendered
        .iter()
        .position(|line| line.contains("after"))
        .expect("assistant text after tool should render");

    assert!(before < tool);
    assert!(tool < after);
    assert_eq!(rendered[tool - 1], "");
    assert_eq!(rendered[tool + 2], "");
}

#[test]
fn turn_lines_insert_blank_between_consecutive_tools() {
    let turn = Turn {
        role: TurnRole::Assistant,
        parts: vec![
            TurnPart::Tool(finished_tool(
                "tool-1",
                "Bash",
                &serde_json::json!({ "command": "one" }),
                "ok",
            )),
            TurnPart::Tool(finished_tool(
                "tool-2",
                "Bash",
                &serde_json::json!({ "command": "two" }),
                "ok",
            )),
        ],
    };

    let rendered = turn_lines(&turn, 80)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let first_tool = rendered
        .iter()
        .position(|line| line.contains("one"))
        .expect("first tool should render");
    let second_tool = rendered
        .iter()
        .position(|line| line.contains("two"))
        .expect("second tool should render");

    assert_eq!(rendered[second_tool - 1], "");
    assert!(first_tool < second_tool);
}

#[tokio::test]
async fn progressing_lines_preserve_tool_call_location() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();

    app.state.push_text_delta("before");
    app.state.start_tool(started(
        "tool-1",
        "Bash",
        &serde_json::json!({ "command": "echo ok" }),
        cersei::tools::ToolPresentation::default(),
    ));
    app.state.finish_tool(&finished(
        "tool-1",
        "Bash",
        "ok",
        false,
        cersei::tools::ToolPresentation::default(),
    ));
    app.state.push_text_delta("after");

    let rendered = transcript_lines(&app, 80, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let before = rendered
        .iter()
        .position(|line| line.contains("before"))
        .expect("assistant text before tool should render");
    let tool = rendered
        .iter()
        .position(|line| line.contains("Bash"))
        .expect("tool should render");
    let after = rendered
        .iter()
        .position(|line| line.contains("after"))
        .expect("assistant text after tool should render");

    assert!(before < tool);
    assert!(tool < after);
    assert_eq!(rendered[tool - 1], "");
}

#[tokio::test]
async fn latest_assistant_transcript_expands_tool_output_inline() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();
    let output = (0..60)
        .map(|index| format!("line-{index}"))
        .collect::<Vec<_>>()
        .join("\n");

    app.state.push_user("run it");
    app.state.start_tool(started(
        "tool-1",
        "Bash",
        &serde_json::json!({ "command": "printf" }),
        cersei::tools::ToolPresentation::default(),
    ));
    app.state.finish_tool(&finished(
        "tool-1",
        "Bash",
        &output,
        false,
        cersei::tools::ToolPresentation::default(),
    ));
    app.state.commit_assistant();

    let normal = transcript_lines(&app, 80, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert!(!normal.iter().any(|line| line.contains("line-59")));

    app.state.open_latest_assistant_transcript();
    let expanded = transcript_lines(&app, 80, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(
        expanded
            .iter()
            .any(|line| line.contains("Transcript for the latest response"))
    );
    assert!(expanded.iter().any(|line| line.contains("line-59")));
}

#[tokio::test]
async fn ctrl_t_transcript_expands_latest_compaction_notice() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();
    app.state.transcript.turns.push(Turn {
        role: TurnRole::Assistant,
        parts: vec![TurnPart::Text("answer".to_string())],
    });
    app.state.transcript.turns.push(Turn {
        role: TurnRole::System,
        parts: vec![TurnPart::Compaction(compaction_outcome())],
    });

    let normal = transcript_lines(&app, 100, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    let compaction_index = normal
        .iter()
        .position(|line| line.contains("[compaction] Compacted context: 233,509 -> 21,004 tokens"))
        .expect("compaction notice should render");
    assert!(compaction_index > 0);
    assert!(normal[compaction_index - 1].trim().is_empty());
    assert!(
        normal
            .get(compaction_index + 1)
            .is_some_and(|line| line.trim().is_empty())
    );
    assert!(!normal.iter().any(|line| line.contains("strategy:")));

    app.state.open_latest_assistant_transcript();
    let expanded = transcript_lines(&app, 100, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(
        expanded
            .iter()
            .any(|line| line.contains("strategy: llm_summary"))
    );
    assert!(
        expanded
            .iter()
            .any(|line| line.contains("status: succeeded"))
    );
    assert!(
        expanded
            .iter()
            .any(|line| line.contains("Preserved repository findings"))
    );
}

#[tokio::test]
async fn full_session_transcript_includes_previous_turns() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();

    app.state.push_user("first prompt");
    app.state.push_text_delta("first answer");
    app.state.commit_assistant();
    app.state.push_user("second prompt");
    app.state.push_text_delta("second answer");
    app.state.commit_assistant();

    app.state.open_latest_assistant_transcript();
    let latest = transcript_lines(&app, 80, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert!(!latest.iter().any(|line| line.contains("first prompt")));
    assert!(latest.iter().any(|line| line.contains("second answer")));

    app.state.show_full_session_transcript();
    let full = transcript_lines(&app, 80, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert!(full.iter().any(|line| line.contains("first prompt")));
    assert!(full.iter().any(|line| line.contains("second answer")));
}

#[tokio::test]
async fn transcript_expansion_header_rule_uses_full_width() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();

    app.state.open_latest_assistant_transcript();
    let rendered = transcript_lines(&app, 32, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[3], "─".repeat(32));
}

#[tokio::test]
async fn latest_transcript_cache_reuses_committed_lines_until_source_changes() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();

    app.state.push_text_delta("first");
    app.state.commit_assistant();
    app.state.open_latest_assistant_transcript();

    let _ = transcript_lines(&app, 80, &mut cache);
    let _ = transcript_lines(&app, 80, &mut cache);
    assert_eq!(cache.expanded_rebuild_count(), 1);

    app.state.push_text_delta("streaming");
    let _ = transcript_lines(&app, 80, &mut cache);
    assert_eq!(cache.expanded_rebuild_count(), 1);

    app.state.commit_assistant();
    let _ = transcript_lines(&app, 80, &mut cache);
    assert_eq!(cache.expanded_rebuild_count(), 2);
}

#[tokio::test]
async fn full_session_streaming_reuses_committed_full_lines() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();

    app.state.push_user("first prompt");
    app.state.push_text_delta("first answer");
    app.state.commit_assistant();
    app.state.open_latest_assistant_transcript();
    app.state.show_full_session_transcript();

    let _ = transcript_lines(&app, 80, &mut cache);
    assert_eq!(cache.expanded_rebuild_count(), 1);

    app.state.push_text_delta("a");
    let _ = transcript_lines(&app, 80, &mut cache);
    assert_eq!(cache.expanded_rebuild_count(), 1);

    app.state.push_text_delta("b");
    let lines = transcript_lines(&app, 80, &mut cache);
    assert_eq!(cache.expanded_rebuild_count(), 1);
    assert!(rendered_text(&lines).contains("ab"));
}

#[test]
fn visible_transcript_lines_returns_only_view_window() {
    let lines = (0..20)
        .map(|index| Line::from(format!("line-{index}")))
        .collect::<Vec<_>>();

    let visible = visible_transcript_lines(&lines, 10, 4)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(
        visible,
        [
            "line-10", "line-11", "line-12", "line-13", "line-14", "line-15"
        ]
    );
}
