use std::time::{Duration, Instant};

use ratatui::text::Line;

use cersei_agent::{
    ContextCompactionStatus, ContextCompactionStrategy, ContextTokenBreakdown,
    events::ContextCompactionOutcome,
};
use cersei_tools::{
    FileReadEntry, FileReadProfile, ToolDisplayKind, ToolOutputProfile, ToolPresentation,
};

use crate::{
    app::App,
    state::{ToolCall, ToolFinishedUpdate, ToolStartedUpdate, Turn, TurnPart, TurnRole},
};

use super::{
    TranscriptRenderCache,
    cell::ThinkingState,
    tool::ToolOutputMode,
    transcript_lines,
    turn::{committed_turn_lines, render_live_parts, turn_lines},
    visible_transcript_lines,
};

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
    presentation: cersei_tools::ToolPresentation,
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
        kept_message_count: 2,
        kept_token_estimate: 512,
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
        Some("│")
    );
}

#[tokio::test]
async fn active_user_request_is_not_rendered_inline() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();
    let presentation =
        cersei_tools::ToolPresentation::new(cersei_tools::ToolDisplayKind::UserRequest)
            .with_labels(cersei_tools::ToolDisplayLabels::new().running("Awaiting user response"));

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
fn turn_lines_hide_committed_thinking() {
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

    assert!(
        !rendered
            .iter()
            .any(|line| line.contains("checking context"))
    );
    assert!(!rendered.iter().any(|line| line.contains("Thought")));
    assert_eq!(rendered, ["● done"]);
}

#[test]
fn turn_lines_drop_committed_thinking_between_text_parts() {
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

    assert_eq!(rendered, ["● before", "│", "● after"]);
    assert!(!rendered.iter().any(|line| line.contains("Thought")));
    assert!(!rendered.iter().any(|line| line.contains("checking")));
}

#[test]
fn live_turn_lines_only_show_trailing_active_thinking() {
    let parts = vec![
        TurnPart::Thinking("**Old thought**\n\nchecking context".to_string()),
        TurnPart::Text("after old".to_string()),
        TurnPart::Thinking("**Active thought**\n\nstill checking".to_string()),
    ];

    let rendered = render_live_parts(
        &parts,
        80,
        ToolOutputMode::Preview,
        ThinkingState::Streaming,
    )
    .iter()
    .map(line_text)
    .collect::<Vec<_>>();

    assert!(!rendered.iter().any(|line| line.contains("Old thought")));
    assert!(rendered.iter().any(|line| line == "● after old"));
    assert!(
        rendered
            .iter()
            .any(|line| line == "+ Thinking: Active thought")
    );
    assert_eq!(rendered.last().map(String::as_str), Some("│"));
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
    assert!(rendered[before].starts_with("● before"));
    assert!(rendered[tool].starts_with("● Bash"));
    assert!(rendered[after].starts_with("● after"));
    assert_eq!(rendered[tool - 1], "│");
    assert_eq!(rendered[tool + 2], "│");
}

#[test]
fn turn_lines_connect_consecutive_tools_with_rail_gap() {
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

    assert_eq!(rendered[second_tool - 1], "│");
    assert!(first_tool < second_tool);
}

#[test]
fn turn_lines_render_work_duration_as_final_rail_footer() {
    let turn = Turn {
        role: TurnRole::Assistant,
        parts: vec![
            TurnPart::Text("Final assistant text".to_string()),
            TurnPart::WorkDuration(Duration::from_mins(2)),
        ],
    };

    let rendered = turn_lines(&turn, 80)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Final assistant text");
    assert_eq!(rendered[1], "│");
    assert!(rendered[2].starts_with("└─ Worked for 2m 00s ─"));
    assert!(!rendered[2].starts_with("●"));
}

#[test]
fn work_duration_footer_uses_matching_rule_styles() {
    let turn = Turn {
        role: TurnRole::Assistant,
        parts: vec![TurnPart::WorkDuration(Duration::from_mins(2))],
    };

    let rendered = turn_lines(&turn, 80);
    let footer = rendered
        .iter()
        .find(|line| line_text(line).contains("Worked for"))
        .expect("work duration footer should render");

    assert_eq!(footer.spans.len(), 3);
    assert_eq!(footer.spans[0].content.as_ref(), "└─");
    assert!(footer.spans[2].content.starts_with('─'));
    assert_eq!(footer.spans[0].style, footer.spans[2].style);
}

#[tokio::test]
async fn final_work_duration_footer_is_added_only_after_one_minute() {
    let mut short_app = App::new();
    let mut short_cache = TranscriptRenderCache::default();
    short_app.state.push_text_delta("short answer");
    short_app.state.view.stream_started_at = Instant::now().checked_sub(Duration::from_mins(1));
    short_app.finish_agent_turn_for_test();

    let short_rendered = transcript_lines(&short_app, 80, &mut short_cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert!(
        !short_rendered
            .iter()
            .any(|line| line.contains("Worked for"))
    );

    let mut long_app = App::new();
    let mut long_cache = TranscriptRenderCache::default();
    long_app.state.push_text_delta("long answer");
    long_app.state.view.stream_started_at = Instant::now().checked_sub(Duration::from_secs(121));
    long_app.finish_agent_turn_for_test();

    let long_rendered = transcript_lines(&long_app, 80, &mut long_cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let footer = long_rendered
        .iter()
        .position(|line| line.contains("Worked for"))
        .expect("long completed turn should render a worked-for footer");

    assert_eq!(long_rendered[footer - 1], "│");
    assert!(long_rendered[footer].starts_with("└─ Worked for "));
}

#[test]
fn work_duration_footer_closes_rail_before_next_assistant_turn() {
    let mut app = App::new();
    app.state.transcript.turns.push(Turn {
        role: TurnRole::Assistant,
        parts: vec![
            TurnPart::Text("done".to_string()),
            TurnPart::WorkDuration(Duration::from_mins(2)),
        ],
    });
    app.state.transcript.turns.push(Turn {
        role: TurnRole::Assistant,
        parts: vec![TurnPart::Text("new turn".to_string())],
    });

    let rendered = committed_turn_lines(&app, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let next_turn = rendered
        .iter()
        .position(|line| line.contains("new turn"))
        .expect("next assistant turn should render");

    assert_eq!(rendered[next_turn - 1], "");
}

#[test]
fn committed_assistant_turns_share_rail_until_user_turn() {
    let mut app = App::new();
    app.state.transcript.turns.push(Turn {
        role: TurnRole::Assistant,
        parts: vec![TurnPart::Tool(finished_tool(
            "tool-1",
            "Bash",
            &serde_json::json!({ "command": "find . -name '*.rs'" }),
            "src/main.rs",
        ))],
    });
    app.state.transcript.turns.push(Turn {
        role: TurnRole::Assistant,
        parts: vec![TurnPart::Text("found one".to_string())],
    });
    app.state.transcript.turns.push(Turn {
        role: TurnRole::User,
        parts: vec![TurnPart::Text("next request".to_string())],
    });
    app.state.transcript.turns.push(Turn {
        role: TurnRole::Assistant,
        parts: vec![TurnPart::Text("new turn".to_string())],
    });

    let rendered = committed_turn_lines(&app, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let found_one = rendered
        .iter()
        .position(|line| line.contains("found one"))
        .expect("assistant text after tool should render");
    let user = rendered
        .iter()
        .position(|line| line.contains("next request"))
        .expect("user turn should render");
    let new_turn = rendered
        .iter()
        .position(|line| line.contains("new turn"))
        .expect("assistant after user should render");

    assert_eq!(rendered[found_one - 1], "│");
    assert_eq!(rendered[user - 1], "");
    assert_eq!(rendered[new_turn - 1], "");
}

#[tokio::test]
async fn live_assistant_progress_connects_to_last_committed_assistant_turn() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();
    app.state.transcript.turns.push(Turn {
        role: TurnRole::Assistant,
        parts: vec![TurnPart::Tool(finished_tool(
            "tool-1",
            "Bash",
            &serde_json::json!({ "command": "find . -name '*.rs'" }),
            "src/main.rs",
        ))],
    });
    app.state.push_text_delta("continuing");

    let rendered = transcript_lines(&app, 80, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let continuing = rendered
        .iter()
        .position(|line| line.contains("continuing"))
        .expect("live assistant text should render");

    assert_eq!(rendered[continuing - 1], "│");
}

#[tokio::test]
async fn live_assistant_progress_does_not_reopen_closed_work_duration_footer() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();
    app.state.transcript.turns.push(Turn {
        role: TurnRole::Assistant,
        parts: vec![
            TurnPart::Text("done".to_string()),
            TurnPart::WorkDuration(Duration::from_mins(2)),
        ],
    });
    app.state.push_text_delta("continuing");

    let rendered = transcript_lines(&app, 80, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let continuing = rendered
        .iter()
        .position(|line| line.contains("continuing"))
        .expect("live assistant text should render");

    assert_eq!(rendered[continuing - 1], "");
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
        cersei_tools::ToolPresentation::default(),
    ));
    app.state.finish_tool(&finished(
        "tool-1",
        "Bash",
        "ok",
        false,
        cersei_tools::ToolPresentation::default(),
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
    assert_eq!(rendered[tool - 1], "│");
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
        cersei_tools::ToolPresentation::default(),
    ));
    app.state.finish_tool(&finished(
        "tool-1",
        "Bash",
        &output,
        false,
        cersei_tools::ToolPresentation::default(),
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
async fn ctrl_t_transcript_expands_read_file_human_output_and_visibility_notes() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();
    let output = "--- /abs/src/lib.rs ---\n[Read Hash: abc123]\n[Lines: 10-12 of 30]\nfn main() {}";
    let presentation = ToolPresentation::new(ToolDisplayKind::FileRead);
    let profile = ToolOutputProfile::FileRead(FileReadProfile {
        files: vec![FileReadEntry {
            path: "/abs/src/lib.rs".to_string(),
            include_anchors: false,
            start_line: Some(10),
            end_line: Some(12),
            total_lines: 30,
            lines_returned: 3,
            requested_start_line: Some(10),
            requested_end_line: Some(12),
            content_fingerprint: "abc123".to_string(),
        }],
        content_fingerprint: "abc123".to_string(),
    });

    app.state.push_user("read it");
    app.state.start_tool(started(
        "tool-read",
        "read_file",
        &serde_json::json!({ "paths": ["/abs/src/lib.rs"], "start_line": 10, "end_line": 12 }),
        presentation.clone(),
    ));
    app.state.finish_tool(&ToolFinishedUpdate::from_event(
        "tool-read",
        "read_file",
        output,
        false,
        profile,
        presentation,
        None,
    ));
    app.state.commit_assistant();

    let normal = transcript_lines(&app, 100, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert!(normal.iter().any(|line| line.contains("Read file")));
    assert!(!normal.iter().any(|line| line.contains("fn main() {}")));

    app.state.open_latest_assistant_transcript();
    let expanded = transcript_lines(&app, 100, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(
        expanded
            .iter()
            .any(|line| line.contains("Transcript for the latest response"))
    );
    assert!(expanded.iter().any(|line| line.contains("fn main() {}")));
    assert!(!expanded.iter().any(|line| line.contains("[Read Hash:")));
    assert!(!expanded.iter().any(|line| line.contains("[File Hash:")));
    assert!(
        expanded
            .iter()
            .any(|line| line.contains("file view: 10 – 12 of 30"))
    );
    assert!(expanded.iter().any(|line| {
        line.contains("more below: call read_file with paths=[\"/abs/src/lib.rs\"], start_line=13")
    }));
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
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();
    assert_eq!(cache.expanded_rebuild_count(), 1);
    assert!(rendered_text(&lines).contains("ab"));
    let live = rendered
        .iter()
        .position(|line| line.contains("ab"))
        .expect("live assistant text should render in full transcript");
    assert_eq!(rendered[live - 1], "│");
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
