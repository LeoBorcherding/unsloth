use std::time::{Duration, Instant};

use ratatui::text::Line;

use mimir_types::{
    ImageSource, Message, SubagentRunPresentation, SubagentRunStatus, ThinkingKind,
    USER_SELECTED_MENTION_RANGES_KEY,
};

use mimir_agent::HistoryCheckpointPhase;
use mimir_agent::events::StreamEvent;
use mimir_memory::SessionCompactionTrigger;
use mimir_tools::{
    FileReadEntry, FileReadProfile, RetrievalAnchor, RetrievalProfile, Tool, ToolDisplayKind,
    ToolOutputProfile, ToolPresentation,
};

use crate::{
    app::App,
    state::{
        ThinkingPart, ToolCall, ToolStartedUpdate, Turn, TurnPart, TurnRole,
        finished_tool_for_test, turns_from_messages,
    },
    ui::theme,
};

use super::{
    TranscriptRenderCache,
    cell::{StreamingAssistantMessageCache, ThinkingState, TranscriptCell},
    prepare_transcript_viewport, pulse_pending_headers,
    tool::{self, ToolOutputMode},
    turn::{
        PartsRenderCache, render_live_parts_segments_with_cache, render_parts,
        render_parts_with_details, turn_lines, turn_lines_with_mode,
    },
};

fn all_viewport_lines(
    app: &App,
    width: u16,
    cache: &mut TranscriptRenderCache,
) -> Vec<Line<'static>> {
    prepare_transcript_viewport(app, width, cache, 0, u16::MAX).visible_lines
}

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

#[test]
#[expect(
    clippy::single_range_in_vec_init,
    reason = "this is one selected mention span, intentionally an array containing a range"
)]
fn persisted_user_mention_range_replays_and_renders_exact_occurrence() {
    let messages = [Message::user_with_details(
        "first @explore then @explore",
        serde_json::json!({
            USER_SELECTED_MENTION_RANGES_KEY: [{ "start": 20, "end": 28 }]
        }),
    )];
    let turns = turns_from_messages(&messages);
    let [turn] = turns.as_slice() else {
        panic!("one replayed user turn");
    };
    let [TurnPart::Text(text)] = turn.parts.as_slice() else {
        panic!("replayed text part");
    };
    assert_eq!(text.selected_mention_ranges(), &[20..28]);

    let lines = turn_lines(turn, 100);
    let selected = lines[0]
        .spans
        .iter()
        .find(|span| span.content.as_ref() == "@explore")
        .expect("selected occurrence span");
    assert_eq!(selected.style, theme::reference_mention_style());
    let unselected = lines[0]
        .spans
        .iter()
        .find(|span| span.content.contains("first @explore then "))
        .expect("unselected duplicate span");
    assert_eq!(unselected.style, theme::body_style());
}

fn streaming_assistant_lines(
    content: &str,
    width: u16,
    cache: &mut StreamingAssistantMessageCache,
) -> Vec<Line<'static>> {
    TranscriptCell::Assistant { content }
        .display_line_segments_streaming(width, cache)
        .into_iter()
        .flat_map(|segment| segment.lines.iter().cloned().collect::<Vec<_>>())
        .collect()
}

fn stream_text(app: &mut App, index: usize, text: &str) {
    app.state.apply_stream_event(&StreamEvent::TextDelta {
        index,
        text: text.to_string(),
    });
}

fn stream_thinking(app: &mut App, index: usize, thinking: &str, kind: ThinkingKind) {
    app.state.apply_stream_event(&StreamEvent::ThinkingDelta {
        index,
        thinking: thinking.to_string(),
        kind,
    });
}

fn span_fg(line: &Line<'_>, text: &str) -> Option<ratatui::style::Color> {
    line.spans
        .iter()
        .find(|span| span.content.as_ref() == text)
        .and_then(|span| span.style.fg)
}

fn finished_tool(id: &str, name: &str, input: &serde_json::Value, output: &str) -> ToolCall {
    let presentation = match name {
        "shell" => mimir_tools::shell::ShellTool.presentation(input),
        _ => ToolPresentation::new(ToolDisplayKind::Generic, name),
    };
    let mut tool = ToolCall::running(id, name, input, presentation.clone());
    tool.finish(&finished_tool_for_test(
        id,
        name,
        output,
        false,
        ToolOutputProfile::default(),
        presentation,
        None,
    ));
    if name == "shell" {
        // A native shell finish carries its process facts.
        tool.shell_execution =
            mimir_tools::ShellExecutionMetadata::from_metadata(&serde_json::json!({
                "command": tool.input.command.as_deref().unwrap_or_default(),
                "status": "completed", "exitCode": 0, "outputEmpty": output.is_empty(),
            }));
    }
    tool
}

fn finished_presented_tool(
    id: &str,
    name: &str,
    input: &serde_json::Value,
    output: &str,
    presentation: ToolPresentation,
    output_profile: ToolOutputProfile,
) -> ToolCall {
    let mut tool = ToolCall::running(id, name, input, presentation.clone());
    tool.finish(&finished_tool_for_test(
        id,
        name,
        output,
        false,
        output_profile,
        presentation,
        None,
    ));
    tool
}

fn image_view_tool(id: &str, path: &str) -> ToolCall {
    finished_presented_tool(
        id,
        "view_image",
        &serde_json::json!({ "path": path }),
        "Attached image for model viewing.",
        mimir_tools::view_image::ViewImageTool.presentation(&serde_json::json!({"path": path})),
        ToolOutputProfile::Generic,
    )
}

fn file_read_tool(id: &str, path: &str, start_line: u64, end_line: u64, output: &str) -> ToolCall {
    finished_presented_tool(
        id,
        "read_file",
        &serde_json::json!({ "paths": [path], "start_line": start_line, "end_line": end_line }),
        output,
        ToolPresentation::new(ToolDisplayKind::FileRead, "Read file"),
        ToolOutputProfile::FileRead(FileReadProfile {
            files: vec![FileReadEntry {
                path: path.to_string(),
                start_line: Some(start_line),
                end_line: Some(end_line),
                total_lines: end_line,
                lines_returned: end_line.saturating_sub(start_line).saturating_add(1),
                requested_start_line: Some(start_line),
                requested_end_line: Some(end_line),
                content_fingerprint: "file-fingerprint".to_string(),
            }],
            content_fingerprint: "result-fingerprint".to_string(),
        }),
    )
}

fn search_tool(id: &str, query: &str, path: &str) -> ToolCall {
    finished_presented_tool(
        id,
        "search_contents_by_grep",
        &serde_json::json!({ "pattern": query, "path": path }),
        "raw search output",
        ToolPresentation::new(ToolDisplayKind::FileContentSearch, "Search contents"),
        ToolOutputProfile::Retrieval(RetrievalProfile {
            subject: format!("pattern=\"{query}\"; path=\"{path}\""),
            total: Some(1),
            shown: Some(1),
            anchors: vec![RetrievalAnchor {
                label: None,
                read_path: Some(format!("{path}/match.rs")),
                start_line: Some(10),
                end_line: Some(10),
            }],
        }),
    )
}

fn with_transcript_group_id(mut tool: ToolCall, group_id: &str) -> ToolCall {
    tool.transcript_group_id = Some(group_id.to_string());
    tool
}

fn inline_agent_tool(
    id: &str,
    agent: &str,
    description: &str,
    status: SubagentRunStatus,
) -> ToolCall {
    let mut run = SubagentRunPresentation::new(id, agent, description, status);
    run.remaining_ms = Some(12_000);
    run.elapsed_ms = 4_100;
    let presentation = ToolPresentation::new(ToolDisplayKind::Agent, "Run agent")
        .with_preview(mimir_tools::ToolPreviewPolicy::Compact)
        .with_subagent(run);
    ToolCall::running(
        id,
        "agent",
        &serde_json::json!({
            "agent": agent,
            "brief": {"objective": description},
            "description": description,
            "run_in_background": false
        }),
        presentation,
    )
}

#[test]
fn goal_check_preview_hides_internal_instruction_but_keeps_errors_visible() {
    use mimir_tools::Tool;
    let input = serde_json::json!({});
    let presentation = mimir_tools::goal::FinishGoalTool::new(|_| Vec::new()).presentation(&input);
    for is_error in [false, true] {
        let mut tool = ToolCall::running("goal-check", "finish_goal", &input, presentation.clone());
        let public = if is_error {
            "Unable to verify completion."
        } else {
            "Completion proposal recorded for verification."
        };
        let mut finished = finished_tool_for_test(
            "goal-check",
            "finish_goal",
            public,
            is_error,
            ToolOutputProfile::default(),
            presentation.clone(),
            None,
        );
        let result = mimir_tools::ToolResult::success(public)
            .with_model_guidance("[GOAL_CHECKING] internal instruction");
        finished.model_result = result.content;
        finished.details[mimir_types::TOOL_RESULT_MODEL_GUIDANCE_KEY] =
            serde_json::json!(result.model_guidance);
        tool.finish(&finished);
        let turn = Turn {
            role: TurnRole::Assistant,
            parts: vec![TurnPart::Tool(tool)],
        };
        let preview = rendered_text(&turn_lines(&turn, 120));
        assert!(!preview.contains("internal instruction"));
        let full = rendered_text(&turn_lines_with_mode(&turn, 120, ToolOutputMode::Full));
        assert!(!full.contains("internal instruction"));
        assert!(full.contains(public));
        assert_eq!(preview.contains("Unable to verify completion."), is_error);
    }
}

#[test]
fn subagent_rows_keep_assignments_outcomes_and_expanded_evidence() {
    let mut parts = Vec::new();
    for (index, status) in [
        SubagentRunStatus::Completed,
        SubagentRunStatus::Failed,
        SubagentRunStatus::Stopped,
        SubagentRunStatus::Interrupted,
        SubagentRunStatus::Queued,
        SubagentRunStatus::Running,
    ]
    .into_iter()
    .enumerate()
    {
        let mut tool = inline_agent_tool(
            &format!("worker-{index}"),
            "general-purpose",
            &format!("Assignment {index}"),
            status,
        );
        let run = tool.presentation.subagent.as_mut().unwrap();
        run.attempt = Some(2);
        run.continued = true;
        run.model = Some("chatgpt/gpt-5.6-luna".into());
        run.tool_uses = 31;
        run.tokens = 123_456;
        tool.set_live_output(if status.is_terminal() {
            "Evidence first line\nEvidence last line"
        } else {
            "searching…"
        });
        tool.set_subagent_animation_owner(crate::state::SubagentAnimationOwner::Inline);
        parts.push(TurnPart::Tool(tool));
    }
    let turn = Turn {
        role: TurnRole::Assistant,
        parts,
    };
    let preview = rendered_text(&turn_lines(&turn, 120));
    assert!(preview.contains("✓ Subagent finished: Assignment 0"));
    assert!(preview.contains("✗ Subagent failed: Assignment 1"));
    assert!(preview.contains("■ Subagent stopped: Assignment 2"));
    assert!(preview.contains("■ Subagent interrupted: Assignment 3"));
    assert!(preview.contains("○ Subagent queued: Assignment 4"));
    assert!(preview.contains("◆ Subagent running: Assignment 5"));
    assert!(!preview.contains("searching"));
    for bookkeeping in [
        "General-purpose",
        "worker-",
        "continued",
        "completed",
        "tokens",
        "result received",
    ] {
        assert!(!preview.contains(bookkeeping), "{bookkeeping}: {preview}");
    }
    let full = rendered_text(&turn_lines_with_mode(&turn, 120, ToolOutputMode::Full));
    for evidence in [
        "Model: chatgpt/gpt-5.6-luna",
        "Result: Evidence first line",
        "Activity: searching…",
    ] {
        assert!(full.contains(evidence), "{evidence}: {full}");
    }
    for bookkeeping in [
        "worker-0",
        "attempt 2",
        "31 tools",
        "123.5k tokens",
        "Evidence last line",
    ] {
        assert!(!full.contains(bookkeeping), "{bookkeeping}: {full}");
    }
    for width in [1, 4, 18, 40] {
        for mode in [ToolOutputMode::Preview, ToolOutputMode::Full] {
            for line in turn_lines_with_mode(&turn, width, mode) {
                assert!(line.width() <= usize::from(width));
            }
        }
    }
}

#[test]
fn agent_grouping_preserves_mixed_ownership_order_and_text_boundaries() {
    let mut background = inline_agent_tool(
        "background",
        "explore",
        "First assignment",
        SubagentRunStatus::Running,
    );
    background
        .presentation
        .subagent
        .as_mut()
        .unwrap()
        .background = true;
    background.set_subagent_animation_owner(crate::state::SubagentAnimationOwner::Widget);
    let foreground = inline_agent_tool(
        "foreground",
        "review",
        "Second assignment",
        SubagentRunStatus::Running,
    );
    let mut later = inline_agent_tool(
        "later",
        "general-purpose",
        "Third assignment",
        SubagentRunStatus::Completed,
    );
    later.presentation.subagent.as_mut().unwrap().background = true;
    let turn = Turn {
        role: TurnRole::Assistant,
        parts: vec![
            TurnPart::Tool(background),
            TurnPart::Tool(foreground),
            TurnPart::Text("Parent explains the next step".into()),
            TurnPart::Tool(later),
        ],
    };
    let text = rendered_text(&turn_lines(&turn, 100));
    let positions = [
        "First assignment",
        "Second assignment",
        "Parent explains",
        "Third assignment",
    ]
    .map(|needle| text.find(needle).unwrap());
    assert!(positions.windows(2).all(|window| window[0] < window[1]));
    assert!(!text.contains("result received"));
    assert!(!text.contains("General-purpose"));
}

#[test]
fn continued_assignment_keeps_history_and_uses_one_pending_header() {
    let mut historical = inline_agent_tool(
        "worker",
        "explore",
        "Inspect auth",
        SubagentRunStatus::Completed,
    );
    historical.set_complete_output("Initial evidence");
    let mut continuation = inline_agent_tool(
        "worker",
        "explore",
        "Verify auth",
        SubagentRunStatus::Running,
    );
    continuation
        .presentation
        .subagent
        .as_mut()
        .unwrap()
        .continued = true;
    continuation.set_subagent_animation_owner(crate::state::SubagentAnimationOwner::Inline);
    let historical = tool::grouped_subagent_lines(&[&historical], 100, ToolOutputMode::Preview);
    let continuation = tool::grouped_subagent_lines(&[&continuation], 100, ToolOutputMode::Preview);
    assert_eq!(
        rendered_text(&historical.lines),
        "✓ Subagent finished: Inspect auth"
    );
    assert!(historical.pending_headers.is_empty());
    assert_eq!(continuation.pending_headers.as_slice(), &[0]);
    assert!(rendered_text(&continuation.lines).starts_with("⠋ Subagent running: Verify auth"));
    assert!(!rendered_text(&continuation.lines).contains("continued"));
}

#[test]
fn inline_agent_grouping_honors_persisted_round_boundaries() {
    let same_round = Turn {
        role: TurnRole::Assistant,
        parts: vec![
            TurnPart::Tool(with_transcript_group_id(
                inline_agent_tool("same-a", "explore", "First", SubagentRunStatus::Completed),
                "tool-round-4",
            )),
            TurnPart::Tool(with_transcript_group_id(
                inline_agent_tool("same-b", "review", "Second", SubagentRunStatus::Completed),
                "tool-round-4",
            )),
        ],
    };
    assert_eq!(
        turn_lines(&same_round, 100)
            .iter()
            .map(line_text)
            .filter(|line| !line.is_empty() && !line.starts_with("  "))
            .count(),
        1
    );

    let different_rounds = Turn {
        role: TurnRole::Assistant,
        parts: vec![
            TurnPart::Tool(with_transcript_group_id(
                inline_agent_tool(
                    "different-a",
                    "explore",
                    "First",
                    SubagentRunStatus::Completed,
                ),
                "tool-round-4",
            )),
            TurnPart::Tool(with_transcript_group_id(
                inline_agent_tool(
                    "different-b",
                    "review",
                    "Second",
                    SubagentRunStatus::Running,
                ),
                "tool-round-5",
            )),
        ],
    };
    assert_eq!(
        turn_lines(&different_rounds, 100)
            .iter()
            .map(line_text)
            .filter(|line| !line.is_empty() && !line.starts_with("  "))
            .count(),
        2
    );
}

#[tokio::test]
async fn failed_guidance_stays_chronological_while_success_is_folded() {
    let mut app = App::new();
    let mut run = SubagentRunPresentation::new(
        "agent-private",
        "explore",
        "Inspect auth",
        SubagentRunStatus::Running,
    );
    run.background = true;
    let launch_presentation =
        ToolPresentation::new(ToolDisplayKind::Agent, "Run agent").with_subagent(run.clone());
    app.state.start_tool(ToolStartedUpdate::from_arguments(
        "launch-call",
        "agent",
        &serde_json::json!({
            "agent": "explore",
            "brief": {"objective": "Inspect auth"},
            "description": "Inspect auth",
            "run_in_background": true
        }),
        launch_presentation.clone(),
    ));
    app.state.finish_tool(&finished_tool_for_test(
        "launch-call",
        "agent",
        "Subagent started in background.",
        false,
        ToolOutputProfile::default(),
        launch_presentation,
        None,
    ));
    assert!(app.state.commit_assistant());

    let control_presentation = ToolPresentation::new(ToolDisplayKind::Agent, "Get agent result")
        .with_subagent(run.clone());
    app.state.start_tool(ToolStartedUpdate::from_arguments(
        "steer-call",
        "send_subagent_message",
        &serde_json::json!({
            "agent_id": "agent-private",
            "message": "Check the restore path"
        }),
        control_presentation.clone(),
    ));
    app.state.finish_tool(&finished_tool_for_test(
        "steer-call",
        "send_subagent_message",
        "Guidance queued for subagent agent-private.",
        false,
        ToolOutputProfile::default(),
        control_presentation.clone(),
        None,
    ));

    let rendered = all_viewport_lines(&app, 100, &mut TranscriptRenderCache::default())
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert!(!rendered.iter().any(|line| line.contains("steered")));
    assert!(rendered.iter().any(|line| line.contains("Inspect auth")));
    assert!(!rendered.iter().any(|line| line.contains("◆︎ Agent")));

    app.state.start_tool(ToolStartedUpdate::from_arguments(
        "error-call",
        "send_subagent_message",
        &serde_json::json!({
            "agent_id": "agent-private",
            "message": "Check again"
        }),
        control_presentation.clone(),
    ));
    app.state.finish_tool(&finished_tool_for_test(
        "error-call",
        "send_subagent_message",
        "The subagent is no longer running.",
        true,
        ToolOutputProfile::default(),
        control_presentation,
        None,
    ));

    let rendered = all_viewport_lines(&app, 100, &mut TranscriptRenderCache::default())
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("no longer running"))
    );
    assert!(rendered.iter().any(|line| line.contains("Inspect auth")));
    assert!(!rendered.iter().any(|line| line.contains("◆︎ Agent")));
}

fn standalone_request_tool(id: &str) -> ToolCall {
    let mut tool = finished_presented_tool(
        id,
        "ask_user",
        &serde_json::json!({
            "questions": [{"id": "choice", "prompt": "Choose an option"}]
        }),
        "Question answered.",
        ToolPresentation::new(ToolDisplayKind::UserRequest, "Question answered"),
        ToolOutputProfile::default(),
    );
    tool.ask_user_response = Some(mimir_tools::ask_user::AskUserResponse {
        answers: vec![mimir_tools::ask_user::AskUserAnswer {
            question_id: "choice".to_string(),
            selected_options: Vec::new(),
            freeform_text: Some("Use the default".to_string()),
            none_of_above: false,
        }],
    });
    tool
}

fn started(
    id: &str,
    name: &str,
    input: &serde_json::Value,
    presentation: mimir_tools::ToolPresentation,
) -> ToolStartedUpdate {
    ToolStartedUpdate::from_arguments(id, name, input, presentation)
}

fn finished(
    id: &str,
    name: &str,
    output: &str,
    is_error: bool,
    presentation: ToolPresentation,
) -> mimir_agent::FinishedTool {
    finished_tool_for_test(
        id,
        name,
        output,
        is_error,
        ToolOutputProfile::default(),
        presentation,
        None,
    )
}
fn compaction_outcome() -> crate::state::HistoryCheckpointNotice {
    crate::state::HistoryCheckpointNotice {
        checkpoint_id: Some("checkpoint-1".to_string()),
        trigger: SessionCompactionTrigger::Manual,
        phase: HistoryCheckpointPhase::Applied,
        reason: None,
        messages: vec![mimir_types::Message::user("persisted checkpoint")],
        before_request_tokens: None,
        after_request_tokens: None,

        measurement_basis: None,
    }
}

#[tokio::test]
async fn transcript_cache_reuses_committed_preview_segments_while_streaming() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();
    app.state.push_user("hello");

    let _ = all_viewport_lines(&app, 40, &mut cache);
    assert_eq!(cache.committed_preview_render_count(), 1);

    app.state.begin_stream();
    stream_text(&mut app, 0, "a");
    let _ = all_viewport_lines(&app, 40, &mut cache);
    assert_eq!(cache.committed_preview_render_count(), 1);

    stream_text(&mut app, 0, "b");
    let lines = all_viewport_lines(&app, 40, &mut cache);
    assert_eq!(cache.committed_preview_render_count(), 1);
    assert!(rendered_text(&lines).contains("ab"));
}

#[tokio::test]
async fn inline_surface_is_a_chronological_transcript_cache_entry() {
    use std::sync::{Arc, atomic::AtomicBool};

    let mut app = App::new();
    app.state.push_user("before inline");

    app.state.begin_stream();
    stream_text(&mut app, 0, "streamed before inline");
    let broker = app.tui_broker();
    broker
        .commit(
            mimir_plugin::TuiOwner::guest("test.inline", "activation"),
            vec![mimir_plugin::SurfaceContribution {
                stable_id: "chronological".into(),
                author_order: 0,
                kind: mimir_plugin::SurfaceKind::Inline {
                    title: "Chronological".into(),
                    fallback: "chronological plugin".into(),
                    saveable: false,
                },
                scenes: Some(mimir_plugin::ResponsiveScenes {
                    wide: mimir_plugin::SceneSnapshot {
                        header: Vec::new(),
                        footer: Vec::new(),
                        bounds: mimir_plugin::SceneBounds {
                            min_width: 1,
                            preferred_width: 40,
                            min_height: 1,
                            max_height: 1,
                        },
                        callbacks: Vec::new(),
                        blocks: vec![mimir_plugin::SceneBlock::Line(mimir_plugin::SceneLine {
                            spans: vec![mimir_plugin::SceneSpan::plain("chronological plugin")],
                            callback: None,
                        })],
                    },
                    narrow: None,
                    tiny: None,
                }),
            }],
            Arc::new(AtomicBool::new(true)),
        )
        .unwrap();
    broker.prepare(
        80,
        24,
        0,
        mimir_plugin::HostFrame {
            transcript_turns: app.state.transcript.turns.len(),
            progressing_parts: app.state.transcript.progressing_parts().len(),
            ..mimir_plugin::HostFrame::default()
        },
    );
    for anchor in broker.take_inline_boundaries() {
        assert!(
            app.state
                .transcript
                .split_progressing_at_inline_boundary(anchor.part)
        );
    }
    stream_text(&mut app, 0, " streamed after inline");

    let text = rendered_text(&all_viewport_lines(
        &app,
        80,
        &mut TranscriptRenderCache::default(),
    ));
    let before = text.find("streamed before inline").unwrap();
    let inline = text.find("chronological plugin").unwrap();
    let after = text.find("streamed after inline").unwrap();
    assert!(before < inline && inline < after, "{text}");

    assert_committed_inline_reuse(app);
}

fn assert_committed_inline_reuse(mut app: App) {
    // Commit the anchored slices; both height and viewport preparations must reuse text.
    assert!(app.state.transcript.commit_assistant());
    app.state.transcript.turns[1].parts[0] = TurnPart::Text(
        "streamed before inline\n```rust\nfn example() {}\n```\n[link](https://example.com)".into(),
    );
    let mut cache = TranscriptRenderCache::default();
    let first = all_viewport_lines(&app, 80, &mut cache);
    let renders = super::turn::text_render_count();
    let repeated = all_viewport_lines(&app, 80, &mut cache);
    assert_eq!(first, repeated);
    assert_eq!(
        super::turn::text_render_count(),
        renders,
        "anchored committed text rendered again"
    );
    app.state.transcript.open_latest_assistant();
    cache.viewport(&app, 80, 0, 100);
    let expanded_renders = super::turn::text_render_count();
    app.state.close_transcript_expansion();
    let closed = all_viewport_lines(&app, 80, &mut cache);
    assert_eq!(closed, first);
    assert_eq!(
        super::turn::text_render_count(),
        expanded_renders,
        "closing latest response re-rendered anchored history slices"
    );
    for (width, theme_name) in [(24, "github-light"), (80, theme::DEFAULT_THEME_NAME)] {
        theme::set_active_theme(theme_name).unwrap();
        let actual = cache.viewport(&app, width, 0, 100);
        let expected = TranscriptRenderCache::default().viewport(&app, width, 0, 100);
        assert_eq!(actual.visible_lines, expected.visible_lines);
        assert_eq!(
            actual
                .annotations
                .iter()
                .map(|link| (link.row, &link.annotations))
                .collect::<Vec<_>>(),
            expected
                .annotations
                .iter()
                .map(|link| (link.row, &link.annotations))
                .collect::<Vec<_>>()
        );
        assert_eq!(actual.total_height, expected.total_height);
        let renders = super::turn::text_render_count();
        cache.total_height(&app, width);
        cache.viewport(&app, width, 2, 20);
        assert_eq!(super::turn::text_render_count(), renders);
    }
    app.state.transcript.turns[1].parts[0] =
        TurnPart::Text("Changed [link](https://example.org)".into());
    let actual = cache.viewport(&app, 80, 0, 100);
    let expected = TranscriptRenderCache::default().viewport(&app, 80, 0, 100);
    assert_eq!(actual.visible_lines, expected.visible_lines);
    assert_eq!(
        actual
            .annotations
            .iter()
            .map(|link| (link.row, &link.annotations))
            .collect::<Vec<_>>(),
        expected
            .annotations
            .iter()
            .map(|link| (link.row, &link.annotations))
            .collect::<Vec<_>>()
    );
    assert_eq!(actual.total_height, expected.total_height);
    drop(actual);
    drop(expected);
    app.tui_broker().retire_inline_surfaces();
    assert!(app.tui_broker().prepared_inline_surfaces().is_empty());
    let actual = all_viewport_lines(&app, 80, &mut cache);
    let mut fresh = TranscriptRenderCache::default();
    assert_eq!(actual, all_viewport_lines(&app, 80, &mut fresh));
    assert_eq!(
        cache.segment_count(),
        fresh.segment_count(),
        "disappeared anchor slices retained"
    );
}

#[tokio::test]
async fn native_inspect_has_no_row_until_finished_across_background_completions() {
    use mimir_tools::shell::ShellTool;
    use serde_json::json;

    let mut app = App::new();
    let mut retained = finished_tool("run", "shell", &json!({"command": "sleep 42"}), "");
    retained.shell_execution =
        Some(serde_json::from_value(json!({"command": "sleep 42", "sessionId": 41})).unwrap());
    app.state.transcript.turns.push(Turn {
        role: TurnRole::Assistant,
        parts: vec![TurnPart::Tool(retained)],
    });
    app.state.begin_stream();
    let mut cache = TranscriptRenderCache::default();
    let before = rendered_text(&all_viewport_lines(&app, 80, &mut cache));
    app.state
        .apply_stream_event(&StreamEvent::ContentBlockStart {
            index: 0,
            block_type: "tool_use".into(),
            id: Some("inspect".into()),
            name: Some("shell".into()),
            presentation: Some(ShellTool.presentation(&serde_json::Value::Null)),
            provider_data: serde_json::Value::Null,
        });
    for partial_json in ["{\"action\":\"inspect\",", "\"session_id\":41}"] {
        app.state.apply_stream_event(&StreamEvent::InputJsonDelta {
            index: 0,
            partial_json: partial_json.into(),
        });
        assert!(app.state.view.is_streaming);
        assert_eq!(
            rendered_text(&all_viewport_lines(&app, 80, &mut cache)),
            before
        );
    }
    // An argument can be provider-supplied even on ToolStarted; without exact
    // launch metadata it must not become authoritative inspection context.
    let input = json!({"action": "inspect", "session_id": 41, "command": "sleep 42"});
    app.state.start_tool(started(
        "inspect",
        "shell",
        &input,
        ShellTool.presentation(&input),
    ));
    let running = app.state.transcript.progressing_parts()[0].clone();
    let completion = mimir_types::PromptCommandSubagentCompletion::new(
        "worker",
        "explore",
        "Read module",
        SubagentRunStatus::Completed,
        "done",
    );
    // The status line names a running poll; the transcript shows no row for it.
    assert_eq!(
        rendered_text(&all_viewport_lines(&app, 80, &mut cache)),
        before
    );
    assert_eq!(
        rendered_text(&all_viewport_lines(&app, 80, &mut cache))
            .matches("sleep 42")
            .count(),
        before.matches("sleep 42").count(),
        "inspection must not reuse command context from history or untrusted arguments"
    );

    app.state
        .transcript
        .record_subagent_completion(completion.clone(), false);
    assert_eq!(app.state.transcript.progressing_parts()[0], running);
    assert!(
        !rendered_text(&all_viewport_lines(&app, 80, &mut cache))
            .contains("Waiting for background terminal")
    );

    app.state.finish_tool(&finished(
        "inspect",
        "shell",
        "done",
        false,
        ToolPresentation::new(ToolDisplayKind::Shell, "Inspected command"),
    ));
    app.state
        .transcript
        .record_subagent_completion(completion, true);
    assert!(matches!(&app.state.transcript.progressing_parts()[0],
        TurnPart::Tool(tool) if tool.status == crate::state::ToolStatus::Done));
    let rendered = rendered_text(&all_viewport_lines(&app, 80, &mut cache));
    assert!(rendered.contains("Inspected command"));
    assert!(!rendered.contains("Waiting for background terminal"));
}

#[tokio::test]
async fn completion_notice_preserves_foreground_thinking_in_both_render_paths() {
    let mut app = App::new();
    stream_thinking(&mut app, 0, "foreground reasoning", ThinkingKind::Summary);
    app.state.transcript.record_subagent_completion(
        mimir_types::PromptCommandSubagentCompletion::new(
            "worker",
            "explore",
            "Read module",
            SubagentRunStatus::Completed,
            "done",
        ),
        false,
    );
    let parts = app.state.transcript.progressing_parts();
    let (_, active) = render_live_parts_segments_with_cache(
        parts,
        80,
        ToolOutputMode::Preview,
        false,
        ThinkingState::Streaming,
        &mut PartsRenderCache::default(),
    );
    assert_eq!(active, Some(0));
    assert!(super::turn::render_active_thinking_segment(parts, 80).is_some());
}

#[tokio::test]
async fn shimmer_frames_reuse_preceding_live_segments() {
    let mut app = App::new();
    stream_text(&mut app, 0, "before");
    app.state.start_tool(started(
        "shell-1",
        mimir_tools::tool_names::SHELL,
        &serde_json::json!({ "command": "printf '%s\\n' ok" }),
        ToolPresentation::new(ToolDisplayKind::Shell, "Run command"),
    ));
    app.state.finish_tool(&finished(
        "shell-1",
        mimir_tools::tool_names::SHELL,
        "ok",
        false,
        ToolPresentation::new(ToolDisplayKind::Shell, "Ran command"),
    ));
    stream_thinking(
        &mut app,
        2,
        "checking the **expanded** reasoning body",
        ThinkingKind::Summary,
    );
    app.state.toggle_details();

    let mut cache = TranscriptRenderCache::default();
    let first = all_viewport_lines(&app, 80, &mut cache);

    assert!(rendered_text(&first).contains("expanded reasoning body"));
    let elapsed_secs = app.state.active_thinking_elapsed_secs();
    let stable_ptrs = cache.progressing_preview_segment_ptrs();
    let render_count = cache.progressing_segment_render_count();

    let wait_started = Instant::now();
    let second = loop {
        let frame = all_viewport_lines(&app, 80, &mut cache);
        if frame != first || wait_started.elapsed() >= Duration::from_millis(500) {
            break frame;
        }
        std::thread::sleep(Duration::from_millis(1));
    };

    assert_ne!(first, second, "the thinking shimmer should still animate");
    assert_eq!(cache.progressing_segment_render_count(), render_count);
    assert_eq!(cache.progressing_preview_segment_ptrs(), stable_ptrs);
    assert_eq!(app.state.active_thinking_elapsed_secs(), elapsed_secs);

    assert!(rendered_text(&second).contains("expanded reasoning body"));
    assert!(rendered_text(&second).contains("printf"));
}

#[tokio::test]
async fn completion_notice_keeps_foreground_text_in_streaming_cache() {
    let mut app = App::new();
    stream_text(&mut app, 0, "Stable paragraph.\n\nGrowing **answer");
    let mut cache = PartsRenderCache::default();
    let (before, _) = render_live_parts_segments_with_cache(
        app.state.transcript.progressing_parts(),
        40,
        ToolOutputMode::Preview,
        false,
        ThinkingState::Streaming,
        &mut cache,
    );
    app.state.transcript.record_subagent_completion(
        mimir_types::PromptCommandSubagentCompletion::new(
            "worker",
            "explore",
            "Read module",
            SubagentRunStatus::Completed,
            "done",
        ),
        false,
    );
    stream_text(&mut app, 0, "** continues.");
    let (after, active) = render_live_parts_segments_with_cache(
        app.state.transcript.progressing_parts(),
        40,
        ToolOutputMode::Preview,
        false,
        ThinkingState::Streaming,
        &mut cache,
    );
    assert!(std::sync::Arc::ptr_eq(&before[0].lines, &after[0].lines));
    assert_eq!(active, None);
}

#[tokio::test]
async fn expanded_subagent_activity_updates_in_place_and_preserves_spawn_model() {
    let mut app = App::new();
    let mut started = ToolStartedUpdate::from_arguments(
        "live-agent",
        "agent",
        &serde_json::json!({"agent":"explore", "description":"Inspect auth", "run_in_background":false}),
        ToolPresentation::new(ToolDisplayKind::Agent, "Run agent"),
    );
    started.invocation_id = Some("live-agent".into());
    app.state.start_tool(started);
    let mut run = SubagentRunPresentation::new(
        "private-id",
        "explore",
        "Inspect auth",
        SubagentRunStatus::Running,
    );
    run.model = Some("provider/spawn-model".into());
    let mut cache = PartsRenderCache::default();
    let mut line_count = None;
    for activity in ["Reading auth.rs", "Testing auth.rs"] {
        let update = app.state.update_live_subagent(
            Some("live-agent"),
            activity,
            &run,
            crate::state::SubagentAnimationOwner::Inline,
        );
        assert!(update.matched && update.changed);
        let (segments, _) = render_live_parts_segments_with_cache(
            app.state.transcript.progressing_parts(),
            100,
            ToolOutputMode::Full,
            false,
            ThinkingState::Complete,
            &mut cache,
        );
        let lines = segments
            .iter()
            .flat_map(|segment| segment.lines.iter())
            .map(line_text)
            .collect::<Vec<_>>();
        assert_eq!(
            lines
                .iter()
                .filter(|line| line.contains("Activity:"))
                .count(),
            1
        );
        let text = lines.join("\n");
        assert!(text.contains(&format!("Activity: {activity}")));
        assert!(text.contains("Model: provider/spawn-model"));
        assert!(!text.contains("private-id"));
        if activity.starts_with("Testing") {
            assert!(!text.contains("Reading auth.rs"));
        }
        if let Some(previous) = line_count {
            assert_eq!(lines.len(), previous);
        }
        line_count = Some(lines.len());
    }
}

#[tokio::test]
async fn inline_subagent_spinners_animate_without_rebuilding_cached_live_segments() {
    let mut app = App::new();
    let mut started = ToolStartedUpdate::from_arguments(
        "agent-call",
        "agent",
        &serde_json::json!({
            "agent": "explore", "brief": {"objective": "Inspect auth"},
            "description": "Find auth files", "run_in_background": false
        }),
        ToolPresentation::new(ToolDisplayKind::Agent, "Run agent"),
    );
    started.invocation_id = Some("agent-call".into());
    app.state.start_tool(started);
    let run = SubagentRunPresentation::new(
        "agent-1",
        "explore",
        "Find auth files",
        SubagentRunStatus::Running,
    );
    let update = app.state.update_live_subagent(
        Some("agent-call"),
        "searching…",
        &run,
        crate::state::SubagentAnimationOwner::Inline,
    );
    assert!(update.matched && update.changed);

    let mut cache = TranscriptRenderCache::default();
    let first_viewport = cache.viewport(&app, 80, 0, u16::MAX);
    assert!(!first_viewport.pending_headers.is_empty());
    let first = first_viewport.visible_lines;
    let live_renders = cache.progressing_segment_render_count();
    let second = cache.viewport(&app, 80, 0, u16::MAX).visible_lines;
    assert_eq!(cache.progressing_segment_render_count(), live_renders);
    assert_eq!(rendered_text(&first), rendered_text(&second));
    assert!(rendered_text(&first).contains('⠋'));
    let mut dim = cache.viewport(&app, 80, 0, u16::MAX);
    let mut bright = dim.clone();
    pulse_pending_headers(&mut dim.visible_lines, &dim.pending_headers, Duration::ZERO);
    pulse_pending_headers(
        &mut bright.visible_lines,
        &bright.pending_headers,
        Duration::from_millis(800),
    );
    assert_ne!(
        rendered_text(&dim.visible_lines),
        rendered_text(&bright.visible_lines)
    );
    assert_ne!(dim.visible_lines, bright.visible_lines);
    for (row, (dim_line, bright_line)) in dim
        .visible_lines
        .iter()
        .zip(&bright.visible_lines)
        .enumerate()
    {
        if dim.pending_headers.contains(&row) {
            assert_eq!(dim_line.spans[1..], bright_line.spans[1..]);
        } else {
            assert_eq!(dim_line, bright_line);
        }
    }

    // Identical glyphs in model text are ordinary content, never animation markers.
    let mut ordinary_text = vec![Line::from("◆︎ ⠋ user-provided text")];
    let unchanged = ordinary_text.clone();
    pulse_pending_headers(&mut ordinary_text, &[], Duration::from_millis(800));
    assert_eq!(ordinary_text, unchanged);

    app.state.push_system("history above the live row");
    let hidden = prepare_transcript_viewport(&app, 80, &mut cache, 0, 1);
    assert!(hidden.pending_headers.is_empty());
}

#[tokio::test]
async fn tool_pulses_follow_pending_status_and_exact_viewport_bounds() {
    for (name, kind, title, input) in [
        (
            "shell",
            ToolDisplayKind::Shell,
            "Run command",
            serde_json::json!({"command": "sleep 1"}),
        ),
        (
            "search_contents_by_grep",
            ToolDisplayKind::FileContentSearch,
            "Search file contents",
            serde_json::json!({"pattern": "TODO", "path": "src"}),
        ),
        (
            "mcp__catalog__search",
            ToolDisplayKind::Mcp,
            "Search model catalog",
            serde_json::json!({"query": "small"}),
        ),
        (
            "plugin_download",
            ToolDisplayKind::Generic,
            "Download model",
            serde_json::json!({"model": "small"}),
        ),
    ] {
        let mut app = App::new();
        app.state.push_system("◆︎ ordinary history");
        let presentation = ToolPresentation::new(kind, title);
        app.state.start_tool(ToolStartedUpdate::from_arguments(
            "pending",
            name,
            &input,
            presentation.clone(),
        ));
        let mut cache = TranscriptRenderCache::default();
        let viewport = cache.viewport(&app, 80, 0, u16::MAX);
        assert_eq!(viewport.pending_headers.len(), 1, "{name}");
        let header = viewport.pending_headers[0];
        assert_eq!(
            viewport.visible_lines[header].spans[0]
                .content
                .trim()
                .trim_end_matches('\u{fe0e}'),
            "◆",
            "only the diamond span pulses: {name}"
        );
        let hidden =
            prepare_transcript_viewport(&app, 80, &mut cache, 0, u16::try_from(header).unwrap());
        assert!(
            hidden.pending_headers.is_empty(),
            "overscan is not visible: {name}"
        );
        let visible = prepare_transcript_viewport(&app, 80, &mut cache, header, 1);
        assert!(!visible.pending_headers.is_empty(), "{name}");
        assert!(
            prepare_transcript_viewport(&app, 80, &mut cache, header, 0)
                .pending_headers
                .is_empty()
        );
        assert!(
            prepare_transcript_viewport(&app, 80, &mut cache, header + 1, 1)
                .pending_headers
                .is_empty()
        );
        app.state
            .finish_tool(&finished("pending", name, "done", false, presentation));
        assert!(
            prepare_transcript_viewport(&app, 80, &mut cache, 0, u16::MAX)
                .pending_headers
                .is_empty(),
            "{name}"
        );
    }
}

#[tokio::test]
async fn live_delta_visits_no_committed_segments_at_ten_thousand_turns() {
    let mut app = App::new();
    app.state.transcript.turns = (0..10_000)
        .map(|index| Turn {
            role: if index % 2 == 0 {
                TurnRole::User
            } else {
                TurnRole::Assistant
            },
            parts: vec![TurnPart::Text(format!("turn {index}").into())],
        })
        .collect();
    let mut cache = TranscriptRenderCache::default();

    let _ = prepare_transcript_viewport(&app, 80, &mut cache, 9_000, 24);
    let visited = cache.committed_segment_visits();
    assert_eq!(visited, 10_000);

    stream_text(&mut app, 0, "live");
    let viewport = prepare_transcript_viewport(&app, 80, &mut cache, 9_000, 24);
    assert_eq!(cache.committed_segment_visits(), visited);
    assert!(viewport.visible_lines.len() <= 26);
}

#[tokio::test]
async fn long_shell_progress_batches_have_constant_render_work_at_large_history() {
    let mut app = App::new();
    app.state.transcript.turns = (0..10_000)
        .map(|index| Turn {
            role: if index % 2 == 0 {
                TurnRole::User
            } else {
                TurnRole::Assistant
            },
            parts: vec![TurnPart::Text(format!("turn {index}").into())],
        })
        .collect();
    app.state.start_tool(ToolStartedUpdate::from_arguments(
        "long-shell",
        "shell",
        &serde_json::json!({"command": "sleep 600"}),
        ToolPresentation::new(ToolDisplayKind::Shell, "Run command"),
    ));

    let mut cache = TranscriptRenderCache::default();
    let _ = prepare_transcript_viewport(&app, 80, &mut cache, 9_000, 24);
    let committed_visits = cache.committed_segment_visits();
    let committed_renders = cache.committed_preview_render_count();
    let committed_segments = cache.segment_count();
    let initial_live_renders = cache.progressing_segment_render_count();
    assert_eq!(committed_visits, 10_000);

    let mut render_work = Vec::new();
    for batch in 0..64 {
        for event in 0..64 {
            app.state
                .update_tool_progress("long-shell", &format!("batch {batch} event {event}"));
        }
        let before = cache.progressing_segment_render_count();
        let _ = prepare_transcript_viewport(&app, 80, &mut cache, 9_000, 24);
        render_work.push(cache.progressing_segment_render_count() - before);
        assert_eq!(cache.committed_segment_visits(), committed_visits);
        assert_eq!(cache.committed_preview_render_count(), committed_renders);
        assert_eq!(cache.segment_count(), committed_segments);
    }

    assert_eq!(render_work.first(), Some(&1));
    assert_eq!(render_work.last(), Some(&1));
    assert!(render_work.iter().all(|work| *work == 1));
    assert_eq!(
        cache.progressing_segment_render_count(),
        initial_live_renders + render_work.len()
    );
    let latest_output =
        app.state
            .transcript
            .progressing_parts()
            .iter()
            .find_map(|part| match part {
                TurnPart::Tool(tool) => tool.output(),
                _ => None,
            });
    assert_eq!(latest_output, Some("batch 63 event 63".into()));
}

#[tokio::test]
async fn live_delta_reuses_committed_selection_descriptors() {
    let mut app = App::new();
    for index in 0..100 {
        app.state.push_user(format!("turn {index}"));
    }
    let mut cache = TranscriptRenderCache::default();
    let before = prepare_transcript_viewport(&app, 80, &mut cache, 0, u16::MAX);
    let descriptors = before.selection_descriptor_ptrs();
    assert!(!descriptors.is_empty());
    let line = before
        .visible_lines
        .iter()
        .position(|line| line_text(line).contains("turn 0"))
        .expect("committed user text");

    stream_text(&mut app, 0, "live");
    let after = prepare_transcript_viewport(&app, 80, &mut cache, 0, u16::MAX);
    assert_eq!(
        descriptors.first(),
        after.selection_descriptor_ptrs().first()
    );
    assert!(rendered_text(&after.visible_lines).contains("live"));
    let mut selection = crate::state::TextSelection::default();
    selection.set_snapshot(after.selection_snapshot(ratatui::layout::Rect::new(0, 0, 80, 24)));
    selection.begin_transcript(crate::state::TranscriptPoint::new(0, line));
    selection.drag_transcript_to(crate::state::TranscriptPoint::new(79, line));
    assert_eq!(selection.selected_text().as_deref(), Some("> turn 0"));
}

#[tokio::test]
async fn transcript_cache_does_not_reuse_turn_lines_across_sessions() {
    let mut first = App::new();
    let mut second = App::new();
    let mut cache = TranscriptRenderCache::default();
    first.state.push_user("old session prompt");
    second.state.push_user("new session prompt");

    let _ = all_viewport_lines(&first, 40, &mut cache);
    let lines = all_viewport_lines(&second, 40, &mut cache);
    let rendered = rendered_text(&lines);

    assert!(rendered.contains("new session prompt"));
    assert!(!rendered.contains("old session prompt"));
}

#[tokio::test]
async fn transcript_cache_epochs_bound_widths_themes_modes_and_mutations_in_one_session() {
    theme::set_active_theme(theme::DEFAULT_THEME_NAME).expect("default theme should load");

    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();
    app.state.push_user("stable prompt");
    app.state.push_system("first reply");

    let initial = all_viewport_lines(&app, 72, &mut cache);
    assert!(rendered_text(&initial).contains("first reply"));
    assert_eq!(cache.segment_count(), 5);

    let _ = all_viewport_lines(&app, 72, &mut cache);
    assert_eq!(cache.segment_count(), 5);

    let narrow = all_viewport_lines(&app, 48, &mut cache);
    assert!(rendered_text(&narrow).contains("first reply"));
    assert_eq!(
        cache.segment_count(),
        5,
        "width change should clear stale segments"
    );

    theme::set_active_theme("catppuccin-mocha").expect("builtin theme should load");
    let themed = all_viewport_lines(&app, 48, &mut cache);
    assert!(rendered_text(&themed).contains("first reply"));
    assert_eq!(
        cache.segment_count(),
        5,
        "theme change should clear stale segments"
    );

    app.state.open_latest_assistant_transcript();
    let latest = all_viewport_lines(&app, 48, &mut cache);
    assert!(rendered_text(&latest).contains("first reply"));
    assert_eq!(
        cache.segment_count(),
        6,
        "latest view reuses text turns and keeps normal chrome for Esc"
    );

    app.state.show_full_session_transcript();
    let full = all_viewport_lines(&app, 48, &mut cache);
    assert!(rendered_text(&full).contains("stable prompt"));
    assert_eq!(
        cache.segment_count(),
        7,
        "full view adds only its header to the shared turns"
    );

    app.state.replace_history(&[
        mimir_types::Message::user("stable prompt"),
        mimir_types::Message::assistant("second reply"),
    ]);
    let mutated = all_viewport_lines(&app, 48, &mut cache);
    let rendered = rendered_text(&mutated);
    assert!(rendered.contains("second reply"));
    assert!(!rendered.contains("first reply"));
    assert_eq!(
        cache.segment_count(),
        5,
        "history replacement returns to normal view without stale turn segments"
    );

    theme::set_active_theme(theme::DEFAULT_THEME_NAME).expect("default theme should load");
}

#[tokio::test]
async fn transcript_cache_invalidates_styled_turn_lines_on_theme_change() {
    theme::set_active_theme(theme::DEFAULT_THEME_NAME).expect("default theme should load");
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();
    app.state.transcript.turns.push(Turn {
        role: TurnRole::Assistant,
        parts: vec![TurnPart::Text("cached assistant answer".into())],
    });

    let default_lines = all_viewport_lines(&app, 80, &mut cache);
    assert!(
        default_lines
            .iter()
            .all(|line| !line_text(line).contains("◆︎"))
    );

    theme::set_active_theme("github-light").expect("builtin theme should load");
    let themed_lines = all_viewport_lines(&app, 80, &mut cache);

    assert_ne!(
        themed_lines, default_lines,
        "theme change should refresh cached styles"
    );

    theme::set_active_theme(theme::DEFAULT_THEME_NAME).expect("default theme should load");
}

#[tokio::test]
async fn transcript_viewport_renders_streaming_thinking_disclosure() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();

    stream_thinking(&mut app, 0, "checking context", ThinkingKind::Hidden);
    let rendered = all_viewport_lines(&app, 80, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered.iter().any(|line| line.contains("Thinking")));
    assert!(
        !rendered
            .iter()
            .any(|line| line.contains("checking context"))
    );
    let thinking_index = rendered
        .iter()
        .position(|line| line.contains("Thinking"))
        .expect("streaming thinking disclosure should render");
    assert_eq!(
        rendered.len(),
        thinking_index + 1,
        "the thinking cell must not add a trailing row that disappears on stop"
    );
}

#[tokio::test]
async fn transcript_viewport_expands_streaming_summary_thinking() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();

    stream_thinking(
        &mut app,
        0,
        "**Considering Cargo workspace**\n\nI might need a Cargo workspace.",
        ThinkingKind::Summary,
    );
    let collapsed = all_viewport_lines(&app, 80, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert!(collapsed.iter().any(|line| line == "∴︎ Thinking... (0s)"));
    assert!(
        !collapsed
            .iter()
            .any(|line| line.contains("I might need a Cargo workspace."))
    );

    app.state.toggle_details();
    let expanded = all_viewport_lines(&app, 80, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert!(
        expanded
            .iter()
            .any(|line| line == "Considering Cargo workspace")
    );
    assert!(
        expanded
            .iter()
            .any(|line| line.contains("I might need a Cargo workspace."))
    );
}

#[tokio::test]
async fn active_user_request_is_not_rendered_inline() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();
    let presentation =
        mimir_tools::ToolPresentation::new(mimir_tools::ToolDisplayKind::UserRequest, "Ask user");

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
    app.state.view.finish_stream();

    let rendered = all_viewport_lines(&app, 80, &mut cache)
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
fn turn_lines_keep_committed_thinking_collapsed() {
    let turn = Turn {
        role: TurnRole::Assistant,
        parts: vec![
            TurnPart::Thinking(ThinkingPart::completed(
                "checking context",
                ThinkingKind::Hidden,
                3_000,
            )),
            TurnPart::Text("done".into()),
        ],
    };

    let rendered = turn_lines(&turn, 80)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "∴︎ Thought for 3s");
    assert!(
        !rendered
            .iter()
            .any(|line| line.contains("checking context"))
    );
    assert_eq!(rendered.last().map(String::as_str), Some("done"));
}

#[test]
fn turn_lines_keep_committed_thinking_between_text_parts() {
    let turn = Turn {
        role: TurnRole::Assistant,
        parts: vec![
            TurnPart::Text("before".into()),
            TurnPart::Thinking(ThinkingPart::completed(
                "checking context",
                ThinkingKind::Hidden,
                2_000,
            )),
            TurnPart::Text("after".into()),
        ],
    };

    let rendered = turn_lines(&turn, 80)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered.iter().any(|line| line == "before"));
    assert!(rendered.iter().any(|line| line == "after"));
    assert!(rendered.iter().any(|line| line == "∴︎ Thought for 2s"));
    assert!(
        !rendered
            .iter()
            .any(|line| line.contains("checking context"))
    );
}

#[test]
fn live_empty_subsecond_thinking_renders_nothing() {
    let parts = vec![
        TurnPart::Thinking(ThinkingPart::completed(
            String::new(),
            ThinkingKind::Hidden,
            999,
        )),
        TurnPart::Text("answer".into()),
    ];

    let rendered = render_parts(
        &parts,
        80,
        ToolOutputMode::Preview,
        ThinkingState::Streaming,
    )
    .iter()
    .map(line_text)
    .collect::<Vec<_>>();

    assert_eq!(rendered, ["answer"]);
}

#[tokio::test]
async fn thinking_stop_keeps_transcript_height_and_viewport_anchor() {
    for width in [80, 24, 16] {
        for details in [false, true] {
            let mut app = App::new();
            app.state.transcript.replace_history(&[Message::user(
                "A stable history row\nAnother stable history row\nOne more history row",
            )]);
            app.state.view.begin_stream();
            stream_thinking(
                &mut app,
                0,
                "**Checking context**\n\nReasoning stays expanded when requested.",
                ThinkingKind::Summary,
            );
            if details {
                app.state.toggle_details();
            }
            let mut cache = TranscriptRenderCache::default();
            let height = super::transcript_total_height(&app, width, &mut cache);
            let active =
                prepare_transcript_viewport(&app, width, &mut cache, height.saturating_sub(4), 4);
            app.state
                .apply_stream_event(&StreamEvent::ContentBlockStop { index: 0 });
            let height = super::transcript_total_height(&app, width, &mut cache);
            let stopped =
                prepare_transcript_viewport(&app, width, &mut cache, height.saturating_sub(4), 4);
            assert_eq!(
                active.total_height, stopped.total_height,
                "stopping thinking must not remove a transcript row: width={width}, details={details}"
            );
            assert_eq!(active.first_line, stopped.first_line);
            assert_eq!(active.visible_lines.len(), stopped.visible_lines.len());
            assert!(app.state.commit_assistant());
            app.state.view.finish_stream();
            let committed =
                prepare_transcript_viewport(&app, width, &mut cache, stopped.first_line, 4);
            assert_eq!(stopped.total_height, committed.total_height);
            assert_eq!(stopped.first_line, committed.first_line);
        }
    }
}

#[tokio::test]
async fn rendered_thinking_stop_preserves_history_rows() {
    use ratatui::{buffer::Buffer, layout::Rect};
    for (width, height) in [(80, 24), (40, 24), (24, 18)] {
        let mut app = App::new();
        app.state
            .transcript
            .replace_history(&[Message::user("history alpha\nhistory beta\nhistory gamma")]);
        app.state.view.begin_stream();
        stream_thinking(&mut app, 0, "late summary", ThinkingKind::Summary);
        let area = Rect::new(0, 0, width, height);
        let mut active = Buffer::empty(area);
        crate::ui::render_app_for_test(&mut app, area, &mut active);
        app.state
            .apply_stream_event(&StreamEvent::ContentBlockStop { index: 0 });
        let mut stopped = Buffer::empty(area);
        crate::ui::render_app_for_test(&mut app, area, &mut stopped);
        let rows = |buffer: &Buffer| {
            (0..height)
                .map(|y| {
                    (0..width)
                        .map(|x| buffer[(x, y)].symbol())
                        .collect::<String>()
                })
                .collect::<Vec<_>>()
        };
        let active = rows(&active);
        let stopped = rows(&stopped);
        let thinking_row = active
            .iter()
            .position(|row| row.contains("Thinking"))
            .unwrap();
        let thought_row = stopped
            .iter()
            .position(|row| row.contains("Thought"))
            .unwrap();
        assert_eq!(thinking_row, thought_row, "width={width}");
        for text in ["history alpha", "history beta", "history gamma"] {
            let before = active.iter().position(|row| row.contains(text)).unwrap();
            let after = stopped.iter().position(|row| row.contains(text)).unwrap();
            assert_eq!(before, after, "{text} moved at width={width}");
        }
        println!("THINKING_FRAME {width}x{height}\n{}", active.join("\n"));
        println!("THOUGHT_FRAME {width}x{height}\n{}", stopped.join("\n"));
    }
}

#[test]
fn late_thinking_header_shows_visible_time_then_total_reasoning_duration() {
    let mut thinking = ThinkingPart::streaming(
        "summary",
        ThinkingKind::Summary,
        Instant::now().checked_sub(Duration::from_secs(10)).unwrap(),
    );
    let mut parts = vec![TurnPart::Thinking(thinking.clone())];
    let mut cache = PartsRenderCache::default();
    let (live, _) = render_live_parts_segments_with_cache(
        &parts,
        80,
        ToolOutputMode::Preview,
        false,
        ThinkingState::Streaming,
        &mut cache,
    );
    assert_eq!(line_text(&live[0].lines[0]), "∴︎ Thinking... (0s)");
    let refreshed = super::turn::render_active_thinking_segment(&parts, 80).unwrap();
    assert_eq!(line_text(&refreshed[0]), "∴︎ Thinking... (0s)");
    thinking.finish();
    parts[0] = TurnPart::Thinking(thinking);
    let (stopped, _) = render_live_parts_segments_with_cache(
        &parts,
        80,
        ToolOutputMode::Preview,
        false,
        ThinkingState::Streaming,
        &mut cache,
    );
    assert_eq!(line_text(&stopped[0].lines[0]), "∴︎ Thought for 10s");
}

#[test]
fn thinking_header_is_one_row_at_narrow_widths_in_both_states() {
    for width in [1, 8, 16, 24, 80] {
        for state in [ThinkingState::Streaming, ThinkingState::Complete] {
            let lines = TranscriptCell::Thinking {
                content: "private reasoning",
                state,
                expanded: false,
                elapsed_secs: 600,
                animation_tick: 0,
            }
            .display_lines(width);
            assert_eq!(
                lines.len(),
                1,
                "thinking is a compact status row: width={width}"
            );
            assert!(lines[0].line.width() <= usize::from(width));
        }
    }
}

#[test]
fn live_turn_lines_show_active_thinking_timer() {
    let parts = vec![
        TurnPart::Thinking(ThinkingPart::completed(
            "old thought",
            ThinkingKind::Hidden,
            1_000,
        )),
        TurnPart::Text("after old".into()),
        TurnPart::Thinking(ThinkingPart::streaming(
            "still checking",
            ThinkingKind::Hidden,
            std::time::Instant::now(),
        )),
    ];

    let rendered = render_parts(
        &parts,
        80,
        ToolOutputMode::Preview,
        ThinkingState::Streaming,
    )
    .iter()
    .map(line_text)
    .collect::<Vec<_>>();

    assert!(rendered.iter().any(|line| line.contains("Thought for 1s")));
    assert!(rendered.iter().any(|line| line == "after old"));
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("Thinking... (0s)"))
    );
    assert!(!rendered.iter().any(|line| line.contains("still checking")));
}

#[test]
fn live_turn_lines_expand_active_raw_thinking() {
    let parts = vec![TurnPart::Thinking(ThinkingPart::streaming(
        "**Considering Cargo workspace**\n\nI might need a Cargo workspace.",
        ThinkingKind::Hidden,
        std::time::Instant::now(),
    ))];

    let rendered = render_parts_with_details(
        &parts,
        80,
        ToolOutputMode::Preview,
        true,
        ThinkingState::Streaming,
    )
    .iter()
    .map(line_text)
    .collect::<Vec<_>>();

    assert!(
        rendered
            .iter()
            .any(|line| line.contains("Thinking... (0s)"))
    );
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("Considering Cargo workspace"))
    );
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("I might need a Cargo workspace."))
    );
}
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
fn streaming_assistant_cache_matches_committed_markdown_and_text_tool_layout() {
    let mut stable_cache = StreamingAssistantMessageCache::default();
    let initial = TranscriptCell::Assistant {
        content: "Stable paragraph.\n\nSuffix",
    }
    .display_line_segments_streaming(80, &mut stable_cache);
    let extended = TranscriptCell::Assistant {
        content: "Stable paragraph.\n\nSuffix grows",
    }
    .display_line_segments_streaming(80, &mut stable_cache);
    assert!(std::sync::Arc::ptr_eq(
        &initial[0].lines,
        &extended[0].lines
    ));
    let cloned = TranscriptCell::Assistant {
        content: "Stable paragraph.\n\nSuffix grows",
    }
    .display_line_segments_streaming(80, &mut stable_cache.clone());
    assert!(std::sync::Arc::ptr_eq(&extended[0].lines, &cloned[0].lines));
    let markdown_fixtures = [
        (
            "wrapped markdown",
            "**Wrapped heading**\n\nA paragraph that wraps across several terminal columns.",
            24,
        ),
        (
            "fenced code",
            "Before the fence.\n\n```rust\nlet answer = 42;\nprintln!(\"{answer}\");\n```",
            28,
        ),
        (
            "list",
            "- First item\n- Second item with a longer description\n- Third item",
            30,
        ),
    ];

    for (name, content, width) in markdown_fixtures {
        let split = content
            .find("\n\n")
            .map_or(content.len() / 2, |index| index.saturating_add(2));
        let mut cache = StreamingAssistantMessageCache::default();
        let _ = streaming_assistant_lines(&content[..split], width, &mut cache);
        let live = streaming_assistant_lines(content, width, &mut cache);
        let committed = TranscriptCell::Assistant { content }.display_lines(width);

        assert_eq!(
            live,
            committed
                .into_iter()
                .map(|line| line.line)
                .collect::<Vec<_>>(),
            "finalized {name} should exactly match its live streaming render"
        );
    }

    let initial_parts = vec![
        TurnPart::Text("Before the tool.".into()),
        TurnPart::Tool(finished_tool(
            "shell-1",
            "shell",
            &serde_json::json!({ "command": "echo ok" }),
            "ok",
        )),
        TurnPart::Text("After **stream".into()),
    ];
    let final_parts = vec![
        TurnPart::Text("Before the tool.".into()),
        TurnPart::Tool(finished_tool(
            "shell-1",
            "shell",
            &serde_json::json!({ "command": "echo ok" }),
            "ok",
        )),
        TurnPart::Text("After **streamed** text.".into()),
    ];
    let mut cache = PartsRenderCache::default();
    let _ = render_live_parts_segments_with_cache(
        &initial_parts,
        40,
        ToolOutputMode::Preview,
        false,
        ThinkingState::Streaming,
        &mut cache,
    );

    let (_, active_thinking_segment) = render_live_parts_segments_with_cache(
        &[TurnPart::Thinking(ThinkingPart::streaming(
            "stable body".to_string(),
            ThinkingKind::Summary,
            std::time::Instant::now(),
        ))],
        40,
        ToolOutputMode::Preview,
        false,
        ThinkingState::Streaming,
        &mut cache,
    );
    assert_eq!(active_thinking_segment, Some(0));
    let live = render_live_parts_segments_with_cache(
        &final_parts,
        40,
        ToolOutputMode::Preview,
        false,
        ThinkingState::Streaming,
        &mut cache,
    )
    .0
    .into_iter()
    .flat_map(|segment| segment.lines.iter().cloned().collect::<Vec<_>>())
    .collect::<Vec<_>>();
    let committed = render_parts(
        &final_parts,
        40,
        ToolOutputMode::Preview,
        ThinkingState::Complete,
    );
    assert_eq!(live, committed);

    let lines = live.iter().map(line_text).collect::<Vec<_>>();
    let before = lines
        .iter()
        .position(|line| line.contains("Before the tool"))
        .expect("leading text should render");
    let tool = lines
        .iter()
        .position(|line| line.contains("echo ok"))
        .expect("tool should render between text parts");
    let after = lines
        .iter()
        .position(|line| line.contains("After streamed text"))
        .expect("trailing streamed text should render");
    assert!(before < tool && tool < after);
    assert_eq!(lines[before + 1], "");
    assert_eq!(lines[tool - 1], "");
    assert_eq!(lines[tool + 2], "");
}

#[test]
fn turn_lines_preserves_text_tool_text_order() {
    let turn = Turn {
        role: TurnRole::Assistant,
        parts: vec![
            TurnPart::Text("before".into()),
            TurnPart::Tool(finished_tool(
                "tool-1",
                "shell",
                &serde_json::json!({ "command": "echo ok" }),
                "ok",
            )),
            TurnPart::Text("after".into()),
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
        .position(|line| line.contains("echo ok"))
        .expect("tool should render");
    let after = rendered
        .iter()
        .position(|line| line.contains("after"))
        .expect("assistant text after tool should render");

    assert!(before < tool);
    assert!(tool < after);
    assert_eq!(rendered[before], "before");
    assert_eq!(rendered[tool], "◆︎ Ran echo ok");
    assert_eq!(rendered[after], "after");
    assert_eq!(rendered[tool - 1], "");
    assert_eq!(rendered[tool + 2], "");
}

#[test]
fn turn_lines_preserve_consecutive_tool_order() {
    let turn = Turn {
        role: TurnRole::Assistant,
        parts: vec![
            TurnPart::Tool(finished_tool(
                "tool-1",
                "shell",
                &serde_json::json!({ "command": "one" }),
                "ok",
            )),
            TurnPart::Tool(finished_tool(
                "tool-2",
                "shell",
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

    assert!(first_tool < second_tool);
}

#[test]
fn adjacent_exploration_tools_group_into_one_cell() {
    let turn = Turn {
        role: TurnRole::Assistant,
        parts: vec![
            TurnPart::Tool(file_read_tool(
                "read-1",
                "src/render.rs",
                979,
                1011,
                "fn render() {}",
            )),
            TurnPart::Tool(search_tool("search-1", "tool_header_lines", "src")),
        ],
    };

    let rendered = turn_lines(&turn, 100)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "◆︎ Explored");
    assert_eq!(rendered[1], "  └ Read src/render.rs:979-1011");
    assert_eq!(rendered[2], "    Search tool_header_lines in src");
    assert_eq!(
        rendered.iter().filter(|line| line.starts_with('◆')).count(),
        1
    );
    assert!(!rendered.iter().any(|line| line.contains("fn render")));
}

#[test]
fn image_view_stays_a_distinct_transcript_activity() {
    let turn = Turn {
        role: TurnRole::Assistant,
        parts: vec![
            TurnPart::Tool(file_read_tool(
                "read-1",
                "src/render.rs",
                1,
                2,
                "fn render() {}",
            )),
            TurnPart::Tool(image_view_tool(
                "image-1",
                "artifacts/screenshots/image.webp",
            )),
        ],
    };

    let rendered = turn_lines(&turn, 100)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "◆︎ Explored");
    assert_eq!(rendered[1], "  └ Read src/render.rs:1-2");
    assert_eq!(rendered[2], "");
    assert_eq!(
        rendered[3],
        "◆︎ View image: artifacts/screenshots/image.webp"
    );
}

#[tokio::test]
async fn pasted_image_attachments_and_image_view_activity_remain_distinct_in_the_transcript() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();
    let placeholder = app
        .state
        .insert_image(ImageSource::base64("image/png", "aW1hZ2U=", None));
    let submitted = app
        .state
        .submit_input()
        .expect("pasted image should submit as an attachment");
    assert_eq!(placeholder, "[Image #1]");
    assert_eq!(submitted.images().len(), 1);

    let input = submitted.into_agent_input();
    assert_eq!(input.images().len(), 1);
    app.state.push_user(input.visible_text());

    let path = "/repo/artifacts/screenshots/pasted.png";
    let arguments = serde_json::json!({ "path": path });
    let presentation = mimir_tools::view_image::ViewImageTool.presentation(&arguments);
    app.state.start_tool(started(
        "image-1",
        "view_image",
        &arguments,
        presentation.clone(),
    ));
    let running = all_viewport_lines(&app, 80, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert!(
        running
            .iter()
            .any(|line| line == "◆︎ Viewing image: /repo/artifacts/screenshots/pasted.png")
    );

    app.state.finish_tool(&finished(
        "image-1",
        "view_image",
        "Attached image for model viewing.",
        false,
        presentation,
    ));
    app.state.commit_assistant();
    let committed = all_viewport_lines(&app, 80, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    let user = committed
        .iter()
        .position(|line| line == "> [Image #1]")
        .expect("pasted attachment should remain a user-side transcript entry");
    let image_view = committed
        .iter()
        .position(|line| line == "◆︎ View image: /repo/artifacts/screenshots/pasted.png")
        .expect("image view should use the semantic completed label");
    assert!(user < image_view);
    assert!(!committed.iter().any(|line| line.contains("view_image")));
    assert!(
        !committed
            .iter()
            .any(|line| line == "◆︎ Viewing Image pasted.png")
    );
}

#[test]
fn reloaded_exploration_tools_with_same_group_id_group_into_one_cell() {
    let turn = Turn {
        role: TurnRole::Assistant,
        parts: vec![
            TurnPart::Tool(with_transcript_group_id(
                file_read_tool("read-1", "src/render.rs", 979, 1011, "fn render() {}"),
                "tool-round-4",
            )),
            TurnPart::Tool(with_transcript_group_id(
                search_tool("search-1", "tool_header_lines", "src"),
                "tool-round-4",
            )),
        ],
    };

    let rendered = turn_lines(&turn, 100)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "◆︎ Explored");
    assert_eq!(rendered[1], "  └ Read src/render.rs:979-1011");
    assert_eq!(rendered[2], "    Search tool_header_lines in src");
    assert_eq!(
        rendered.iter().filter(|line| line.starts_with('◆')).count(),
        1
    );
}

#[test]
fn provisionally_completed_exploration_tool_bridges_ordered_hydration_group() {
    let mut provisional = ToolCall::running(
        "search-1",
        "search_contents_by_grep",
        &serde_json::json!({ "pattern": "tool_header_lines", "path": "src" }),
        ToolPresentation::new(ToolDisplayKind::FileContentSearch, "Search contents"),
    );
    provisional.set_provisional_completion(false);
    let turn = Turn {
        role: TurnRole::Assistant,
        parts: vec![
            TurnPart::Tool(with_transcript_group_id(
                file_read_tool("read-1", "src/render.rs", 979, 1011, "fn render() {}"),
                "tool-round-4",
            )),
            TurnPart::Tool(provisional),
        ],
    };

    let rendered = turn_lines(&turn, 100)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(
        rendered.iter().filter(|line| line.starts_with('◆')).count(),
        1
    );
    assert!(
        rendered
            .iter()
            .any(|line| line == "    Search tool_header_lines in src")
    );
}

#[test]
fn reloaded_exploration_tools_with_different_group_ids_render_separately() {
    let turn = Turn {
        role: TurnRole::Assistant,
        parts: vec![
            TurnPart::Tool(with_transcript_group_id(
                file_read_tool("read-1", "src/a.rs", 1, 2, "a"),
                "tool-round-4",
            )),
            TurnPart::Tool(with_transcript_group_id(
                search_tool("search-1", "needle", "src"),
                "tool-round-5",
            )),
        ],
    };

    let rendered = turn_lines(&turn, 100)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(
        rendered.iter().filter(|line| line == &"◆︎ Explored").count(),
        2
    );
    assert!(rendered.iter().any(|line| line == "  └ Read src/a.rs:1-2"));
    assert!(
        rendered
            .iter()
            .any(|line| line == "  └ Search needle in src")
    );
}

#[test]
fn text_between_exploration_tools_breaks_groups() {
    let turn = Turn {
        role: TurnRole::Assistant,
        parts: vec![
            TurnPart::Text("first note".into()),
            TurnPart::Tool(file_read_tool("read-1", "src/a.rs", 1, 1, "a")),
            TurnPart::Text("second note".into()),
            TurnPart::Tool(search_tool("search-1", "needle", "src")),
        ],
    };

    let rendered = turn_lines(&turn, 100)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    let first_note = rendered
        .iter()
        .position(|line| line == "first note")
        .expect("first text should render");
    let first_group = rendered
        .iter()
        .position(|line| line == "  └ Read src/a.rs:1")
        .expect("read group should render after first text");
    let second_note = rendered
        .iter()
        .position(|line| line == "second note")
        .expect("second text should render between groups");
    let second_group = rendered
        .iter()
        .position(|line| line == "  └ Search needle in src")
        .expect("search group should render after second text");

    assert!(first_note < first_group);
    assert!(first_group < second_note);
    assert!(second_note < second_group);
    assert_eq!(
        rendered.iter().filter(|line| line == &"◆︎ Explored").count(),
        2
    );
}

#[test]
fn thinking_between_exploration_tools_folds_into_the_next_group() {
    for thinking in [
        ThinkingPart::completed(String::new(), ThinkingKind::Hidden, 1_000),
        ThinkingPart::completed(
            "**Need another lookup**\n\nNeed the second file.",
            ThinkingKind::Summary,
            1_000,
        ),
    ] {
        let turn = Turn {
            role: TurnRole::Assistant,
            parts: vec![
                TurnPart::Tool(file_read_tool("read-1", "src/a.rs", 1, 1, "a")),
                TurnPart::Thinking(thinking),
                TurnPart::Tool(search_tool("search-1", "needle", "src")),
            ],
        };

        let rendered = turn_lines(&turn, 100)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        let headers = rendered
            .iter()
            .filter(|line| line.starts_with("◆︎ Explored"))
            .collect::<Vec<_>>();
        assert_eq!(headers.len(), 2, "{rendered:#?}");
        assert_eq!(headers[0], "◆︎ Explored");
        assert!(headers[1].ends_with(" ∴︎ 1s"), "{rendered:#?}");
        assert_eq!(ratatui::text::Span::raw(headers[1].as_str()).width(), 100);
        assert!(!rendered.iter().any(|line| line.contains("Thought for")));
        assert!(!rendered.iter().any(|line| line.contains("second file")));
        let first = rendered
            .iter()
            .position(|line| line == "  └ Read src/a.rs:1")
            .unwrap();
        let second = rendered
            .iter()
            .position(|line| line == "  └ Search needle in src")
            .unwrap();
        assert!(first < second);
    }
}

#[test]
fn standalone_tools_break_exploration_groups() {
    let turn = Turn {
        role: TurnRole::Assistant,
        parts: vec![
            TurnPart::Tool(file_read_tool("read-1", "src/a.rs", 1, 2, "a")),
            TurnPart::Tool(standalone_request_tool("ask-1")),
            TurnPart::Tool(file_read_tool("read-2", "src/b.rs", 3, 3, "b")),
        ],
    };

    let rendered = turn_lines(&turn, 100)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(
        rendered.iter().filter(|line| line == &"◆︎ Explored").count(),
        2
    );
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("Questions 1/1 answered"))
    );
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("answer: Use the default"))
    );
}

#[test]
fn exploration_group_lifecycle_uses_running_and_error_states() {
    let mut running = ToolCall::running(
        "read-running",
        "read_file",
        &serde_json::json!({ "paths": ["src/lib.rs"] }),
        ToolPresentation::new(ToolDisplayKind::FileRead, "Read file"),
    );
    running.output_profile = Some(ToolOutputProfile::FileRead(FileReadProfile {
        files: vec![FileReadEntry {
            path: "src/lib.rs".to_string(),
            start_line: Some(1),
            end_line: Some(1),
            total_lines: 1,
            lines_returned: 0,
            requested_start_line: Some(1),
            requested_end_line: Some(1),
            content_fingerprint: "file-fingerprint".to_string(),
        }],
        content_fingerprint: "result-fingerprint".to_string(),
    }));
    let running_turn = Turn {
        role: TurnRole::Assistant,
        parts: vec![TurnPart::Tool(running)],
    };
    let running_rendered = turn_lines(&running_turn, 100)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    let mut failed = search_tool("search-error", "missing", "src");
    failed.status = crate::state::ToolStatus::Error;
    failed.set_complete_output("command failed");
    let failed_turn = Turn {
        role: TurnRole::Assistant,
        parts: vec![TurnPart::Tool(failed)],
    };
    let failed_rendered = turn_lines(&failed_turn, 100)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(running_rendered[0], "◆︎ Exploring");
    assert_eq!(failed_rendered[0], "◆︎ Search contents");
    assert!(
        failed_rendered
            .iter()
            .any(|line| line == "  └ command failed")
    );
}

#[test]
fn failed_exploration_item_has_a_separate_error_block() {
    let mut failed = search_tool("search-error", "missing", "src");
    failed.status = crate::state::ToolStatus::Error;
    failed.set_complete_output("command failed");
    let turn = Turn {
        role: TurnRole::Assistant,
        parts: vec![
            TurnPart::Tool(file_read_tool("read-1", "src/lib.rs", 1, 2, "content")),
            TurnPart::Tool(failed),
        ],
    };

    let lines = turn_lines(&turn, 100);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered[0], "◆︎ Explored");
    assert_eq!(
        span_fg(&lines[0], "Explored"),
        crate::ui::theme::body_style().fg
    );
    assert!(
        rendered
            .iter()
            .any(|line| line == "  └ Read src/lib.rs:1-2")
    );
    let failed_row = lines
        .iter()
        .find(|line| line_text(line) == "◆︎ Search contents")
        .expect("failed search has its own heading");
    assert_eq!(
        span_fg(failed_row, "Search contents"),
        crate::ui::theme::error_style().fg
    );
    assert!(rendered.iter().any(|line| line == "  └ command failed"));
}

#[test]
fn full_mode_keeps_group_header_and_adds_tool_details() {
    let parts = vec![
        TurnPart::Tool(file_read_tool(
            "read-1",
            "src/render.rs",
            10,
            12,
            "fn render() {}",
        )),
        TurnPart::Tool(search_tool("search-1", "render", "src")),
    ];

    let rendered = render_parts(&parts, 100, ToolOutputMode::Full, ThinkingState::Complete)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "◆︎ Explored");
    assert!(
        rendered
            .iter()
            .any(|line| line == "  └ Read src/render.rs:10-12")
    );
    assert!(
        rendered
            .iter()
            .any(|line| line == "    Search render in src")
    );
    assert!(rendered.iter().any(|line| line == "  └ fn render() {}"));
    assert!(rendered.iter().any(|line| line == "  └ src/match.rs [10]"));
    assert!(!rendered.iter().any(|line| line == "◆︎ Read file"));
    assert!(!rendered.iter().any(|line| line.starts_with("◆︎ Found")));
}

#[test]
fn turn_lines_render_work_duration_as_final_footer() {
    let turn = Turn {
        role: TurnRole::Assistant,
        parts: vec![
            TurnPart::Text("Final assistant text".into()),
            TurnPart::WorkDuration(Duration::from_mins(2)),
        ],
    };

    let rendered = turn_lines(&turn, 80)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "Final assistant text");
    assert_eq!(rendered[1], "");
    assert!(rendered[2].contains("Worked for "));
    assert!(!rendered[2].starts_with("◆︎"));
}

#[tokio::test]
async fn final_work_duration_footer_is_added_only_after_one_minute() {
    let mut short_app = App::new();
    let mut short_cache = TranscriptRenderCache::default();
    stream_text(&mut short_app, 0, "short answer");
    short_app.state.view.stream_started_at = Instant::now().checked_sub(Duration::from_mins(1));
    short_app.finish_agent_turn_for_test();

    let short_rendered = all_viewport_lines(&short_app, 80, &mut short_cache)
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
    stream_text(&mut long_app, 0, "long answer");
    long_app.state.view.stream_started_at = Instant::now().checked_sub(Duration::from_secs(121));
    long_app.finish_agent_turn_for_test();

    let long_rendered = all_viewport_lines(&long_app, 80, &mut long_cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let footer = long_rendered
        .iter()
        .position(|line| line.contains("Worked for"))
        .expect("long completed turn should render a worked-for footer");

    assert_eq!(long_rendered[footer - 1], "");
    assert!(long_rendered[footer].starts_with("└─ Worked for "));
}

#[tokio::test]
async fn work_duration_footer_separates_next_assistant_turn() {
    let mut app = App::new();
    app.state.transcript.turns.push(Turn {
        role: TurnRole::Assistant,
        parts: vec![
            TurnPart::Text("done".into()),
            TurnPart::WorkDuration(Duration::from_mins(2)),
        ],
    });
    app.state.transcript.turns.push(Turn {
        role: TurnRole::Assistant,
        parts: vec![TurnPart::Text("new turn".into())],
    });

    let rendered = all_viewport_lines(&app, 80, &mut TranscriptRenderCache::default())
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let next_turn = rendered
        .iter()
        .position(|line| line.contains("new turn"))
        .expect("next assistant turn should render");

    assert_eq!(rendered[next_turn - 1], "");
}

#[tokio::test]
async fn committed_assistant_turns_keep_spacing_until_user_turn() {
    let mut app = App::new();
    app.state.transcript.turns.push(Turn {
        role: TurnRole::Assistant,
        parts: vec![TurnPart::Tool(finished_tool(
            "tool-1",
            "shell",
            &serde_json::json!({ "command": "find . -name '*.rs'" }),
            "src/main.rs",
        ))],
    });
    app.state.transcript.turns.push(Turn {
        role: TurnRole::Assistant,
        parts: vec![TurnPart::Text("found one".into())],
    });
    app.state.transcript.turns.push(Turn {
        role: TurnRole::User,
        parts: vec![TurnPart::Text("next request".into())],
    });
    app.state.transcript.turns.push(Turn {
        role: TurnRole::Assistant,
        parts: vec![TurnPart::Text("new turn".into())],
    });

    let rendered = all_viewport_lines(&app, 80, &mut TranscriptRenderCache::default())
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

    assert_eq!(rendered[found_one - 1], "");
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
            "shell",
            &serde_json::json!({ "command": "find . -name '*.rs'" }),
            "src/main.rs",
        ))],
    });
    stream_text(&mut app, 0, "continuing");

    let rendered = all_viewport_lines(&app, 80, &mut cache)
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
async fn live_assistant_progress_keeps_spacing_across_local_system_output() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();
    app.state.transcript.turns.push(Turn {
        role: TurnRole::Assistant,
        parts: vec![TurnPart::Tool(standalone_request_tool("ask-1"))],
    });
    app.state
        .transcript
        .push_system("MCP servers\n• docs: connected");
    stream_text(&mut app, 0, "continuing after the answer");

    let rendered = all_viewport_lines(&app, 80, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let mcp = rendered
        .iter()
        .position(|line| line.contains("MCP servers"))
        .expect("local MCP output should render");
    let continuing = rendered
        .iter()
        .position(|line| line.contains("continuing after the answer"))
        .expect("live assistant text should render");

    assert_eq!(rendered[mcp - 1], "");
    assert_eq!(rendered[continuing - 1], "");
}

#[tokio::test]
async fn live_assistant_progress_does_not_reopen_closed_work_duration_footer() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();
    app.state.transcript.turns.push(Turn {
        role: TurnRole::Assistant,
        parts: vec![
            TurnPart::Text("done".into()),
            TurnPart::WorkDuration(Duration::from_mins(2)),
        ],
    });
    stream_text(&mut app, 0, "continuing");

    let rendered = all_viewport_lines(&app, 80, &mut cache)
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
async fn progressing_segments_preserve_tool_call_location() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();

    stream_text(&mut app, 0, "before");
    app.state.start_tool(started(
        "tool-1",
        "shell",
        &serde_json::json!({ "command": "echo ok" }),
        mimir_tools::shell::ShellTool.presentation(&serde_json::json!({"command": "echo ok"})),
    ));
    app.state.finish_tool(&finished(
        "tool-1",
        "shell",
        "ok",
        false,
        mimir_tools::shell::ShellTool.presentation(&serde_json::json!({"command": "echo ok"})),
    ));
    stream_text(&mut app, 2, "after");

    let rendered = all_viewport_lines(&app, 80, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let before = rendered
        .iter()
        .position(|line| line.contains("before"))
        .expect("assistant text before tool should render");
    let tool = rendered
        .iter()
        .position(|line| line.contains("echo ok"))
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
async fn pending_input_never_enters_transcript_views_and_promotes_once() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();
    app.state.push_user("make a plan");
    stream_text(&mut app, 0, "before guidance");
    let live = prepare_transcript_viewport(&app, 80, &mut cache, 0, u16::MAX);

    app.state
        .push_pending_input("steer-1", "steer with DRY and Rust idioms");
    app.state.push_pending_input("follow-1", "queued follow-up");
    for view in 0..3 {
        match view {
            0 => app.state.close_transcript_expansion(),
            1 => app.state.open_latest_assistant_transcript(),
            _ => app.state.show_full_session_transcript(),
        }
        let text = rendered_text(&all_viewport_lines(&app, 80, &mut cache));
        assert!(text.contains("before guidance"), "view {view}");
        assert!(
            !text.contains("steer with DRY") && !text.contains("queued"),
            "view {view} rendered pending input: {text}"
        );
    }
    app.state.close_transcript_expansion();
    let pending = prepare_transcript_viewport(&app, 80, &mut cache, 0, u16::MAX);
    assert_eq!(pending.visible_lines, live.visible_lines);
    assert_eq!(pending.total_height, live.total_height);

    assert!(app.state.discard_pending_input("follow-1"));
    app.state.transcript.commit_assistant();
    assert!(app.state.promote_pending_input("steer-1"));
    assert!(!app.state.promote_pending_input("steer-1"));
    let text = rendered_text(&all_viewport_lines(&app, 80, &mut cache));
    assert_eq!(text.matches("steer with DRY and Rust idioms").count(), 1);
    assert!(!text.contains("queued follow-up"));
    assert!(app.state.transcript.pending_inputs().is_empty());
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
        "shell",
        &serde_json::json!({ "command": "printf" }),
        ToolPresentation::new(ToolDisplayKind::Generic, "Run command"),
    ));
    app.state.finish_tool(&finished(
        "tool-1",
        "shell",
        &output,
        false,
        ToolPresentation::new(ToolDisplayKind::Generic, "Ran command"),
    ));
    app.state.commit_assistant();

    let normal = all_viewport_lines(&app, 80, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert!(normal.iter().any(|line| line == "    line-59"));
    assert!(!normal.iter().any(|line| line == "    line-30"));
    assert!(
        normal
            .iter()
            .any(|line| line.contains("… +56 output lines (Ctrl+T to expand)"))
    );

    app.state.open_latest_assistant_transcript();
    let expanded = all_viewport_lines(&app, 80, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(
        expanded
            .iter()
            .any(|line| line.contains("Transcript for the latest response"))
    );
    assert!(expanded.iter().any(|line| line.contains("line-59")));
    assert!(expanded.iter().any(|line| line == "    line-30"));
}

#[tokio::test]
async fn live_shell_preview_growth_and_ctrl_t_use_current_then_authoritative_output() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();
    let presentation = ToolPresentation::new(ToolDisplayKind::Shell, "Run command");
    app.state.push_user("run it");
    app.state.start_tool(started(
        "tool-live",
        mimir_tools::tool_names::SHELL,
        &serde_json::json!({ "command": "stream output" }),
        presentation.clone(),
    ));

    let first = (0..8)
        .map(|index| format!("line-{index}"))
        .collect::<Vec<_>>()
        .join("\n");
    app.state.append_tool_output("tool-live", first.as_bytes());
    let first_preview = rendered_text(&all_viewport_lines(&app, 80, &mut cache));
    assert!(first_preview.contains("… +4 output lines (Ctrl+T to expand)"));

    let growth = (8..15)
        .map(|index| format!("line-{index}"))
        .collect::<Vec<_>>()
        .join("\n");
    app.state
        .append_tool_output("tool-live", format!("\n{growth}").as_bytes());
    let grown_preview = rendered_text(&all_viewport_lines(&app, 80, &mut cache));
    assert!(grown_preview.contains("… +11 output lines (Ctrl+T to expand)"));
    assert!(!grown_preview.contains("… +4 output lines (Ctrl+T to expand)"));

    app.state.open_latest_assistant_transcript();
    let expanded_live = rendered_text(&all_viewport_lines(&app, 80, &mut cache));
    assert!(expanded_live.contains("line-7"));
    assert!(expanded_live.contains("line-14"));
    assert!(!expanded_live.contains("Ctrl+T to expand"));

    let final_output = (0..21)
        .map(|index| format!("final-{index}"))
        .chain(std::iter::once("authoritative-tail".to_string()))
        .collect::<Vec<_>>()
        .join("\n");
    app.state.finish_tool(&finished(
        "tool-live",
        mimir_tools::tool_names::SHELL,
        &final_output,
        false,
        presentation,
    ));
    app.state.commit_assistant();

    let expanded_final = rendered_text(&all_viewport_lines(&app, 80, &mut cache));
    assert!(expanded_final.contains("authoritative-tail"));
    assert!(!expanded_final.contains("line-14"));
    assert!(!expanded_final.contains("Ctrl+T to expand"));
}

#[tokio::test]
async fn ctrl_t_transcript_expands_full_shell_command() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();
    let command = "printf one\nprintf two\nprintf three\nprintf four\nprintf five";
    let presentation = ToolPresentation::new(ToolDisplayKind::Shell, "Run command");

    app.state.push_user("run it");
    app.state.start_tool(started(
        "tool-1",
        mimir_tools::tool_names::SHELL,
        &serde_json::json!({ "command": command }),
        presentation.clone(),
    ));
    app.state.finish_tool(&finished(
        "tool-1",
        mimir_tools::tool_names::SHELL,
        "done",
        false,
        presentation,
    ));
    app.state.commit_assistant();

    let normal = all_viewport_lines(&app, 80, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert!(
        normal
            .iter()
            .any(|line| line == "  │ … +2 command lines (Ctrl+T to expand)")
    );
    assert!(!normal.iter().any(|line| line.contains("printf five")));

    app.state.open_latest_assistant_transcript();
    let expanded = all_viewport_lines(&app, 80, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert!(expanded.iter().any(|line| line == "  │ printf five"));
    assert!(!expanded.iter().any(|line| line.contains("command lines")));
}

#[tokio::test]
async fn ctrl_t_transcript_expands_read_file_human_output_and_visibility_notes() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();
    let output = "--- /abs/src/lib.rs ---\n[Lines: 10-12 of 30]\nfn main() {}";
    let presentation = ToolPresentation::new(ToolDisplayKind::FileRead, "Read file");
    let profile = ToolOutputProfile::FileRead(FileReadProfile {
        files: vec![FileReadEntry {
            path: "/abs/src/lib.rs".to_string(),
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
    app.state.finish_tool(&finished_tool_for_test(
        "tool-read",
        "read_file",
        output,
        false,
        profile,
        presentation,
        None,
    ));
    app.state.commit_assistant();

    let normal = all_viewport_lines(&app, 100, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert!(normal.iter().any(|line| line.contains("Explored")));
    assert!(normal.iter().any(|line| line.contains("Read lib.rs:10-12")));
    assert!(!normal.iter().any(|line| line.contains("fn main() {}")));

    app.state.open_latest_assistant_transcript();
    let expanded = all_viewport_lines(&app, 100, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(
        expanded
            .iter()
            .any(|line| line.contains("Transcript for the latest response"))
    );
    assert!(expanded.iter().any(|line| line.contains("fn main() {}")));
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
async fn ctrl_t_transcript_expands_latest_assistant_after_compaction() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();
    app.state.transcript.turns.push(Turn {
        role: TurnRole::Assistant,
        parts: vec![TurnPart::Text("old answer".into())],
    });
    app.state.transcript.turns.push(Turn {
        role: TurnRole::System,
        parts: vec![TurnPart::Checkpoint(compaction_outcome())],
    });
    app.state.transcript.turns.push(Turn {
        role: TurnRole::Assistant,
        parts: vec![TurnPart::Text("new answer".into())],
    });

    let normal = all_viewport_lines(&app, 100, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    let compaction_index = normal
        .iter()
        .position(|line| line.contains("◆︎ Manual context has been compressed"))
        .expect("compaction notice should render");
    assert!(compaction_index > 0);
    assert!(normal[compaction_index - 1].trim().is_empty());
    assert!(!normal.iter().any(|line| line.contains("strategy:")));

    app.state.open_latest_assistant_transcript();
    let expanded = all_viewport_lines(&app, 100, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(expanded.iter().any(|line| line.contains("new answer")));
    assert!(
        !expanded
            .iter()
            .any(|line| line.contains("strategy: llm_summary"))
    );
    assert!(
        !expanded
            .iter()
            .any(|line| line.contains("status: succeeded"))
    );
    assert!(
        !expanded
            .iter()
            .any(|line| line.contains("Preserved repository findings"))
    );

    app.state.show_full_session_transcript();
    let full = all_viewport_lines(&app, 100, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert!(full.iter().any(|line| line.contains("new answer")));
    assert!(
        full.iter()
            .any(|line| line.contains("persisted checkpoint"))
    );
    assert!(full.iter().all(|line| {
        !line.contains("History processor:") && !line.contains("Preserved repository findings")
    }));
}

#[tokio::test]
async fn ctrl_t_transcript_expands_latest_compaction_without_new_assistant() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();
    app.state.transcript.turns.push(Turn {
        role: TurnRole::Assistant,
        parts: vec![TurnPart::Text("old answer".into())],
    });
    app.state.transcript.turns.push(Turn {
        role: TurnRole::System,
        parts: vec![TurnPart::Checkpoint(compaction_outcome())],
    });

    let normal = rendered_text(&all_viewport_lines(&app, 100, &mut cache));
    assert!(normal.contains("◆︎ Manual context has been compressed"));
    assert!(!normal.contains("persisted checkpoint"));
    app.state.transcript.toggle_details();
    assert!(
        rendered_text(&all_viewport_lines(&app, 100, &mut cache)).contains("persisted checkpoint")
    );
    app.state.transcript.toggle_details();

    app.state.open_latest_assistant_transcript();
    let expanded = rendered_text(&all_viewport_lines(&app, 100, &mut cache));

    assert!(!expanded.contains("old answer"));
    assert!(expanded.contains("persisted checkpoint"));
    assert!(!expanded.contains("History processor:"));
    assert!(!expanded.contains("Preserved repository findings"));
}

#[tokio::test]
async fn full_session_transcript_includes_previous_turns() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();

    app.state.push_user("first prompt");
    stream_text(&mut app, 0, "first answer");
    app.state.commit_assistant();
    app.state.push_user("second prompt");
    stream_text(&mut app, 0, "second answer");
    app.state.commit_assistant();

    app.state.open_latest_assistant_transcript();
    let latest = all_viewport_lines(&app, 80, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert!(!latest.iter().any(|line| line.contains("first prompt")));
    assert!(latest.iter().any(|line| line.contains("second answer")));

    app.state.show_full_session_transcript();
    let full = all_viewport_lines(&app, 80, &mut cache)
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
    let rendered = all_viewport_lines(&app, 32, &mut cache)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[3], "─".repeat(32));
}

fn workflow_items() -> Vec<mimir_tools::status_update::StatusItem> {
    use mimir_tools::status_update::{StatusItem, StatusItemStatus};

    [
        StatusItemStatus::Completed,
        StatusItemStatus::InProgress,
        StatusItemStatus::Pending,
        StatusItemStatus::Failed,
        StatusItemStatus::Cancelled,
        StatusItemStatus::Pending,
        StatusItemStatus::InProgress,
        StatusItemStatus::Completed,
        StatusItemStatus::Pending,
        StatusItemStatus::Pending,
    ]
    .into_iter()
    .enumerate()
    .map(|(index, status)| StatusItem {
        step: format!("Task {} 界 café e\u{301} full label ending", index + 1),
        active_form: format!("Working {} 界 café e\u{301} active label ending", index + 1),
        status,
        blocked_by: if index == 8 { vec![2, 7] } else { Vec::new() },
    })
    .collect()
}

#[tokio::test]
async fn ctrl_t_current_workflow_is_complete_without_a_response_or_receipt() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();
    app.state.status = crate::state::StatusState::from_items(workflow_items());
    assert!(app.state.transcript.turns.is_empty());
    app.state.open_latest_assistant_transcript();

    for width in [80, 40, 12, 2] {
        let lines = all_viewport_lines(&app, width, &mut cache);
        let text = rendered_text(&lines);
        let collapsed = text
            .chars()
            .filter(|ch| !ch.is_whitespace())
            .collect::<String>();
        let workflow = collapsed
            .split_once("Currentworkflow")
            .expect("workflow heading")
            .1;
        let mut previous = 0;
        for (index, label) in [
            "✓ #1 Task 1",
            "▪ #2 Working 2",
            "▫ #3 Task 3",
            "✖ #4 Task 4",
            "⊘ #5 Task 5",
            "▫ #6 Task 6",
            "▪ #7 Working 7",
            "✓ #8 Task 8",
            "▫ #9 Task 9",
            "▫ #10 Task 10",
        ]
        .into_iter()
        .enumerate()
        {
            let label = label
                .chars()
                .filter(|ch| !ch.is_whitespace())
                .collect::<String>();
            let position = workflow
                .find(&label)
                .unwrap_or_else(|| panic!("missing item {} at width {width}: {text}", index + 1));
            assert!(position >= previous, "source order changed: {text}");
            previous = position;
        }
        assert!(workflow.contains("blockedby#2,#7"), "{text}");
        assert_eq!(workflow.matches("界cafée\u{301}").count(), 10, "{text}");
        assert_eq!(workflow.matches("labelending").count(), 10, "{text}");
        let workflow_start = lines
            .iter()
            .position(|line| line_text(line).contains("Current workflow"));
        if let Some(start) = workflow_start {
            assert!(
                lines[start..]
                    .iter()
                    .all(|line| line.width() <= usize::from(width)),
                "width {width}: {lines:?}"
            );
        }
        let viewport = prepare_transcript_viewport(&app, width, &mut cache, 0, 3);
        let pages = (0..viewport.total_height)
            .step_by(3)
            .flat_map(|offset| {
                prepare_transcript_viewport(&app, width, &mut cache, offset, 3)
                    .visible_lines
                    .into_iter()
                    .take(3)
            })
            .collect::<Vec<_>>();
        assert_eq!(rendered_text(&pages), text);
        assert!(
            viewport.pending_headers.is_empty(),
            "static task glyphs must not animate"
        );
    }

    app.state.close_transcript_expansion();
    assert!(!rendered_text(&all_viewport_lines(&app, 80, &mut cache)).contains("Current workflow"));
    app.state.open_latest_assistant_transcript();
    app.state.show_full_session_transcript();
    assert!(!rendered_text(&all_viewport_lines(&app, 80, &mut cache)).contains("Current workflow"));
}

#[tokio::test]
async fn ctrl_t_current_workflow_status_only_updates_and_removal_keep_response_caches() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();
    stream_text(&mut app, 0, "cached response remains");
    app.state.commit_assistant();
    let normal = rendered_text(&all_viewport_lines(&app, 80, &mut cache));
    let visits = cache.committed_segment_visits();
    let generation = app.state.transcript_generation();
    app.state.open_latest_assistant_transcript();
    let empty = rendered_text(&all_viewport_lines(&app, 80, &mut cache));
    assert!(empty.contains("cached response remains"));
    assert!(!empty.contains("Current workflow"));

    app.state.status.set_items(workflow_items(), 0, 0);
    let first = rendered_text(&all_viewport_lines(&app, 80, &mut cache));
    assert!(first.contains("Current workflow"), "{first}");
    assert!(first.contains("Working 2"));
    assert_eq!(app.state.transcript_generation(), generation);
    let renders = cache.committed_full_render_count();
    let mut changed = workflow_items();
    changed[1].active_form = "Updated active label".into();
    app.state.status.set_items(changed.clone(), 0, 0);
    let updated = rendered_text(&all_viewport_lines(&app, 80, &mut cache));
    assert!(updated.contains("Updated active label"), "{updated}");
    assert!(!updated.contains("Working 2"));
    assert!(updated.contains("blocked by #2, #7"));

    changed[8].blocked_by = vec![7];
    app.state.status.set_items(changed.clone(), 0, 0);
    let blocked = rendered_text(&all_viewport_lines(&app, 80, &mut cache));
    assert!(blocked.contains("blocked by #7"), "{blocked}");
    assert!(!blocked.contains("blocked by #2"));

    changed[1].status = mimir_tools::status_update::StatusItemStatus::Completed;
    app.state.status.set_items(changed.clone(), 0, 0);
    let completed = rendered_text(&all_viewport_lines(&app, 80, &mut cache));
    assert!(completed.contains("✓ #2 Task 2"), "{completed}");
    assert!(!completed.contains("Updated active label"));
    changed[1].step = "New completed label".into();
    app.state.status = crate::state::StatusState::from_items(changed);
    let replaced = rendered_text(&all_viewport_lines(&app, 80, &mut cache));
    assert!(replaced.contains("✓ #2 New completed label"), "{replaced}");
    assert_eq!(cache.committed_full_render_count(), renders);
    assert_eq!(app.state.transcript_generation(), generation);

    app.state.status.set_items(Vec::new(), 0, 0);
    let cleared = rendered_text(&all_viewport_lines(&app, 80, &mut cache));
    assert!(!cleared.contains("Current workflow"));
    assert!(cleared.contains("cached response remains"));
    app.state.close_transcript_expansion();
    assert_eq!(
        rendered_text(&all_viewport_lines(&app, 80, &mut cache)),
        normal
    );
    assert_eq!(cache.committed_segment_visits(), visits);
}

#[tokio::test]
async fn ctrl_t_current_workflow_survives_compaction_and_does_not_leak_across_sessions() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();
    stream_text(&mut app, 0, "before compression");
    app.state.commit_assistant();
    app.state.status.set_items(workflow_items(), 0, 0);
    app.state.open_latest_assistant_transcript();
    assert!(rendered_text(&all_viewport_lines(&app, 80, &mut cache)).contains("Working 7"));

    app.state
        .transcript
        .replace_history(&[Message::assistant("retained summary")]);
    app.state.transcript.turns.push(Turn {
        role: TurnRole::System,
        parts: vec![TurnPart::Checkpoint(compaction_outcome())],
    });
    app.state.open_latest_assistant_transcript();
    let compacted = rendered_text(&all_viewport_lines(&app, 80, &mut cache));
    assert!(compacted.contains("Current workflow"), "{compacted}");
    assert!(compacted.contains("Task 10"));
    assert!(!compacted.contains("before compression"));

    let mut second = App::new();
    second.state.open_latest_assistant_transcript();
    let fresh = rendered_text(&all_viewport_lines(&second, 80, &mut cache));
    assert!(fresh.contains("No response transcript yet"));
    assert!(!fresh.contains("Current workflow"));
    second.state.status.set_items(
        vec![mimir_tools::status_update::StatusItem {
            step: "New session task".into(),
            active_form: "New session working".into(),
            status: mimir_tools::status_update::StatusItemStatus::InProgress,
            blocked_by: vec![],
        }],
        0,
        0,
    );
    let new = rendered_text(&all_viewport_lines(&second, 80, &mut cache));
    assert!(new.contains("New session working"), "{new}");
    assert!(!new.contains("Task 10"));
}

#[tokio::test]
async fn latest_transcript_cache_reuses_committed_segments_until_source_changes() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();

    stream_text(&mut app, 0, "first");
    app.state.commit_assistant();
    app.state.open_latest_assistant_transcript();

    let _ = all_viewport_lines(&app, 80, &mut cache);
    let _ = all_viewport_lines(&app, 80, &mut cache);
    assert_eq!(cache.committed_full_render_count(), 1);

    stream_text(&mut app, 0, "streaming");
    let _ = all_viewport_lines(&app, 80, &mut cache);
    assert_eq!(cache.committed_full_render_count(), 1);

    app.state.commit_assistant();
    let _ = all_viewport_lines(&app, 80, &mut cache);
    assert_eq!(cache.committed_full_render_count(), 2);
}

#[tokio::test]
async fn full_session_streaming_reuses_committed_full_segments() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();

    app.state.push_user("first prompt");
    stream_text(&mut app, 0, "first answer");
    app.state.commit_assistant();
    app.state.open_latest_assistant_transcript();
    app.state.show_full_session_transcript();

    let _ = all_viewport_lines(&app, 80, &mut cache);
    assert_eq!(cache.committed_full_render_count(), 1);

    stream_text(&mut app, 0, "a");
    let _ = all_viewport_lines(&app, 80, &mut cache);
    assert_eq!(cache.committed_full_render_count(), 1);

    stream_text(&mut app, 0, "b");
    let lines = all_viewport_lines(&app, 80, &mut cache);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();
    assert_eq!(cache.committed_full_render_count(), 1);
    assert!(rendered_text(&lines).contains("ab"));
    let live = rendered
        .iter()
        .position(|line| line.contains("ab"))
        .expect("live assistant text should render in full transcript");
    assert_eq!(rendered[live - 1], "");
}

#[tokio::test]
#[ignore = "manual performance-profile shell streaming probe"]
async fn shell_streaming_profile() {
    let mut app = App::new();
    for index in 0..32 {
        stream_text(
            &mut app,
            index,
            &format!(
                "Earlier block {index}\n\n```rust\n{}\n```",
                "let value = 42;\n".repeat(40)
            ),
        );
    }
    app.state.start_tool(ToolStartedUpdate::from_arguments(
        "profile-shell",
        "shell",
        &serde_json::json!({"command": "printf streaming"}),
        ToolPresentation::new(ToolDisplayKind::Shell, "Run command"),
    ));
    stream_thinking(&mut app, 33, "checking output", ThinkingKind::Summary);
    // This profiles shell-output reuse, not the wall-clock thinking header.
    // Complete thinking so an elapsed-second boundary cannot invalidate the key.
    app.state
        .apply_stream_event(&StreamEvent::ContentBlockStop { index: 33 });
    assert!(app.state.active_thinking_elapsed_secs().is_none());

    let mut cache = TranscriptRenderCache::default();
    let chunk = "x".repeat(8 * 1024);
    let mut append_total = Duration::ZERO;
    let mut prepare_total = Duration::ZERO;
    let mut uncached_total = Duration::ZERO;

    for _ in 0..32 {
        let started = Instant::now();
        assert!(
            app.state
                .transcript
                .append_tool_output("profile-shell", chunk.as_bytes())
        );
        append_total += started.elapsed();

        let started = Instant::now();
        let _ = prepare_transcript_viewport(&app, 80, &mut cache, 0, 24);
        prepare_total += started.elapsed();
        let started = Instant::now();
        let _ = prepare_transcript_viewport(&app, 80, &mut TranscriptRenderCache::default(), 0, 24);
        uncached_total += started.elapsed();

        let renders = cache.progressing_segment_render_count();
        let _ = prepare_transcript_viewport(&app, 80, &mut cache, 0, 24);
        assert_eq!(cache.progressing_segment_render_count(), renders);
    }

    eprintln!(
        "chunks=32 prior_blocks=32 append_us={} cached_prepare_us={} uncached_prepare_us={} stable_segment_renders={}",
        append_total.as_micros(),
        prepare_total.as_micros(),
        uncached_total.as_micros(),
        cache.progressing_segment_render_count(),
    );
}

#[tokio::test]
async fn expansion_preserves_rendering_and_releases_expanded_renders_on_close() {
    let mut app = App::new();
    app.state.transcript.turns = vec![Turn {
        role: TurnRole::Assistant,
        parts: vec![
            TurnPart::Text("[docs](https://example.com)\n\n```rust\nfn main() {}\n```".into()),
            TurnPart::Tool(finished_tool(
                "shell",
                "shell",
                &serde_json::json!({"command":"ls"}),
                &"output\n".repeat(40),
            )),
        ],
    }];
    let mut cache = TranscriptRenderCache::default();
    let mut normal_footprint = None;
    for _ in 0..3 {
        for view in 0..4 {
            match view {
                1 => app.state.transcript.open_latest_assistant(),
                2 => {
                    assert!(app.state.transcript.show_full_session());
                }
                _ => app.state.close_transcript_expansion(),
            }
            let viewport = prepare_transcript_viewport(&app, 80, &mut cache, 0, 60);
            let mut fresh = TranscriptRenderCache::default();
            let expected = prepare_transcript_viewport(&app, 80, &mut fresh, 0, 60);
            assert_eq!(viewport.visible_lines, expected.visible_lines);
            assert_eq!(viewport.annotations.len(), expected.annotations.len());
            for (actual, expected) in viewport.annotations.iter().zip(&expected.annotations) {
                assert_eq!(actual.row, expected.row);
                assert_eq!(actual.annotations, expected.annotations);
            }
            assert_eq!(viewport.total_height, expected.total_height);
            if view == 3 {
                let footprint = *normal_footprint.get_or_insert(cache.segment_count());
                assert_eq!(
                    cache.segment_count(),
                    footprint,
                    "expansion cycles grew the normal cache"
                );
                assert_eq!(
                    cache.mode_block_count(ToolOutputMode::Full),
                    0,
                    "expanded tool renders survived close"
                );
            }
            assert_eq!(
                app.state.transcript.turns.len(),
                1,
                "durable source is untouched"
            );
        }
    }
}

fn push_mixed_tool_history(app: &mut App, turns: usize) {
    for index in 0..turns {
        stream_text(
            app,
            0,
            &format!("Answer {index}\n\n```rust\nfn turn_{index}() {{}}\n```"),
        );
        let id = format!("shell-{index}");
        let input = serde_json::json!({"command": format!("ls {index}")});
        let presentation = mimir_tools::shell::ShellTool.presentation(&input);
        app.state
            .start_tool(started(&id, "shell", &input, presentation.clone()));
        app.state.finish_tool(&finished(
            &id,
            "shell",
            &format!("output {index}\n").repeat(40),
            false,
            presentation,
        ));
        app.state.commit_assistant();
    }
}

#[tokio::test]
async fn ctrl_t_then_esc_reuses_normal_layout_without_revisiting_history() {
    let mut app = App::new();
    push_mixed_tool_history(&mut app, 200);
    let mut cache = TranscriptRenderCache::default();
    let normal = prepare_transcript_viewport(&app, 80, &mut cache, 0, 40);
    let visits = cache.committed_segment_visits();
    assert_eq!(visits, 200);

    for _ in 0..3 {
        app.state.open_latest_assistant_transcript();
        let latest = all_viewport_lines(&app, 80, &mut cache);
        assert!(rendered_text(&latest).contains("output 199"));
        let renders = super::turn::mode_block_render_count();
        app.state.close_transcript_expansion();
        let restored = prepare_transcript_viewport(&app, 80, &mut cache, 0, 40);
        assert_eq!(restored.visible_lines, normal.visible_lines);
        assert_eq!(restored.total_height, normal.total_height);
        assert_eq!(
            cache.committed_segment_visits(),
            visits,
            "Esc traversed unchanged history"
        );
        assert_eq!(super::turn::mode_block_render_count(), renders);
        assert_eq!(cache.mode_block_count(ToolOutputMode::Full), 0);
    }
}

#[tokio::test]
async fn history_change_while_expanded_rebuilds_normal_view_from_cached_tool_blocks() {
    let mut app = App::new();
    push_mixed_tool_history(&mut app, 50);
    let mut cache = TranscriptRenderCache::default();
    drop(prepare_transcript_viewport(&app, 80, &mut cache, 0, 40));
    app.state.open_latest_assistant_transcript();
    app.state.show_full_session_transcript();
    drop(prepare_transcript_viewport(&app, 80, &mut cache, 0, 40));
    app.state.push_system("arrived while expanded");
    drop(prepare_transcript_viewport(&app, 80, &mut cache, 0, 40));

    let renders = super::turn::mode_block_render_count();
    app.state.close_transcript_expansion();
    let restored = all_viewport_lines(&app, 80, &mut cache);
    assert_eq!(
        super::turn::mode_block_render_count(),
        renders,
        "normal tool blocks were rendered again"
    );
    let expected = all_viewport_lines(&app, 80, &mut TranscriptRenderCache::default());
    assert_eq!(restored, expected);
    assert!(rendered_text(&restored).contains("arrived while expanded"));
    assert_eq!(cache.mode_block_count(ToolOutputMode::Full), 0);
}

#[tokio::test]
async fn mixed_committed_turn_reuses_text_across_output_modes() {
    let mut app = App::new();
    app.state.transcript.turns.push(Turn {
        role: TurnRole::Assistant,
        parts: vec![
            TurnPart::Text("```rust\nfn main() {}\n```".into()),
            TurnPart::Tool(finished_tool(
                "mixed",
                "shell",
                &serde_json::json!({"command":"ls"}),
                &"output\n".repeat(40),
            )),
        ],
    });
    let mut cache = TranscriptRenderCache::default();
    let before = super::turn::text_render_count();
    drop(prepare_transcript_viewport(&app, 80, &mut cache, 0, 24));
    assert_eq!(super::turn::text_render_count(), before + 1);
    for _ in 0..3 {
        app.state.transcript.open_latest_assistant();
        assert!(app.state.transcript.show_full_session());
        drop(prepare_transcript_viewport(&app, 80, &mut cache, 0, 24));
        app.state.close_transcript_expansion();
        drop(prepare_transcript_viewport(&app, 80, &mut cache, 0, 24));
        assert_eq!(
            super::turn::text_render_count(),
            before + 1,
            "unchanged text was re-rendered"
        );
    }
    drop(prepare_transcript_viewport(&app, 120, &mut cache, 0, 24));
    assert_eq!(
        super::turn::text_render_count(),
        before + 2,
        "resize must rewrap text"
    );
}

// glibc statistics observe live malloc storage without replacing the allocator.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn tui_profile_sample(phase: &str, fields: serde_json::Value) {
    #[repr(C)]
    struct Mallinfo2 {
        arena: usize,
        ordblks: usize,
        smblks: usize,
        hblks: usize,
        hblkhd: usize,
        usmblks: usize,
        fsmblks: usize,
        uordblks: usize,
        fordblks: usize,
        keepcost: usize,
    }
    unsafe extern "C" {
        fn mallinfo2() -> Mallinfo2;
    }
    // SAFETY: glibc's no-argument, by-value statistics API; layout matches malloc.h.
    let heap = unsafe { mallinfo2() };
    let memory = std::fs::read_to_string("/proc/self/smaps_rollup").expect("Linux memory stats");
    let memory = memory
        .lines()
        .filter_map(|line| {
            let (key, value) = line.split_once(':')?;
            matches!(key, "Rss" | "Pss" | "Anonymous")
                .then(|| (key.to_string(), value.trim().to_string()))
        })
        .collect::<std::collections::BTreeMap<_, _>>();
    let mut record = serde_json::json!({"kind":"tui_memory", "phase":phase,
        "live_malloc_bytes":heap.uordblks + heap.hblkhd, "free_arena_bytes":heap.fordblks,
        "memory":memory,"text_renders":super::turn::text_render_count()});
    record["fields"] = fields;
    println!("{record}");
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn tui_profile_interactions(app: &mut App, cache: &mut TranscriptRenderCache) {
    let mut toggles = Vec::new();
    for _ in 0..4 {
        let started = Instant::now();
        app.state.transcript.open_latest_assistant();
        assert!(app.state.transcript.show_full_session());
        drop(prepare_transcript_viewport(app, 80, cache, 0, 24));
        let open_us = started.elapsed().as_micros();
        let started = Instant::now();
        app.state.close_transcript_expansion();
        drop(prepare_transcript_viewport(app, 80, cache, 0, 24));
        toggles.push((open_us, started.elapsed().as_micros()));
    }
    tui_profile_sample(
        "repeated_toggles",
        serde_json::json!({"open_close_us":toggles}),
    );
    let visits = cache.committed_segment_visits();
    let height = prepare_transcript_viewport(app, 80, cache, 0, 24).total_height;
    let started = Instant::now();
    for index in 0..100 {
        drop(prepare_transcript_viewport(
            app,
            80,
            cache,
            index * height / 100,
            24,
        ));
    }
    tui_profile_sample(
        "scroll",
        serde_json::json!({"frames":100,"elapsed_us":started.elapsed().as_micros()}),
    );
    let mut stream_us = Vec::new();
    for _ in 0..32 {
        let started = Instant::now();
        stream_text(app, 0, "streamed text\n");
        drop(prepare_transcript_viewport(app, 80, cache, height, 24));
        stream_us.push(started.elapsed().as_micros());
    }
    assert_eq!(
        cache.committed_segment_visits(),
        visits,
        "scroll/stream must not walk committed history"
    );
    tui_profile_sample(
        "stream",
        serde_json::json!({"frames":32,"frame_us":stream_us}),
    );
    for width in [120, 80] {
        let started = Instant::now();
        drop(prepare_transcript_viewport(app, width, cache, 0, 24));
        tui_profile_sample(
            &format!("resize_{width}"),
            serde_json::json!({"prepare_us":started.elapsed().as_micros()}),
        );
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[tokio::test]
#[ignore = "manual production transcript ownership/memory probe"]
async fn tui_memory_profile() {
    use std::hash::{Hash, Hasher};
    let env = |name: &str, default: usize| {
        std::env::var(name).ok().map_or(default, |value| {
            value.parse::<usize>().expect("integer profile setting")
        })
    };
    let blocks = env("MIMIR_TUI_BLOCKS", 128).clamp(1, 512);
    let bytes = env("MIMIR_TUI_BLOCK_BYTES", 16_384).clamp(16_384, 65_536);
    assert!(blocks * bytes <= 8 * 1024 * 1024);
    let language = std::env::var("MIMIR_TUI_LANGUAGE").unwrap_or_else(|_| "rust".into());
    assert!(matches!(language.as_str(), "rust" | "mimir-plain"));
    let mixed = std::env::var("MIMIR_TUI_MIXED").is_ok_and(|value| value == "1");
    let mode = std::env::var("MIMIR_TUI_MODE").unwrap_or_else(|_| "toggle".into());
    let phases: &[&str] = match mode.as_str() {
        "preview" => &["preview"],
        "full" => &["full"],
        "toggle" => &["preview", "full", "closed"],
        _ => panic!("unknown profile mode"),
    };
    // Confirm that the identical-code negative control actually bypasses highlighting.
    let control = crate::ui::highlight::highlight_code_to_styled_spans("let x = 1;", &language);
    assert_eq!(control.is_some(), language == "rust");
    drop(control);
    tui_profile_sample(
        "baseline",
        serde_json::json!({"blocks":blocks,"block_bytes":bytes,"language":language,"mode":mode}),
    );
    let mut app = App::new();
    for index in 0..blocks {
        let mut code = format!("// unique block {index:04}\n");
        let row = "pub fn transform(value: usize) -> Result<usize, String> { value.checked_mul(17).ok_or_else(|| format!(\"overflow: {value}\")) }\n";
        while code.len() + row.len() <= bytes {
            code.push_str(row);
        }
        code.extend(std::iter::repeat_n(' ', bytes - code.len()));
        let mut parts = vec![TurnPart::Text(
            format!("```{language}\n{code}\n```\n\n").into(),
        )];
        if mixed {
            parts.push(TurnPart::Tool(finished_tool(
                &format!("tool-{index}"),
                "shell",
                &serde_json::json!({"command":"ls"}),
                &"output\n".repeat(20),
            )));
        }
        app.state.transcript.turns.push(Turn {
            role: TurnRole::Assistant,
            parts,
        });
    }
    tui_profile_sample("source", serde_json::json!({"code_bytes":blocks * bytes}));
    let mut cache = TranscriptRenderCache::default();
    for &phase in phases {
        if phase == "full" {
            app.state.transcript.open_latest_assistant();
            assert!(app.state.transcript.show_full_session());
        } else if phase == "closed" {
            app.state.close_transcript_expansion();
        }
        // A single current-width production cache and a 24-row viewport, never a
        // retained second rendered view. Scan rows only to count materialized spans.
        let started = Instant::now();
        let height = prepare_transcript_viewport(&app, 80, &mut cache, 0, 24).total_height;
        tui_profile_sample(
            &format!("{phase}_first_viewport"),
            serde_json::json!({
                "height":height,"segments":cache.segment_count(),"width":80,"viewport_rows":24,
                "prepare_us":started.elapsed().as_micros()
            }),
        );
        let (mut lines, mut spans, mut text_bytes, mut span_storage) = (0, 0, 0, 0);
        let mut rendered_hash = std::collections::hash_map::DefaultHasher::new();
        for offset in (0..height).step_by(24) {
            let viewport = prepare_transcript_viewport(&app, 80, &mut cache, offset, 24);
            for line in viewport.visible_lines.iter().take(24) {
                line.spans.hash(&mut rendered_hash);
                lines += 1;
                spans += line.spans.len();
                span_storage +=
                    line.spans.len() * std::mem::size_of::<ratatui::text::Span<'static>>();
                text_bytes += line
                    .spans
                    .iter()
                    .map(|span| span.content.len())
                    .sum::<usize>();
            }
        }
        assert_eq!(lines, height);
        tui_profile_sample(
            phase,
            serde_json::json!({"height":height,"lines":lines,"spans":spans,
            "span_struct_bytes":span_storage,"rendered_text_bytes":text_bytes,
            "segments":cache.segment_count(),"rendered_hash":rendered_hash.finish()}),
        );
    }
    if mode == "toggle" {
        tui_profile_interactions(&mut app, &mut cache);
    }

    drop(cache);
    tui_profile_sample("cache_dropped", serde_json::json!({}));
    drop(app);
    tui_profile_sample("app_dropped", serde_json::json!({}));
}

#[tokio::test]
#[ignore = "manual release-profile TUI scaling probe"]
async fn long_session_profile() {
    for turn_count in [100usize, 1_000, 10_000] {
        let mut app = App::new();
        app.state.transcript.turns = (0..turn_count)
            .map(|index| Turn {
                role: if index % 2 == 0 {
                    TurnRole::User
                } else {
                    TurnRole::Assistant
                },
                parts: vec![TurnPart::Text(format!("turn {index}").into())],
            })
            .collect();
        let mut cache = TranscriptRenderCache::default();

        let started = Instant::now();
        let viewport = prepare_transcript_viewport(&app, 80, &mut cache, 0, 24);
        let initial = started.elapsed();

        stream_text(&mut app, 0, "live");
        let started = Instant::now();
        let live = prepare_transcript_viewport(&app, 80, &mut cache, turn_count, 24);
        let streaming = started.elapsed();

        let started = Instant::now();
        let _ = prepare_transcript_viewport(&app, 80, &mut cache, turn_count / 2, 24);
        let scrolling = started.elapsed();

        let started = Instant::now();
        let _ = prepare_transcript_viewport(&app, 120, &mut cache, turn_count / 2, 40);
        let resize = started.elapsed();

        let started = Instant::now();
        std::hint::black_box(live.selection_snapshot(ratatui::layout::Rect::new(0, 0, 80, 24)));
        let selection = started.elapsed();
        std::hint::black_box(viewport);

        eprintln!(
            "turns={turn_count} initial_us={} stream_us={} scroll_us={} resize_us={} selection_us={}",
            initial.as_micros(),
            streaming.as_micros(),
            scrolling.as_micros(),
            resize.as_micros(),
            selection.as_micros(),
        );
    }
}

#[test]
fn live_block_cache_reuses_unchanged_content_and_refreshes_earlier_updates() {
    let mut parts = vec![
        TurnPart::Text("Before **the tools**.".into()),
        TurnPart::Tool(finished_tool(
            "first",
            "shell",
            &serde_json::json!({"command":"echo first"}),
            "first output",
        )),
        TurnPart::Text("Between tools.".into()),
        TurnPart::Tool(ToolCall::running(
            "live",
            "shell",
            &serde_json::json!({"command":"echo live"}),
            ToolPresentation::new(ToolDisplayKind::Shell, "Run command"),
        )),
    ];
    let mut cache = PartsRenderCache::default();
    let mut initial = None;
    for step in 0..5 {
        if step == 1
            && let TurnPart::Tool(tool) = &mut parts[3]
        {
            tool.append_live_output(b"new live output");
        }
        if step == 2
            && let TurnPart::Tool(tool) = &mut parts[1]
        {
            tool.status = crate::state::ToolStatus::Error;
            tool.set_complete_output("corrected earlier result");
        }
        if step == 3 {
            parts.remove(2);
            parts.swap(1, 2);
        }
        let width = if step == 4 { 24 } else { 80 };
        let mode = if step == 4 {
            ToolOutputMode::Full
        } else {
            ToolOutputMode::Preview
        };
        let rendered = render_live_parts_segments_with_cache(
            &parts,
            width,
            mode,
            false,
            ThinkingState::Streaming,
            &mut cache,
        )
        .0;
        let expected = render_live_parts_segments_with_cache(
            &parts,
            width,
            mode,
            false,
            ThinkingState::Streaming,
            &mut PartsRenderCache::default(),
        )
        .0;
        assert_eq!(rendered.len(), expected.len());
        for (actual, expected) in rendered.iter().zip(&expected) {
            assert_eq!(actual.lines, expected.lines, "step {step}");
            assert_eq!(actual.pending_headers, expected.pending_headers);
        }
        if step == 0 {
            initial = Some(rendered);
        } else if step == 1 {
            let initial = initial.as_ref().unwrap();
            assert!(std::sync::Arc::ptr_eq(
                &initial[0].lines,
                &rendered[0].lines
            ));
            assert!(std::sync::Arc::ptr_eq(
                &initial[2].lines,
                &rendered[2].lines
            ));
        }
    }
}

#[tokio::test]
async fn direct_shell_updates_invalidate_only_the_changed_turn() {
    let mut app = App::new();
    app.state.push_user("earlier message");
    app.state.transcript.begin_live_shell("echo live");
    let mut cache = TranscriptRenderCache::default();
    let _ = all_viewport_lines(&app, 80, &mut cache);
    let earlier = app.state.transcript.turn_render_version(0);
    app.state
        .transcript
        .append_live_shell_output(b"live output");
    assert!(rendered_text(&all_viewport_lines(&app, 80, &mut cache)).contains("live output"));
    app.state
        .transcript
        .finish_live_shell("echo live", "final output", true, Some(42));
    let text = rendered_text(&all_viewport_lines(&app, 80, &mut cache));
    assert!(text.contains("final output"));
    assert!(!text.contains("live output"));
    assert!(text.contains("error"));
    assert_eq!(app.state.transcript.turn_render_version(0), earlier);
}

#[tokio::test]
async fn link_targets_follow_streaming_viewports_and_resize() {
    let mut app = App::new();
    app.state.begin_stream();
    stream_text(&mut app, 0, "[same](https://one.example)\n\n");
    let mut cache = TranscriptRenderCache::default();
    // The startup splash grows with every discovered instruction file (project
    // or user `AGENTS.md`), so locate the streamed link's row instead of
    // assuming a fixed-height window at scroll 0 happens to contain it.
    let full = prepare_transcript_viewport(&app, 24, &mut cache, 0, u16::MAX);
    let row = full
        .annotations
        .iter()
        .find(|row| {
            row.annotations
                .iter()
                .any(|link| link.destination == "https://one.example")
        })
        .expect("streamed link should be annotated")
        .row;
    let first = prepare_transcript_viewport(&app, 24, &mut cache, row, 1);
    assert_eq!(first.annotations.len(), 1);
    assert_eq!(first.annotations[0].row, 0);
    assert_eq!(first.visible_lines[0], full.visible_lines[row]);
    stream_text(
        &mut app,
        0,
        "[same](https://two.example/a/long/path/to/retain)\n\nTail",
    );
    for width in [24, 80] {
        let full = prepare_transcript_viewport(&app, width, &mut cache, 0, u16::MAX);
        let row = full
            .annotations
            .iter()
            .find(|row| {
                row.annotations
                    .iter()
                    .any(|link| link.destination == "https://two.example/a/long/path/to/retain")
            })
            .unwrap();
        let cropped = prepare_transcript_viewport(&app, width, &mut cache, row.row, 1);
        assert_eq!(cropped.annotations.len(), 1);
        assert_eq!(cropped.annotations[0].row, 0);
        assert!(
            cropped.annotations[0]
                .annotations
                .iter()
                .any(|link| link.destination == "https://two.example/a/long/path/to/retain")
        );
        assert_eq!(cropped.visible_lines[0], full.visible_lines[row.row]);
    }
}

#[test]
fn styled_and_interrupted_calls_render_the_same_live_and_on_replay() {
    let start = ToolPresentation::new(ToolDisplayKind::Generic, "Create task");
    let style = |item: &str| mimir_types::ToolRowStyle {
        title: Some("Creating task".into()),
        quiet: false,
        group: Some(mimir_types::ToolRowGroup {
            key: "tasks".into(),
            label: "Started tasks".into(),
            item: item.into(),
        }),
        subagent: None,
    };
    let calls = [
        ("a", "Bug fix PR", false),
        ("b", "SFT comparison", false),
        ("c", "Eval", true),
    ];
    let mut live = crate::state::TranscriptState::default();
    let mut messages = Vec::new();
    let mut results = Vec::new();
    for (id, item, interrupted) in calls {
        live.start_tool(started(
            id,
            "create_task",
            &serde_json::json!({}),
            start.clone(),
        ));
        assert!(live.style_tool(id, &style(item)));
        if id == "a" {
            // The running call already reads with its owner's title.
            let running = render_parts(
                live.progressing_parts(),
                80,
                ToolOutputMode::Preview,
                ThinkingState::Streaming,
            );
            assert_eq!(line_text(&running[0]), "◆︎ Creating task");
        }
        let mut presentation = start.clone();
        style(item).apply(&mut presentation);
        let mut finished = finished(id, "create_task", "raw result", interrupted, presentation);
        if interrupted {
            finished.details["interrupted"] = serde_json::json!(true);
        }
        messages.push(
            mimir_types::ToolInvocationStart {
                tool_call_id: id.into(),
                tool_name: "create_task".into(),
                input: serde_json::json!({}),
                invocation: mimir_types::ToolInvocation {
                    id: id.into(),
                    start: start.clone(),
                },
            }
            .message(),
        );
        results.push(Message::ToolResult(mimir_types::ToolResultMessage {
            tool_call_id: id.into(),
            tool_name: "create_task".into(),
            invocation_id: Some(id.into()),
            presentation: Some(finished.presentation.clone()),
            display_content: Vec::new(),
            content: mimir_types::ToolResultContent::Text(finished.result.clone()),
            is_error: finished.is_error,
            details: finished.details.clone(),
            outcome: None,
        }));
        live.finish_tool(&finished);
    }
    assert!(live.commit_assistant());
    messages.extend(results);
    let replayed = turns_from_messages(&messages);

    let live_rows = turn_lines(&live.turns[0], 80)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let replayed_turn = Turn {
        role: TurnRole::Assistant,
        parts: replayed.into_iter().flat_map(|turn| turn.parts).collect(),
    };
    let replayed_rows = turn_lines(&replayed_turn, 80)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert_eq!(live_rows, replayed_rows);
    assert_eq!(
        live_rows,
        [
            "◆︎ Started tasks · Bug fix PR, SFT comparison",
            "",
            "◆︎ Create task · interrupted"
        ]
    );
}

#[test]
fn replayed_thinking_folds_into_the_call_it_preceded() {
    let start = ToolPresentation::new(ToolDisplayKind::Generic, "Create task");
    let finished = finished("a", "create_task", "raw", false, start.clone());
    // Persisted shape: the model's message, then the host's tool start and result.
    let messages = [
        Message::assistant_blocks(vec![
            mimir_types::ContentBlock::Thinking {
                thinking: "**Planning**".into(),
                kind: mimir_types::ThinkingKind::Summary,
                duration_ms: 8_000,
                provider_metadata: mimir_types::ProviderMetadata::default(),
                signature: "sig".into(),
            },
            mimir_types::ContentBlock::ToolCall {
                invocation: None,
                id: "a".into(),
                name: "create_task".into(),
                arguments: serde_json::json!({}),
                raw_arguments: None,
                provider_data: serde_json::Value::Null,
                provider_metadata: mimir_types::ProviderMetadata::default(),
            },
        ]),
        mimir_types::ToolInvocationStart {
            tool_call_id: "a".into(),
            tool_name: "create_task".into(),
            input: serde_json::json!({}),
            invocation: mimir_types::ToolInvocation {
                id: "a".into(),
                start,
            },
        }
        .message(),
        Message::ToolResult(mimir_types::ToolResultMessage {
            tool_call_id: "a".into(),
            tool_name: "create_task".into(),
            invocation_id: Some("a".into()),
            presentation: Some(finished.presentation.clone()),
            display_content: Vec::new(),
            content: mimir_types::ToolResultContent::Text(finished.result.clone()),
            is_error: false,
            details: finished.details.clone(),
            outcome: None,
        }),
    ];

    let replayed = turns_from_messages(&messages);
    assert_eq!(replayed.len(), 1);
    let first = line_text(&turn_lines(&replayed[0], 80)[0]);
    assert!(first.starts_with("◆︎ Create task"), "{first}");
    assert!(first.ends_with("∴︎ 8s"), "{first}");
}
