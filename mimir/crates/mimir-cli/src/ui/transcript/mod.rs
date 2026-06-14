mod cell;
mod formatting;
mod tool;

use std::sync::Arc;

use ratatui::layout::Alignment;
use ratatui::text::{Line, Span};

use cersei::events::{ContextCompactionResult, ContextCompactionStrategy};

use crate::{
    app::App,
    state::{TranscriptExpansion, Turn, TurnPart, TurnRole},
};

use self::cell::{ThinkingState, TranscriptCell};
use self::tool::ToolOutputMode;
use super::theme;

#[derive(Debug, Default)]
pub(crate) struct TranscriptRenderCache {
    committed_preview: Option<CachedTranscriptLines>,
    committed_full: Option<CachedTranscriptLines>,
    latest_assistant: Option<CachedTranscriptLines>,
    streaming_preview: Option<CachedTranscriptLines>,
    streaming_full: Option<CachedTranscriptLines>,
    #[cfg(test)]
    rebuild_count: usize,
    #[cfg(test)]
    expanded_rebuild_count: usize,
}

#[derive(Debug, Clone)]
struct CachedTranscriptLines {
    key: TranscriptLinesKey,
    lines: Arc<[Line<'static>]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TranscriptLinesKey {
    width: u16,
    generation: u64,
    output_mode: ToolOutputMode,
}
// A small forward overscan keeps wrapped lines stable when the user scrolls one row.
const VISIBLE_OVERSCAN_ROWS: usize = 2;

impl TranscriptRenderCache {
    fn committed_lines(&mut self, app: &App, width: u16) -> Arc<[Line<'static>]> {
        self.committed_lines_with_mode(app, width, ToolOutputMode::Preview)
    }

    fn committed_full_lines(&mut self, app: &App, width: u16) -> Arc<[Line<'static>]> {
        self.committed_lines_with_mode(app, width, ToolOutputMode::Full)
    }

    fn committed_lines_with_mode(
        &mut self,
        app: &App,
        width: u16,
        output_mode: ToolOutputMode,
    ) -> Arc<[Line<'static>]> {
        let key = transcript_lines_key(width, app.state.transcript_generation(), output_mode);
        let slot = match output_mode {
            ToolOutputMode::Preview => &mut self.committed_preview,
            ToolOutputMode::Full => &mut self.committed_full,
        };
        if let Some(committed) = slot
            && committed.key == key
        {
            return committed.lines.clone();
        }

        let lines = shared_lines(committed_turn_lines(app, width, output_mode));
        *slot = Some(CachedTranscriptLines {
            key,
            lines: lines.clone(),
        });
        #[cfg(test)]
        {
            match output_mode {
                ToolOutputMode::Preview => {
                    self.rebuild_count = self.rebuild_count.saturating_add(1);
                }
                ToolOutputMode::Full => {
                    self.expanded_rebuild_count = self.expanded_rebuild_count.saturating_add(1);
                }
            }
        }
        lines
    }

    fn latest_assistant_lines(&mut self, app: &App, width: u16) -> Arc<[Line<'static>]> {
        if app.state.view.is_streaming && !app.state.transcript.streaming_parts.is_empty() {
            return shared_lines(latest_assistant_streaming_lines(app, width, self));
        }

        let key = transcript_lines_key(
            width,
            app.state.transcript_generation(),
            ToolOutputMode::Full,
        );
        if let Some(latest) = &self.latest_assistant
            && latest.key == key
        {
            return latest.lines.clone();
        }

        let lines = shared_lines(latest_assistant_transcript_lines(app, width));
        self.latest_assistant = Some(CachedTranscriptLines {
            key,
            lines: lines.clone(),
        });
        #[cfg(test)]
        {
            self.expanded_rebuild_count = self.expanded_rebuild_count.saturating_add(1);
        }
        lines
    }

    fn full_session_lines(&mut self, app: &App, width: u16) -> Arc<[Line<'static>]> {
        shared_lines(full_session_transcript_lines(app, width, self))
    }

    fn streaming_lines(
        &mut self,
        app: &App,
        width: u16,
        output_mode: ToolOutputMode,
    ) -> Arc<[Line<'static>]> {
        let key = transcript_lines_key(width, app.state.streaming_generation(), output_mode);
        let slot = match output_mode {
            ToolOutputMode::Preview => &mut self.streaming_preview,
            ToolOutputMode::Full => &mut self.streaming_full,
        };
        if let Some(streaming) = slot
            && streaming.key == key
        {
            return streaming.lines.clone();
        }

        let lines = shared_lines(render_parts(
            &app.state.transcript.streaming_parts,
            width,
            output_mode,
            ThinkingState::Streaming,
        ));
        *slot = Some(CachedTranscriptLines {
            key,
            lines: lines.clone(),
        });
        lines
    }

    #[cfg(test)]
    fn rebuild_count(&self) -> usize {
        self.rebuild_count
    }

    #[cfg(test)]
    fn expanded_rebuild_count(&self) -> usize {
        self.expanded_rebuild_count
    }
}

pub(crate) fn transcript_lines(
    app: &App,
    width: u16,
    cache: &mut TranscriptRenderCache,
) -> Arc<[Line<'static>]> {
    match app.state.transcript_expansion() {
        TranscriptExpansion::None => normal_transcript_lines(app, width, cache),
        TranscriptExpansion::LatestAssistant => cache.latest_assistant_lines(app, width),
        TranscriptExpansion::FullSession => cache.full_session_lines(app, width),
    }
}

pub(crate) fn visible_transcript_lines(
    lines: &[Line<'static>],
    scroll_offset: u16,
    viewport_height: u16,
) -> Vec<Line<'static>> {
    if viewport_height == 0 {
        return Vec::new();
    }

    let start = usize::from(scroll_offset).min(lines.len());
    let visible_len = usize::from(viewport_height).saturating_add(VISIBLE_OVERSCAN_ROWS);
    let end = start.saturating_add(visible_len).min(lines.len());
    lines[start..end].to_vec()
}

fn normal_transcript_lines(
    app: &App,
    width: u16,
    cache: &mut TranscriptRenderCache,
) -> Arc<[Line<'static>]> {
    let committed = cache.committed_lines(app, width);

    if !app.state.view.is_streaming {
        return committed;
    }

    let streaming = cache.streaming_lines(app, width, ToolOutputMode::Preview);
    let mut lines = Vec::with_capacity(committed.len().saturating_add(streaming.len()));
    lines.extend(committed.iter().cloned());
    lines.extend(streaming.iter().cloned());
    shared_lines(lines)
}

fn committed_turn_lines(app: &App, width: u16, output_mode: ToolOutputMode) -> Vec<Line<'static>> {
    let mut lines = Vec::new();

    for turn in &app.state.transcript.turns {
        lines.extend(turn_lines_with_mode(turn, width, output_mode));
        lines.push(Line::default());
    }

    lines
}

#[cfg(test)]
pub fn turn_lines(turn: &Turn, width: u16) -> Vec<Line<'static>> {
    turn_lines_with_mode(turn, width, ToolOutputMode::Preview)
}

fn turn_lines_with_mode(
    turn: &Turn,
    width: u16,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    match turn.role {
        TurnRole::User => user_turn_lines(turn, width),
        TurnRole::Assistant => {
            render_parts(&turn.parts, width, output_mode, ThinkingState::Complete)
        }
        TurnRole::System => system_turn_lines(turn, width, output_mode),
    }
}

fn user_turn_lines(turn: &Turn, width: u16) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    for (index, part) in turn.parts.iter().enumerate() {
        match part {
            TurnPart::Text(content) => {
                lines.extend(TranscriptCell::User { content }.display_lines(width));
            }
            TurnPart::Bash(transcript) => {
                lines.extend(TranscriptCell::Bash { transcript }.display_lines(width));
            }
            TurnPart::Thinking(_) | TurnPart::Tool(_) | TurnPart::Compaction(_) => {}
        }
        if index + 1 < turn.parts.len() {
            lines.push(Line::default());
        }
    }
    lines
}

fn system_turn_lines(turn: &Turn, width: u16, output_mode: ToolOutputMode) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    for (index, part) in turn.parts.iter().enumerate() {
        match part {
            TurnPart::Text(content) => {
                lines.extend(TranscriptCell::System { content }.display_lines(width));
            }
            TurnPart::Compaction(result) => {
                lines.extend(compaction_lines(result, width, output_mode));
            }
            TurnPart::Thinking(_) | TurnPart::Tool(_) | TurnPart::Bash(_) => {}
        }
        if index + 1 < turn.parts.len() {
            push_blank_if_needed(&mut lines);
        }
    }
    lines
}

fn latest_assistant_transcript_lines(app: &App, width: u16) -> Vec<Line<'static>> {
    let mut lines = transcript_mode_header(
        "Transcript for the latest response",
        "Showing latest assistant response • ctrl + n show more",
        width,
    );
    lines.push(Line::default());

    if let Some(turn) = app
        .state
        .transcript
        .turns
        .iter()
        .rev()
        .find(|turn| turn.role == TurnRole::Assistant)
    {
        lines.extend(turn_lines_with_mode(turn, width, ToolOutputMode::Full));
    } else {
        lines.push(Line::from(Span::styled(
            "No assistant transcript yet",
            theme::muted_style(),
        )));
    }
    if let Some(compaction) = latest_compaction_result(app) {
        lines.push(Line::default());
        lines.extend(compaction_lines(compaction, width, ToolOutputMode::Full));
    }
    lines
}

fn latest_assistant_streaming_lines(
    app: &App,
    width: u16,
    cache: &mut TranscriptRenderCache,
) -> Vec<Line<'static>> {
    let mut lines = transcript_mode_header(
        "Transcript for the latest response",
        "Showing latest assistant response • ctrl + n show more",
        width,
    );
    lines.push(Line::default());
    lines.extend(
        cache
            .streaming_lines(app, width, ToolOutputMode::Full)
            .iter()
            .cloned(),
    );
    if let Some(compaction) = latest_compaction_result(app) {
        lines.push(Line::default());
        lines.extend(compaction_lines(compaction, width, ToolOutputMode::Full));
    }
    lines
}

fn full_session_transcript_lines(
    app: &App,
    width: u16,
    cache: &mut TranscriptRenderCache,
) -> Vec<Line<'static>> {
    let mut lines = transcript_mode_header(
        "Transcript for the current session",
        "Showing full transcript",
        width,
    );
    lines.push(Line::default());

    lines.extend(cache.committed_full_lines(app, width).iter().cloned());
    if app.state.view.is_streaming {
        lines.extend(
            cache
                .streaming_lines(app, width, ToolOutputMode::Full)
                .iter()
                .cloned(),
        );
    }
    lines
}

fn shared_lines(lines: Vec<Line<'static>>) -> Arc<[Line<'static>]> {
    Arc::from(lines.into_boxed_slice())
}

fn latest_compaction_result(app: &App) -> Option<&ContextCompactionResult> {
    app.state
        .transcript
        .turns
        .iter()
        .rev()
        .flat_map(|turn| turn.parts.iter().rev())
        .find_map(|part| match part {
            TurnPart::Compaction(result) => Some(result),
            TurnPart::Text(_) | TurnPart::Thinking(_) | TurnPart::Tool(_) | TurnPart::Bash(_) => {
                None
            }
        })
}

fn compaction_lines(
    result: &ContextCompactionResult,
    width: u16,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    if output_mode == ToolOutputMode::Preview {
        return vec![Line::from(Span::styled(
            format!(
                "[compaction] Compacted from {} tokens (Ctrl+T to see the full transcript)",
                comma_count(result.tokens_before)
            ),
            theme::muted_style(),
        ))];
    }

    let mut lines = vec![
        Line::from(Span::styled(
            "[compaction] Compacted context",
            theme::system_marker_style(),
        )),
        Line::from(Span::styled(
            format!(
                "  tokens: {} -> {}",
                comma_count(result.tokens_before),
                comma_count(result.tokens_after)
            ),
            theme::body_style(),
        )),
        Line::from(Span::styled(
            format!(
                "  messages: {} -> {}",
                comma_count(result.messages_before),
                comma_count(result.messages_after)
            ),
            theme::body_style(),
        )),
        Line::from(Span::styled(
            format!("  strategy: {}", strategy_label(result.strategy)),
            theme::body_style(),
        )),
    ];

    let summary = result.summary.trim();
    if !summary.is_empty() {
        lines.push(Line::from(Span::styled("  summary:", theme::muted_style())));
        for line in markdown_summary_lines(summary, width) {
            let mut spans = vec![Span::raw("  ")];
            spans.extend(line.spans);
            lines.push(Line::from(spans).style(theme::body_style()));
        }
    }
    lines
}

fn markdown_summary_lines(summary: &str, width: u16) -> Vec<Line<'static>> {
    let content_width = width.saturating_sub(2).max(1);
    super::markdown::render_markdown(summary, content_width)
}

fn strategy_label(strategy: ContextCompactionStrategy) -> &'static str {
    match strategy {
        ContextCompactionStrategy::LlmSummary => "llm_summary",
        ContextCompactionStrategy::FallbackSnip => "fallback_snip",
    }
}

fn comma_count(value: impl TryInto<u64>) -> String {
    let value = value.try_into().unwrap_or(u64::MAX);
    let raw = value.to_string();
    let mut output = String::with_capacity(raw.len() + raw.len() / 3);
    for (index, ch) in raw.chars().rev().enumerate() {
        if index > 0 && index.is_multiple_of(3) {
            output.push(',');
        }
        output.push(ch);
    }
    output.chars().rev().collect()
}

fn transcript_mode_header(title: &str, subtitle: &str, width: u16) -> Vec<Line<'static>> {
    vec![
        Line::from(Span::styled("§", theme::muted_style())).alignment(Alignment::Center),
        Line::from(Span::styled(title.to_string(), theme::heading_style(2)))
            .alignment(Alignment::Center),
        Line::from(Span::styled(subtitle.to_string(), theme::muted_style()))
            .alignment(Alignment::Center),
        Line::from(Span::styled(
            "─".repeat(usize::from(width)),
            theme::block_border_style(),
        )),
    ]
}

fn render_parts(
    parts: &[TurnPart],
    width: u16,
    output_mode: ToolOutputMode,
    thinking_state: ThinkingState,
) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    let mut showed_assistant_marker = false;
    for (index, part) in parts.iter().enumerate() {
        match part {
            TurnPart::Text(content) => {
                lines.extend(
                    TranscriptCell::Assistant {
                        content,
                        show_marker: !showed_assistant_marker,
                    }
                    .display_lines(width),
                );
                showed_assistant_marker = true;
            }
            TurnPart::Thinking(content) => {
                push_blank_if_needed(&mut lines);
                lines.extend(
                    TranscriptCell::Thinking {
                        content,
                        state: thinking_state,
                        expanded: false,
                    }
                    .display_lines(width),
                );
            }
            TurnPart::Tool(tool) => {
                push_blank_if_needed(&mut lines);
                lines.extend(TranscriptCell::Tool { tool, output_mode }.display_lines(width));
            }
            TurnPart::Bash(_) | TurnPart::Compaction(_) => {}
        }
        let trailing_streaming_thinking = matches!(thinking_state, ThinkingState::Streaming)
            && matches!(part, TurnPart::Thinking(_));
        if matches!(part, TurnPart::Thinking(_) | TurnPart::Tool(_))
            && (index + 1 < parts.len() || trailing_streaming_thinking)
        {
            push_blank_if_needed(&mut lines);
        }
    }
    lines
}

fn push_blank_if_needed(lines: &mut Vec<Line<'static>>) {
    if lines.last().is_some_and(|line| !line.spans.is_empty()) {
        lines.push(Line::default());
    }
}

const fn transcript_lines_key(
    width: u16,
    generation: u64,
    output_mode: ToolOutputMode,
) -> TranscriptLinesKey {
    TranscriptLinesKey {
        width,
        generation,
        output_mode,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{ToolCall, ToolStatus, TurnRole};
    use cersei::events::ContextCompactionStrategy;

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

    #[expect(
        clippy::needless_pass_by_value,
        reason = "test helper accepts inline json! values for readable fixtures"
    )]
    fn finished_tool(id: &str, name: &str, input: serde_json::Value, output: &str) -> ToolCall {
        let presentation = cersei::tools::ToolPresentation::new(
            cersei::tools::ToolDisplayKind::for_tool_name(name),
        );
        let mut tool = ToolCall::running(id, name, &input, presentation.clone());
        tool.finish(
            ToolStatus::Done,
            output,
            &serde_json::Value::Null,
            presentation,
            None,
        );
        tool
    }

    fn compaction_result() -> ContextCompactionResult {
        ContextCompactionResult {
            turn: 2,
            tokens_before: 233_509,
            tokens_after: 21_004,
            messages_before: 44,
            messages_after: 11,
            strategy: ContextCompactionStrategy::LlmSummary,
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
                    serde_json::json!({ "command": "echo ok" }),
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
                    serde_json::json!({ "command": "one" }),
                    "ok",
                )),
                TurnPart::Tool(finished_tool(
                    "tool-2",
                    "Bash",
                    serde_json::json!({ "command": "two" }),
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
    async fn streaming_lines_preserve_tool_call_location() {
        let mut app = App::new();
        let mut cache = TranscriptRenderCache::default();

        app.state.push_text_delta("before");
        app.state.start_tool(
            "tool-1",
            "Bash",
            &serde_json::json!({ "command": "echo ok" }),
            cersei::tools::ToolPresentation::default(),
        );
        app.state.finish_tool(
            "tool-1",
            "Bash",
            "ok",
            false,
            &serde_json::Value::Null,
            cersei::tools::ToolPresentation::default(),
            None,
        );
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
        app.state.start_tool(
            "tool-1",
            "Bash",
            &serde_json::json!({ "command": "printf" }),
            cersei::tools::ToolPresentation::default(),
        );
        app.state.finish_tool(
            "tool-1",
            "Bash",
            &output,
            false,
            &serde_json::Value::Null,
            cersei::tools::ToolPresentation::default(),
            None,
        );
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
            parts: vec![TurnPart::Compaction(compaction_result())],
        });

        let normal = transcript_lines(&app, 100, &mut cache)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert!(normal.iter().any(|line| line.contains(
            "[compaction] Compacted from 233,509 tokens (Ctrl+T to see the full transcript)"
        )));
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
}
