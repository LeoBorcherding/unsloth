mod cell;
mod tool;

use std::{
    collections::{HashMap, VecDeque, hash_map::DefaultHasher},
    hash::{Hash, Hasher},
    sync::Arc,
};

use ratatui::layout::Alignment;
use ratatui::text::{Line, Span};

use crate::{
    app::App,
    state::{ToolCall, TranscriptExpansion, Turn, TurnPart, TurnRole},
};

use self::cell::TranscriptCell;
use self::tool::ToolOutputMode;
use super::theme;

#[derive(Debug, Default)]
pub(crate) struct TranscriptRenderCache {
    committed: Option<CachedTranscriptLines>,
    latest_assistant: Option<CachedTranscriptLines>,
    full_session: Option<CachedTranscriptLines>,
    streaming: Option<CachedTranscriptLines>,
    turn_lines: HashMap<TurnLinesKey, Arc<[Line<'static>]>>,
    turn_order: VecDeque<TurnLinesKey>,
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
    streaming_generation: u64,
    is_streaming: bool,
    output_mode: ToolOutputMode,
}

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
struct TurnLinesKey {
    width: u16,
    output_mode: ToolOutputMode,
    fingerprint: u64,
}

// Large enough for long sessions while preventing unbounded retained line caches.
const TURN_CACHE_LIMIT: usize = 512;
// A small forward overscan keeps wrapped lines stable when the user scrolls one row.
const VISIBLE_OVERSCAN_ROWS: usize = 2;

impl TranscriptRenderCache {
    fn committed_lines(&mut self, app: &App, width: u16) -> Arc<[Line<'static>]> {
        let key = transcript_lines_key(app, width, ToolOutputMode::Preview, false);
        if let Some(committed) = &self.committed
            && committed.key == key
        {
            return committed.lines.clone();
        }

        let lines = shared_lines(committed_turn_lines(app, width, self));
        self.committed = Some(CachedTranscriptLines {
            key,
            lines: lines.clone(),
        });
        #[cfg(test)]
        {
            self.rebuild_count = self.rebuild_count.saturating_add(1);
        }
        lines
    }

    fn latest_assistant_lines(&mut self, app: &App, width: u16) -> Arc<[Line<'static>]> {
        let key = transcript_lines_key(app, width, ToolOutputMode::Full, true);
        if let Some(latest) = &self.latest_assistant
            && latest.key == key
        {
            return latest.lines.clone();
        }

        let lines = shared_lines(latest_assistant_transcript_lines(app, width, self));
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
        let key = transcript_lines_key(app, width, ToolOutputMode::Full, true);
        if let Some(full) = &self.full_session
            && full.key == key
        {
            return full.lines.clone();
        }

        let lines = shared_lines(full_session_transcript_lines(app, width, self));
        self.full_session = Some(CachedTranscriptLines {
            key,
            lines: lines.clone(),
        });
        #[cfg(test)]
        {
            self.expanded_rebuild_count = self.expanded_rebuild_count.saturating_add(1);
        }
        lines
    }

    fn streaming_lines(
        &mut self,
        app: &App,
        width: u16,
        output_mode: ToolOutputMode,
    ) -> Arc<[Line<'static>]> {
        let key = transcript_lines_key(app, width, output_mode, true);
        if let Some(streaming) = &self.streaming
            && streaming.key == key
        {
            return streaming.lines.clone();
        }

        let lines = shared_lines(render_parts(&app.state.streaming_parts, width, output_mode));
        self.streaming = Some(CachedTranscriptLines {
            key,
            lines: lines.clone(),
        });
        lines
    }

    fn turn_lines(
        &mut self,
        turn: &Turn,
        width: u16,
        output_mode: ToolOutputMode,
    ) -> Arc<[Line<'static>]> {
        let key = TurnLinesKey {
            width,
            output_mode,
            fingerprint: turn_fingerprint(turn),
        };
        if let Some(lines) = self.turn_lines.get(&key) {
            return lines.clone();
        }

        let lines = shared_lines(turn_lines_with_mode(turn, width, output_mode));
        if self.turn_lines.len() >= TURN_CACHE_LIMIT
            && let Some(expired_key) = self.turn_order.pop_front()
        {
            self.turn_lines.remove(&expired_key);
        }
        self.turn_order.push_back(key);
        self.turn_lines.insert(key, lines.clone());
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

    if !app.state.is_streaming {
        return committed;
    }

    let streaming = cache.streaming_lines(app, width, ToolOutputMode::Preview);
    let mut lines = Vec::with_capacity(committed.len().saturating_add(streaming.len()));
    lines.extend(committed.iter().cloned());
    lines.extend(streaming.iter().cloned());
    shared_lines(lines)
}

fn committed_turn_lines(
    app: &App,
    width: u16,
    cache: &mut TranscriptRenderCache,
) -> Vec<Line<'static>> {
    let mut lines = Vec::new();

    for turn in &app.state.turns {
        lines.extend(
            cache
                .turn_lines(turn, width, ToolOutputMode::Preview)
                .iter()
                .cloned(),
        );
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
        TurnRole::User => TranscriptCell::User {
            content: &turn.text_content(),
        }
        .display_lines(width),
        TurnRole::Assistant => render_parts(&turn.parts, width, output_mode),
        TurnRole::System => TranscriptCell::System {
            content: &turn.text_content(),
        }
        .display_lines(width),
    }
}

fn latest_assistant_transcript_lines(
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

    if app.state.is_streaming && !app.state.streaming_parts.is_empty() {
        lines.extend(
            cache
                .streaming_lines(app, width, ToolOutputMode::Full)
                .iter()
                .cloned(),
        );
        return lines;
    }

    if let Some(turn) = app
        .state
        .turns
        .iter()
        .rev()
        .find(|turn| turn.role == TurnRole::Assistant)
    {
        lines.extend(
            cache
                .turn_lines(turn, width, ToolOutputMode::Full)
                .iter()
                .cloned(),
        );
    } else {
        lines.push(Line::from(Span::styled(
            "No assistant transcript yet",
            theme::muted_style(),
        )));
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

    for turn in &app.state.turns {
        lines.extend(
            cache
                .turn_lines(turn, width, ToolOutputMode::Full)
                .iter()
                .cloned(),
        );
        lines.push(Line::default());
    }
    if app.state.is_streaming {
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

fn render_parts(parts: &[TurnPart], width: u16, output_mode: ToolOutputMode) -> Vec<Line<'static>> {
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
                lines.extend(TranscriptCell::Thinking { content }.display_lines(width));
            }
            TurnPart::Tool(tool) => {
                push_blank_if_needed(&mut lines);
                lines.extend(TranscriptCell::Tool { tool, output_mode }.display_lines(width));
            }
        }
        if matches!(part, TurnPart::Tool(_)) && index + 1 < parts.len() {
            lines.push(Line::default());
        }
    }
    lines
}

fn push_blank_if_needed(lines: &mut Vec<Line<'static>>) {
    if lines.last().is_some_and(|line| !line.spans.is_empty()) {
        lines.push(Line::default());
    }
}

fn transcript_lines_key(
    app: &App,
    width: u16,
    output_mode: ToolOutputMode,
    include_streaming: bool,
) -> TranscriptLinesKey {
    TranscriptLinesKey {
        width,
        generation: app.state.transcript_generation(),
        streaming_generation: if include_streaming && app.state.is_streaming {
            app.state.streaming_generation()
        } else {
            0
        },
        is_streaming: include_streaming && app.state.is_streaming,
        output_mode,
    }
}

fn turn_fingerprint(turn: &Turn) -> u64 {
    let mut hasher = DefaultHasher::new();
    role_fingerprint(turn.role).hash(&mut hasher);
    turn.parts.len().hash(&mut hasher);
    for part in &turn.parts {
        match part {
            TurnPart::Text(text) => {
                0u8.hash(&mut hasher);
                text.hash(&mut hasher);
            }
            TurnPart::Thinking(text) => {
                1u8.hash(&mut hasher);
                text.hash(&mut hasher);
            }
            TurnPart::Tool(tool) => {
                2u8.hash(&mut hasher);
                tool_fingerprint(tool, &mut hasher);
            }
        }
    }
    hasher.finish()
}

const fn role_fingerprint(role: TurnRole) -> u8 {
    match role {
        TurnRole::User => 0,
        TurnRole::Assistant => 1,
        TurnRole::System => 2,
    }
}

fn tool_fingerprint(tool: &ToolCall, hasher: &mut DefaultHasher) {
    tool.id.hash(hasher);
    tool.name.hash(hasher);
    tool.arguments.to_string().hash(hasher);
    tool.input_summary.hash(hasher);
    tool.status.hash(hasher);
    tool.output_full.hash(hasher);
    tool.duration_ms.hash(hasher);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{ToolCall, ToolStatus, TurnRole};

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
    async fn transcript_lines_render_streaming_thinking_content() {
        let mut app = App::new();
        let mut cache = TranscriptRenderCache::default();

        app.state.push_thinking_delta("checking context");
        let rendered = transcript_lines(&app, 80, &mut cache)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert!(rendered.iter().any(|line| line.contains("thinking")));
        assert!(
            rendered
                .iter()
                .any(|line| line.contains("checking context"))
        );
    }

    #[test]
    fn turn_lines_render_committed_thinking_content() {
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

        assert!(rendered.iter().any(|line| line.contains("thinking")));
        assert!(
            rendered
                .iter()
                .any(|line| line.contains("checking context"))
        );
        assert!(rendered.iter().any(|line| line.contains("done")));
    }

    #[test]
    fn turn_lines_preserves_text_tool_text_order() {
        let turn = Turn {
            role: TurnRole::Assistant,
            parts: vec![
                TurnPart::Text("before".to_string()),
                TurnPart::Tool(ToolCall {
                    id: "tool-1".to_string(),
                    name: "Bash".to_string(),
                    arguments: serde_json::json!({ "command": "echo ok" }),
                    input_summary: "echo ok".to_string(),
                    status: ToolStatus::Done,
                    output_full: Some("ok".to_string()),
                    duration_ms: None,
                }),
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
                TurnPart::Tool(ToolCall {
                    id: "tool-1".to_string(),
                    name: "Bash".to_string(),
                    arguments: serde_json::json!({ "command": "one" }),
                    input_summary: "one".to_string(),
                    status: ToolStatus::Done,
                    output_full: Some("ok".to_string()),
                    duration_ms: None,
                }),
                TurnPart::Tool(ToolCall {
                    id: "tool-2".to_string(),
                    name: "Bash".to_string(),
                    arguments: serde_json::json!({ "command": "two" }),
                    input_summary: "two".to_string(),
                    status: ToolStatus::Done,
                    output_full: Some("ok".to_string()),
                    duration_ms: None,
                }),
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
            serde_json::json!({ "command": "echo ok" }),
        );
        app.state.finish_tool("tool-1", "Bash", "ok", false, None);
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
        app.state
            .start_tool("tool-1", "Bash", serde_json::json!({ "command": "printf" }));
        app.state
            .finish_tool("tool-1", "Bash", &output, false, None);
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
    async fn expanded_transcript_cache_reuses_lines_until_source_changes() {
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
        assert_eq!(cache.expanded_rebuild_count(), 2);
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
