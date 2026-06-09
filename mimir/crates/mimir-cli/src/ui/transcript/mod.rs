mod cell;

use ratatui::text::Line;

use crate::{
    app::App,
    state::{Turn, TurnPart, TurnRole},
};

use self::cell::TranscriptCell;

#[derive(Debug, Default)]
pub(crate) struct TranscriptRenderCache {
    committed: Option<CommittedTranscriptLines>,
    #[cfg(test)]
    rebuild_count: usize,
}

#[derive(Debug, Clone)]
struct CommittedTranscriptLines {
    width: u16,
    generation: u64,
    lines: Vec<Line<'static>>,
}

impl TranscriptRenderCache {
    fn committed_lines(&mut self, app: &App, width: u16) -> Vec<Line<'static>> {
        let generation = app.state.transcript_generation();
        if let Some(committed) = &self.committed
            && committed.width == width
            && committed.generation == generation
        {
            return committed.lines.clone();
        }

        let lines = committed_turn_lines(app, width);
        self.committed = Some(CommittedTranscriptLines {
            width,
            generation,
            lines: lines.clone(),
        });
        #[cfg(test)]
        {
            self.rebuild_count = self.rebuild_count.saturating_add(1);
        }
        lines
    }

    #[cfg(test)]
    fn rebuild_count(&self) -> usize {
        self.rebuild_count
    }
}

pub(crate) fn transcript_lines(
    app: &App,
    width: u16,
    cache: &mut TranscriptRenderCache,
) -> Vec<Line<'static>> {
    let mut lines = cache.committed_lines(app, width);

    if app.state.is_streaming {
        lines.extend(streaming_lines(app, width));
    }

    lines
}

fn committed_turn_lines(app: &App, width: u16) -> Vec<Line<'static>> {
    let mut lines = Vec::new();

    for turn in &app.state.turns {
        lines.extend(turn_lines(turn, width));
        lines.push(Line::default());
    }

    lines
}

fn streaming_lines(app: &App, width: u16) -> Vec<Line<'static>> {
    render_parts(&app.state.streaming_parts, width)
}

pub fn turn_lines(turn: &Turn, width: u16) -> Vec<Line<'static>> {
    match turn.role {
        TurnRole::User => TranscriptCell::User {
            content: &turn.text_content(),
        }
        .display_lines(width),
        TurnRole::Assistant => render_parts(&turn.parts, width),
        TurnRole::System => TranscriptCell::System {
            content: &turn.text_content(),
        }
        .display_lines(width),
    }
}

fn render_parts(parts: &[TurnPart], width: u16) -> Vec<Line<'static>> {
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
                lines.extend(TranscriptCell::Tool(tool).display_lines(width));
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
                    input_summary: "one".to_string(),
                    status: ToolStatus::Done,
                    output_full: Some("ok".to_string()),
                    duration_ms: None,
                }),
                TurnPart::Tool(ToolCall {
                    id: "tool-2".to_string(),
                    name: "Bash".to_string(),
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
        app.state.start_tool("tool-1", "Bash", "echo ok");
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
}
