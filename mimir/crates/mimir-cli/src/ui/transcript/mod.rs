mod cell;
pub mod scroll;

use ratatui::text::Line;

use crate::{
    app::App,
    state::{Turn, TurnRole},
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
    let mut lines = Vec::new();

    if app.state.is_streaming {
        for tool in &app.state.active_tools {
            lines.extend(TranscriptCell::Tool(tool).display_lines(width));
        }
        if !app.state.streaming_thinking.is_empty() {
            lines.extend(TranscriptCell::Thinking.display_lines(width));
        }
        lines.extend(
            TranscriptCell::Assistant {
                content: &app.state.streaming_text,
            }
            .display_lines(width),
        );
    }

    lines
}

pub fn turn_lines(turn: &Turn, width: u16) -> Vec<Line<'static>> {
    let mut lines = match turn.role {
        TurnRole::User => TranscriptCell::User {
            content: &turn.content,
        }
        .display_lines(width),
        TurnRole::Assistant => TranscriptCell::Assistant {
            content: &turn.content,
        }
        .display_lines(width),
        TurnRole::System => TranscriptCell::System {
            content: &turn.content,
        }
        .display_lines(width),
    };

    for tool in &turn.tools {
        lines.extend(TranscriptCell::Tool(tool).display_lines(width));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::TurnRole;

    fn rendered_text(lines: &[Line<'_>]) -> String {
        lines
            .iter()
            .flat_map(|line| line.spans.iter())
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

    #[test]
    fn turn_lines_renders_tools_after_assistant() {
        let turn = Turn {
            role: TurnRole::Assistant,
            content: "done".to_string(),
            tools: vec![crate::state::ToolCall {
                id: "tool-1".to_string(),
                name: "bash".to_string(),
                input_summary: String::new(),
                status: crate::state::ToolStatus::Done,
                output_preview: Some("ok".to_string()),
                duration_ms: None,
            }],
            thinking: None,
        };

        let rendered = turn_lines(&turn, 80)
            .iter()
            .flat_map(|line| line.spans.iter())
            .map(|span| span.content.as_ref())
            .collect::<String>();

        assert!(rendered.contains("done"));
        assert!(rendered.contains("bash"));
    }
}
