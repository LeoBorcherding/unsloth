mod cell;
pub mod scroll;

use ratatui::text::Line;

use crate::{
    app::App,
    state::{Turn, TurnRole},
};

use self::cell::TranscriptCell;

pub fn transcript_lines(app: &App, width: u16) -> Vec<Line<'static>> {
    transcript_lines_after(app, width, 0)
}

pub fn transcript_lines_after(app: &App, width: u16, emitted_turns: usize) -> Vec<Line<'static>> {
    let mut lines = Vec::new();

    for turn in app.state.turns.iter().skip(emitted_turns) {
        lines.extend(turn_lines(turn, width));
        lines.push(Line::default());
    }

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

    #[tokio::test]
    async fn transcript_lines_after_skips_emitted_turns() {
        let mut app = App::new();
        app.state.push_user("old");
        app.state.push_user("new");

        let lines = transcript_lines_after(&app, 40, 1);
        let rendered = lines
            .iter()
            .flat_map(|line| line.spans.iter())
            .map(|span| span.content.as_ref())
            .collect::<String>();

        assert!(!rendered.contains("old"));
        assert!(rendered.contains("new"));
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
