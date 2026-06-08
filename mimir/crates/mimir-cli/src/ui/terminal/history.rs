use ratatui::{
    DefaultTerminal,
    layout::Rect,
    text::Line,
    widgets::{Paragraph, Widget},
};

use crate::{app::App, state::Turn, ui::transcript::turn_lines};

// Keeps terminal history writes responsive without splitting normal-sized messages.
const HISTORY_INSERT_CHUNK_ROWS: usize = 512;

#[derive(Debug)]
pub(super) struct TranscriptHistory {
    emitted_turns: usize,
    generation: u64,
    last_width: Option<u16>,
    insert_supported: bool,
}

impl Default for TranscriptHistory {
    fn default() -> Self {
        Self {
            emitted_turns: 0,
            generation: 0,
            last_width: None,
            insert_supported: true,
        }
    }
}

impl TranscriptHistory {
    pub(super) const fn emitted_turns(&self) -> usize {
        self.emitted_turns
    }

    pub(super) fn sync(
        &mut self,
        terminal: &mut DefaultTerminal,
        app: &App,
    ) -> color_eyre::Result<()> {
        let generation = app.state.transcript_generation();
        if self.generation != generation || self.emitted_turns > app.state.turns.len() {
            self.generation = generation;
            self.emitted_turns = 0;
            self.last_width = None;
        }

        if !self.insert_supported {
            return Ok(());
        }

        let width = terminal.size()?.width;
        self.observe_width(width);

        for turn in &app.state.turns[self.emitted_turns..] {
            if insert_turn(terminal, turn, width).is_err() {
                self.record_insert_failure();
                return Ok(());
            }
            self.emitted_turns = self.emitted_turns.saturating_add(1);
        }
        Ok(())
    }

    const fn observe_width(&mut self, width: u16) {
        // Existing inline scrollback belongs to the terminal, so a width change
        // affects future insertions and live viewport reflow without rewinding
        // already-emitted rows.
        self.last_width = Some(width);
    }

    const fn record_insert_failure(&mut self) {
        self.insert_supported = false;
    }
}

fn insert_turn(terminal: &mut DefaultTerminal, turn: &Turn, width: u16) -> color_eyre::Result<()> {
    let mut lines = turn_lines(turn, width);
    lines.push(Line::default());

    for chunk in lines.chunks(HISTORY_INSERT_CHUNK_ROWS) {
        insert_lines(terminal, chunk.to_vec(), width)?;
    }
    Ok(())
}

fn insert_lines(
    terminal: &mut DefaultTerminal,
    lines: Vec<Line<'static>>,
    width: u16,
) -> color_eyre::Result<()> {
    let height = u16::try_from(lines.len()).unwrap_or(u16::MAX);
    terminal.insert_before(height, |buffer| {
        Paragraph::new(lines).render(Rect::new(0, 0, width, height), buffer);
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{ToolCall, ToolStatus, TurnRole};

    #[test]
    fn inserted_turn_height_includes_spacing_line() {
        let turn = Turn {
            role: TurnRole::User,
            content: "hello".to_string(),
            tools: Vec::new(),
            thinking: None,
        };

        let mut lines = turn_lines(&turn, 80);
        lines.push(Line::default());

        assert_eq!(lines.len(), 2);
    }

    #[test]
    fn inserted_turn_includes_tool_lines() {
        let turn = Turn {
            role: TurnRole::Assistant,
            content: "done".to_string(),
            tools: vec![ToolCall {
                id: "tool-1".to_string(),
                name: "bash".to_string(),
                input_summary: String::new(),
                status: ToolStatus::Done,
                output_preview: Some("ok".to_string()),
                duration_ms: None,
            }],
            thinking: None,
        };

        let text = turn_lines(&turn, 80)
            .iter()
            .flat_map(|line| line.spans.iter())
            .map(|span| span.content.as_ref())
            .collect::<String>();

        assert!(text.contains("bash"));
    }

    #[test]
    fn width_change_does_not_rewind_emitted_turns() {
        let mut history = TranscriptHistory {
            emitted_turns: 2,
            generation: 0,
            last_width: Some(120),
            insert_supported: true,
        };

        history.observe_width(80);

        assert_eq!(history.emitted_turns(), 2);
        assert_eq!(history.last_width, Some(80));
    }

    #[test]
    fn insert_failure_keeps_successfully_emitted_turns() {
        let mut history = TranscriptHistory {
            emitted_turns: 2,
            generation: 0,
            last_width: Some(80),
            insert_supported: true,
        };

        history.record_insert_failure();

        assert_eq!(history.emitted_turns(), 2);
        assert!(!history.insert_supported);
    }
}
