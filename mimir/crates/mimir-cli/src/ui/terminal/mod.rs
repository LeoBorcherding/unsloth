mod history;

use std::io;

use crossterm::{
    event::{DisableMouseCapture, EnableMouseCapture},
    execute,
    terminal::{LeaveAlternateScreen, disable_raw_mode},
};
use ratatui::{DefaultTerminal, TerminalOptions, Viewport};

use crate::{
    app::App,
    ui::{
        app_view,
        layout::{PROMPT_BOTTOM_PADDING, PROMPT_HEIGHT, PROMPT_STATUS_GAP},
    },
};

use self::history::TranscriptHistory;

// Inline history commits completed turns into terminal scrollback, so the live
// viewport only needs a small transcript area above the prompt.
const INLINE_TRANSCRIPT_ROWS: u16 = 3;
const STATUS_HEIGHT: u16 = 1;

#[derive(Debug, Clone, Copy, Default, Eq, PartialEq)]
pub enum TerminalMode {
    Inline,
    #[default]
    Fullscreen,
}

impl TerminalMode {
    pub fn from_env() -> Self {
        match std::env::var("MIMIR_TUI_MODE") {
            Ok(value) if value.eq_ignore_ascii_case("inline") => Self::Inline,
            _ => Self::Fullscreen,
        }
    }

    const fn emits_history(self) -> bool {
        matches!(self, Self::Inline)
    }
}

pub struct TerminalHost {
    terminal: DefaultTerminal,
    mode: TerminalMode,
    history: TranscriptHistory,
    mouse_capture: bool,
    restored: bool,
}

impl TerminalHost {
    pub fn start(mode: TerminalMode) -> io::Result<Self> {
        let terminal = match mode {
            TerminalMode::Inline => ratatui::try_init_with_options(TerminalOptions {
                viewport: Viewport::Inline(inline_viewport_height()?),
            })?,
            TerminalMode::Fullscreen => ratatui::try_init()?,
        };
        let mouse_capture = matches!(mode, TerminalMode::Fullscreen);
        if mouse_capture {
            execute!(std::io::stdout(), EnableMouseCapture)?;
        }
        Ok(Self {
            terminal,
            mode,
            history: TranscriptHistory::default(),
            mouse_capture,
            restored: false,
        })
    }

    pub fn draw(&mut self, app: &App) -> color_eyre::Result<()> {
        self.terminal.autoresize()?;
        if self.mode.emits_history() {
            self.history.sync(&mut self.terminal, app)?;
        }
        let emitted_turns = if self.mode.emits_history() {
            self.history.emitted_turns()
        } else {
            0
        };

        self.terminal
            .draw(|frame| frame.render_widget(app_view(app, emitted_turns), frame.area()))?;
        Ok(())
    }

    pub fn restore(&mut self) -> io::Result<()> {
        if self.restored {
            return Ok(());
        }

        let cursor_result = self.terminal.show_cursor();
        let mouse_result = if self.mouse_capture {
            execute!(std::io::stdout(), DisableMouseCapture)
        } else {
            Ok(())
        };
        let raw_result = disable_raw_mode();
        let screen_result = match self.mode {
            TerminalMode::Inline => Ok(()),
            TerminalMode::Fullscreen => execute!(std::io::stdout(), LeaveAlternateScreen),
        };

        self.restored = true;
        cursor_result?;
        mouse_result?;
        raw_result?;
        screen_result?;
        Ok(())
    }
}

impl Drop for TerminalHost {
    fn drop(&mut self) {
        let _ = self.restore();
    }
}

fn inline_viewport_height() -> io::Result<u16> {
    let (_, height) = crossterm::terminal::size()?;
    Ok(inline_viewport_height_for_terminal_height(height))
}

fn inline_viewport_height_for_terminal_height(terminal_height: u16) -> u16 {
    let desired_height = INLINE_TRANSCRIPT_ROWS
        .saturating_add(PROMPT_HEIGHT)
        .saturating_add(PROMPT_STATUS_GAP)
        .saturating_add(STATUS_HEIGHT)
        .saturating_add(PROMPT_BOTTOM_PADDING);
    if terminal_height == 0 {
        1
    } else if desired_height < terminal_height {
        desired_height
    } else {
        terminal_height
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_viewport_is_bounded_below_full_terminal_height() {
        assert_eq!(inline_viewport_height_for_terminal_height(40), 9);
    }

    #[test]
    fn inline_viewport_clamps_to_small_terminal() {
        assert_eq!(inline_viewport_height_for_terminal_height(6), 6);
        assert_eq!(inline_viewport_height_for_terminal_height(0), 1);
    }
}
