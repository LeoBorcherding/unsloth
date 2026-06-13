use std::io;

use crossterm::{
    cursor::Show,
    event::{DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture},
    execute,
};
use ratatui::DefaultTerminal;

use crate::{
    app::App,
    ui::{app_view, prepare_app_view, transcript::TranscriptRenderCache},
};

pub struct TerminalHost {
    terminal: DefaultTerminal,
    transcript_cache: TranscriptRenderCache,
    restored: bool,
}

impl TerminalHost {
    pub fn start() -> io::Result<Self> {
        let terminal = ratatui::try_init()?;
        let mut stdout = std::io::stdout();
        if let Err(error) = enable_terminal_modes(&mut stdout) {
            let _ = disable_terminal_modes(&mut stdout);
            ratatui::restore();
            return Err(error);
        }
        Ok(Self {
            terminal,
            transcript_cache: TranscriptRenderCache::default(),
            restored: false,
        })
    }

    pub fn draw(&mut self, app: &mut App) -> color_eyre::Result<()> {
        self.terminal.autoresize()?;
        self.terminal.draw(|frame| {
            let area = frame.area();
            let prepared = prepare_app_view(app, area, &mut self.transcript_cache);
            frame.render_widget(app_view(app, prepared), area);
        })?;
        Ok(())
    }

    pub fn restore(&mut self) -> io::Result<()> {
        if self.restored {
            return Ok(());
        }

        let mut stdout = std::io::stdout();
        let mode_result = disable_terminal_modes(&mut stdout);
        let terminal_result = ratatui::try_restore();

        self.restored = true;
        mode_result?;
        terminal_result?;
        Ok(())
    }
}

impl Drop for TerminalHost {
    fn drop(&mut self) {
        let _ = self.restore();
    }
}

fn enable_terminal_modes(writer: &mut impl io::Write) -> io::Result<()> {
    execute!(
        writer,
        EnableBracketedPaste,
        EnableMouseCapture,
    )
}

fn disable_terminal_modes(writer: &mut impl io::Write) -> io::Result<()> {
    execute!(
        writer,
        DisableBracketedPaste,
        DisableMouseCapture,
        Show
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terminal_modes_enable_bracketed_paste() {
        let mut output = Vec::new();

        enable_terminal_modes(&mut output).expect("mode commands should write to buffer");

        let output = String::from_utf8(output).expect("crossterm commands should be UTF-8");
        assert!(output.contains("\x1b[?2004h"));
    }

    #[test]
    fn terminal_modes_disable_bracketed_paste() {
        let mut output = Vec::new();

        disable_terminal_modes(&mut output).expect("mode commands should write to buffer");

        let output = String::from_utf8(output).expect("crossterm commands should be UTF-8");
        assert!(output.contains("\x1b[?2004l"));
    }
}
