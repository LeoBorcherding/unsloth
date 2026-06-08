use std::io;

use crossterm::{
    event::{DisableMouseCapture, EnableMouseCapture},
    execute,
    terminal::{LeaveAlternateScreen, disable_raw_mode},
};
use ratatui::DefaultTerminal;

use crate::{
    app::App,
    ui::{app_view, transcript::TranscriptRenderCache},
};

pub struct TerminalHost {
    terminal: DefaultTerminal,
    transcript_cache: TranscriptRenderCache,
    restored: bool,
}

impl TerminalHost {
    pub fn start() -> io::Result<Self> {
        let terminal = ratatui::try_init()?;
        if let Err(error) = execute!(std::io::stdout(), EnableMouseCapture) {
            ratatui::restore();
            return Err(error);
        }
        Ok(Self {
            terminal,
            transcript_cache: TranscriptRenderCache::default(),
            restored: false,
        })
    }

    pub fn draw(&mut self, app: &App) -> color_eyre::Result<()> {
        self.terminal.autoresize()?;
        self.terminal.draw(|frame| {
            frame.render_widget(app_view(app, &mut self.transcript_cache), frame.area());
        })?;
        Ok(())
    }

    pub fn restore(&mut self) -> io::Result<()> {
        if self.restored {
            return Ok(());
        }

        let cursor_result = self.terminal.show_cursor();
        let mouse_result = execute!(std::io::stdout(), DisableMouseCapture);
        let raw_result = disable_raw_mode();
        let screen_result = execute!(std::io::stdout(), LeaveAlternateScreen);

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
