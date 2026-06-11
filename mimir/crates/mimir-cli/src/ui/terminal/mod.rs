use std::io;

use crossterm::{
    cursor::Show,
    event::{DisableMouseCapture, EnableMouseCapture},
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
        if let Err(error) = execute!(std::io::stdout(), EnableMouseCapture) {
            let _ = execute!(
                std::io::stdout(),
                DisableMouseCapture,
                Show
            );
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

        let mode_result = execute!(
            std::io::stdout(),
            DisableMouseCapture,
            Show
        );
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
