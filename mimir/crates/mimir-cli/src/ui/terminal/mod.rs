use std::{env, io};

#[cfg(feature = "termina-backend")]
use crossterm::terminal::{EnterAlternateScreen, LeaveAlternateScreen};
use crossterm::{
    cursor::{SetCursorStyle, Show},
    event::{DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture},
    execute,
};
use ratatui::{DefaultTerminal, Frame, Terminal, backend::Backend};
#[cfg(feature = "termina-backend")]
use ratatui::{
    backend::TerminaBackend,
    termina::{PlatformTerminal, Terminal as TerminaTerminalMode},
};

use crate::{
    app::App,
    ui::{
        app_view, cursor_position, prepare_app_view, transcript::TranscriptRenderCache,
        update_selection_snapshot,
    },
};

pub struct TerminalHost {
    terminal: TerminalSurface,
    transcript_cache: TranscriptRenderCache,
    restored: bool,
    mouse_capture: bool,
}

impl TerminalHost {
    pub fn start() -> io::Result<Self> {
        let mouse_capture = mouse_capture_enabled();
        let terminal = start_terminal(mouse_capture)?;
        Ok(Self {
            terminal,
            transcript_cache: TranscriptRenderCache::default(),
            restored: false,
            mouse_capture,
        })
    }

    pub fn draw(&mut self, app: &mut App) -> color_eyre::Result<()> {
        self.terminal.draw(app, &mut self.transcript_cache)?;
        Ok(())
    }

    pub fn restore(&mut self) -> io::Result<()> {
        if self.restored {
            return Ok(());
        }

        let mode_result = self.terminal.restore(self.mouse_capture);

        self.restored = true;
        mode_result?;
        Ok(())
    }
}

impl Drop for TerminalHost {
    fn drop(&mut self) {
        let _ = self.restore();
    }
}

enum TerminalSurface {
    Crossterm(DefaultTerminal),
    #[cfg(feature = "termina-backend")]
    Termina(Terminal<TerminaBackend<PlatformTerminal>>),
}

impl TerminalSurface {
    fn draw(
        &mut self,
        app: &mut App,
        transcript_cache: &mut TranscriptRenderCache,
    ) -> io::Result<()> {
        match self {
            Self::Crossterm(terminal) => draw_terminal(terminal, app, transcript_cache),
            #[cfg(feature = "termina-backend")]
            Self::Termina(terminal) => draw_terminal(terminal, app, transcript_cache),
        }
    }

    fn restore(&mut self, mouse_capture: bool) -> io::Result<()> {
        match self {
            Self::Crossterm(_) => {
                let mut stdout = std::io::stdout();
                let mode_result = disable_terminal_modes(&mut stdout, mouse_capture);
                let terminal_result = ratatui::try_restore();
                mode_result?;
                terminal_result
            }
            #[cfg(feature = "termina-backend")]
            Self::Termina(terminal) => {
                let backend = terminal.backend_mut();
                disable_terminal_modes(backend, mouse_capture)?;
                execute!(
                    backend,
                    LeaveAlternateScreen,
                    Show,
                    SetCursorStyle::DefaultUserShape
                )?;
                Ok(())
            }
        }
    }
}

fn draw_terminal<B: Backend<Error = io::Error>>(
    terminal: &mut Terminal<B>,
    app: &mut App,
    transcript_cache: &mut TranscriptRenderCache,
) -> io::Result<()> {
    terminal.draw(|frame| render_frame(frame, app, transcript_cache))?;
    Ok(())
}

fn render_frame(
    frame: &mut Frame<'_>,
    app: &mut App,
    transcript_cache: &mut TranscriptRenderCache,
) {
    let area = frame.area();
    let prepared = prepare_app_view(app, area, transcript_cache);
    let cursor = cursor_position(app, &prepared);
    frame.render_widget(app_view(app, prepared), area);
    update_selection_snapshot(app, area, frame.buffer_mut());
    if let Some(cursor) = cursor {
        frame.set_cursor_position(cursor);
    }
}

fn start_terminal(mouse_capture: bool) -> io::Result<TerminalSurface> {
    #[cfg(feature = "termina-backend")]
    if env_flag_enabled("MIMIR_TERMINA") {
        return start_termina_terminal(mouse_capture);
    }

    let terminal = ratatui::try_init()?;
    let mut stdout = std::io::stdout();
    if let Err(error) = enable_terminal_modes(&mut stdout, mouse_capture) {
        let _ = disable_terminal_modes(&mut stdout, mouse_capture);
        ratatui::restore();
        return Err(error);
    }
    Ok(TerminalSurface::Crossterm(terminal))
}

#[cfg(feature = "termina-backend")]
fn start_termina_terminal(mouse_capture: bool) -> io::Result<TerminalSurface> {
    let mut output = PlatformTerminal::new()?;
    output.enter_raw_mode()?;
    if let Err(error) = execute!(output, EnterAlternateScreen) {
        let _ = output.enter_cooked_mode();
        return Err(error);
    }
    if let Err(error) = enable_terminal_modes(&mut output, mouse_capture) {
        let _ = disable_terminal_modes(&mut output, mouse_capture);
        let _ = execute!(output, LeaveAlternateScreen);
        let _ = output.enter_cooked_mode();
        return Err(error);
    }
    let backend = TerminaBackend::new(output);
    let terminal = Terminal::new(backend)?;
    Ok(TerminalSurface::Termina(terminal))
}

fn enable_terminal_modes(writer: &mut impl io::Write, mouse_capture: bool) -> io::Result<()> {
    if mouse_capture {
        execute!(
            writer,
            EnableBracketedPaste,
            EnableMouseCapture,
            SetCursorStyle::SteadyBar
        )
    } else {
        execute!(writer, EnableBracketedPaste, SetCursorStyle::SteadyBar)
    }
}

fn disable_terminal_modes(writer: &mut impl io::Write, _mouse_capture: bool) -> io::Result<()> {
    execute!(
        writer,
        DisableBracketedPaste,
        DisableMouseCapture,
        Show,
        SetCursorStyle::DefaultUserShape
    )
}

fn mouse_capture_enabled() -> bool {
    !env_flag_disabled("MIMIR_MOUSE_CAPTURE")
}

fn env_flag_disabled(name: &str) -> bool {
    env::var(name)
        .is_ok_and(|value| matches!(value.as_str(), "0" | "false" | "FALSE" | "off" | "OFF"))
}

#[cfg(feature = "termina-backend")]
fn env_flag_enabled(name: &str) -> bool {
    env::var(name).is_ok_and(|value| matches!(value.as_str(), "1" | "true" | "TRUE" | "on" | "ON"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terminal_modes_enable_bracketed_paste() {
        let mut output = Vec::new();

        enable_terminal_modes(&mut output, true).expect("mode commands should write to buffer");

        let output = String::from_utf8(output).expect("crossterm commands should be UTF-8");
        assert!(output.contains("\x1b[?2004h"));
    }

    #[test]
    fn terminal_modes_disable_bracketed_paste() {
        let mut output = Vec::new();

        disable_terminal_modes(&mut output, true).expect("mode commands should write to buffer");

        let output = String::from_utf8(output).expect("crossterm commands should be UTF-8");
        assert!(output.contains("\x1b[?2004l"));
    }

    #[test]
    fn terminal_modes_can_skip_mouse_capture() {
        let mut output = Vec::new();

        enable_terminal_modes(&mut output, false).expect("mode commands should write to buffer");

        let output = String::from_utf8(output).expect("crossterm commands should be UTF-8");
        assert!(output.contains("\x1b[?2004h"));
        assert!(!output.contains("\x1b[?1000h"));
    }
}
