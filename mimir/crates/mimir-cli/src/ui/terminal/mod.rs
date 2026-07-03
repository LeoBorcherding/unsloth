use std::{env, io};

use ratatui::{
    Frame, Terminal,
    backend::{Backend, TerminaBackend},
    termina::{
        EventReader, PlatformHandle, PlatformTerminal, Terminal as TerminaTerminalMode,
        escape::csi::{self, Csi, KittyKeyboardFlags},
        style::CursorStyle,
    },
};

use crate::{
    app::App,
    ui::{
        app_view, prepare_app_view, prompt::PromptRenderCache, transcript::TranscriptRenderCache,
        update_selection_snapshot,
    },
};

const ALTERNATE_SCROLL_MODE: u16 = 1007;

const KEYBOARD_ENHANCEMENT_STACK_DEPTH: u8 = 1;

type AppTerminal = Terminal<TerminaBackend<PlatformTerminal>>;

pub struct TerminalHost {
    terminal: Option<AppTerminal>,
    events: EventReader,
    transcript_cache: TranscriptRenderCache,

    prompt_cache: PromptRenderCache,
    restored: bool,
    mouse_capture: bool,
}

impl TerminalHost {
    pub fn start() -> io::Result<Self> {
        let mouse_capture = mouse_capture_enabled();
        let mut output = PlatformTerminal::new()?;
        output.enter_raw_mode()?;
        output.set_panic_hook(move |handle: &mut PlatformHandle| {
            let _ = disable_terminal_modes(handle, mouse_capture);
        });

        let events = output.event_reader();
        let backend = TerminaBackend::new(output);
        let mut terminal = Terminal::new(backend)?;
        if let Err(error) = enable_terminal_modes(terminal.backend_mut(), mouse_capture) {
            let _ = disable_terminal_modes(terminal.backend_mut(), mouse_capture);
            drop(terminal);
            return Err(error);
        }

        Ok(Self {
            terminal: Some(terminal),
            events,
            transcript_cache: TranscriptRenderCache::default(),

            prompt_cache: PromptRenderCache::default(),
            restored: false,
            mouse_capture,
        })
    }

    pub fn event_reader(&self) -> EventReader {
        self.events.clone()
    }

    pub fn draw(&mut self, app: &mut App) -> color_eyre::Result<()> {
        let terminal = self
            .terminal
            .as_mut()
            .ok_or_else(|| io::Error::other("terminal has already been restored"))?;
        draw_terminal(
            terminal,
            app,
            &mut self.transcript_cache,
            &mut self.prompt_cache,
        )?;
        Ok(())
    }

    pub fn restore(&mut self) -> io::Result<()> {
        if self.restored {
            return Ok(());
        }

        let mode_result = if let Some(mut terminal) = self.terminal.take() {
            let result = disable_terminal_modes(terminal.backend_mut(), self.mouse_capture);
            drop(terminal);
            result
        } else {
            Ok(())
        };

        self.restored = true;
        mode_result
    }
}

impl Drop for TerminalHost {
    fn drop(&mut self) {
        let _ = self.restore();
    }
}

fn draw_terminal<B: Backend<Error = io::Error>>(
    terminal: &mut Terminal<B>,
    app: &mut App,
    transcript_cache: &mut TranscriptRenderCache,

    prompt_cache: &mut PromptRenderCache,
) -> io::Result<()> {
    terminal.draw(|frame| render_frame(frame, app, transcript_cache, prompt_cache))?;
    Ok(())
}

fn render_frame(
    frame: &mut Frame<'_>,
    app: &mut App,
    transcript_cache: &mut TranscriptRenderCache,

    prompt_cache: &mut PromptRenderCache,
) {
    let area = frame.area();
    let prepared = prepare_app_view(app, area, transcript_cache, prompt_cache);
    frame.render_widget(app_view(app, prepared, prompt_cache), area);
    update_selection_snapshot(app, frame.buffer_mut());
}

fn enable_terminal_modes(writer: &mut impl io::Write, mouse_capture: bool) -> io::Result<()> {
    write_dec_set(
        writer,
        csi::DecPrivateModeCode::ClearAndEnableAlternateScreen,
    )?;
    write_dec_reset(writer, csi::DecPrivateModeCode::ShowCursor)?;
    write_dec_set(writer, csi::DecPrivateModeCode::BracketedPaste)?;

    write_csi(
        writer,
        &Csi::Keyboard(csi::Keyboard::PushFlags(keyboard_enhancement_flags())),
    )?;
    if mouse_capture {
        write_dec_set(writer, csi::DecPrivateModeCode::MouseTracking)?;
        write_dec_set(writer, csi::DecPrivateModeCode::ButtonEventMouse)?;
        write_dec_set(writer, csi::DecPrivateModeCode::AnyEventMouse)?;
        write_dec_set(writer, csi::DecPrivateModeCode::RXVTMouse)?;
        write_dec_set(writer, csi::DecPrivateModeCode::SGRMouse)?;
        write_dec_set_unspecified(writer, ALTERNATE_SCROLL_MODE)?;
    }
    writer.flush()
}

fn disable_terminal_modes(writer: &mut impl io::Write, mouse_capture: bool) -> io::Result<()> {
    write_csi(
        writer,
        &Csi::Keyboard(csi::Keyboard::PopFlags(KEYBOARD_ENHANCEMENT_STACK_DEPTH)),
    )?;

    write_dec_reset(writer, csi::DecPrivateModeCode::BracketedPaste)?;
    if mouse_capture {
        write_dec_reset_unspecified(writer, ALTERNATE_SCROLL_MODE)?;
        write_dec_reset(writer, csi::DecPrivateModeCode::SGRMouse)?;
        write_dec_reset(writer, csi::DecPrivateModeCode::RXVTMouse)?;
        write_dec_reset(writer, csi::DecPrivateModeCode::AnyEventMouse)?;
        write_dec_reset(writer, csi::DecPrivateModeCode::ButtonEventMouse)?;
        write_dec_reset(writer, csi::DecPrivateModeCode::MouseTracking)?;
    }
    write_csi(
        writer,
        &Csi::Cursor(csi::Cursor::CursorStyle(CursorStyle::Default)),
    )?;
    write_dec_set(writer, csi::DecPrivateModeCode::ShowCursor)?;
    write_dec_reset(
        writer,
        csi::DecPrivateModeCode::ClearAndEnableAlternateScreen,
    )?;
    writer.flush()
}

fn keyboard_enhancement_flags() -> KittyKeyboardFlags {
    // Disambiguation lets terminals report modified Enter as CSI-u while event types preserve
    // real key-repeat events instead of making repeat handling guess from repeated bytes.
    KittyKeyboardFlags::DISAMBIGUATE_ESCAPE_CODES | KittyKeyboardFlags::REPORT_EVENT_TYPES
}

fn write_dec_set(writer: &mut impl io::Write, code: csi::DecPrivateModeCode) -> io::Result<()> {
    write_csi(
        writer,
        &dec_mode(csi::Mode::SetDecPrivateMode, dec_code(code)),
    )
}

fn write_dec_reset(writer: &mut impl io::Write, code: csi::DecPrivateModeCode) -> io::Result<()> {
    write_csi(
        writer,
        &dec_mode(csi::Mode::ResetDecPrivateMode, dec_code(code)),
    )
}

fn write_dec_set_unspecified(writer: &mut impl io::Write, code: u16) -> io::Result<()> {
    write_csi(
        writer,
        &dec_mode(
            csi::Mode::SetDecPrivateMode,
            csi::DecPrivateMode::Unspecified(code),
        ),
    )
}

fn write_dec_reset_unspecified(writer: &mut impl io::Write, code: u16) -> io::Result<()> {
    write_csi(
        writer,
        &dec_mode(
            csi::Mode::ResetDecPrivateMode,
            csi::DecPrivateMode::Unspecified(code),
        ),
    )
}

fn dec_code(code: csi::DecPrivateModeCode) -> csi::DecPrivateMode {
    csi::DecPrivateMode::Code(code)
}

fn dec_mode(mode: fn(csi::DecPrivateMode) -> csi::Mode, private_mode: csi::DecPrivateMode) -> Csi {
    Csi::Mode(mode(private_mode))
}

fn write_csi(writer: &mut impl io::Write, csi: &Csi) -> io::Result<()> {
    write!(writer, "{csi}")
}

fn mouse_capture_enabled() -> bool {
    !env_flag_disabled("MIMIR_MOUSE_CAPTURE")
}

fn env_flag_disabled(name: &str) -> bool {
    env::var(name)
        .is_ok_and(|value| matches!(value.as_str(), "0" | "false" | "FALSE" | "off" | "OFF"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terminal_modes_enable_bracketed_paste_and_mouse_modes() {
        let mut output = Vec::new();

        enable_terminal_modes(&mut output, true).expect("mode commands should write to buffer");

        let output = String::from_utf8(output).expect("termina commands should be UTF-8");
        assert!(output.contains("\x1b[?1049h"));
        assert!(output.contains("\x1b[?25l"));
        assert!(output.contains("\x1b[?2004h"));

        assert!(output.contains("\x1b[>3u"));
        assert!(output.contains("\x1b[?1000h"));
        assert!(output.contains("\x1b[?1002h"));
        assert!(output.contains("\x1b[?1003h"));
        assert!(output.contains("\x1b[?1015h"));
        assert!(output.contains("\x1b[?1006h"));
        assert!(output.contains("\x1b[?1007h"));
        assert!(!output.contains("\x1b[?25h"));
    }

    #[test]
    fn terminal_modes_can_skip_mouse_capture() {
        let mut output = Vec::new();

        enable_terminal_modes(&mut output, false).expect("mode commands should write to buffer");

        let output = String::from_utf8(output).expect("termina commands should be UTF-8");
        assert!(output.contains("\x1b[?2004h"));

        assert!(output.contains("\x1b[>3u"));
        assert!(output.contains("\x1b[?25l"));
        assert!(!output.contains("\x1b[?25h"));
        assert!(!output.contains("\x1b[?1000h"));
        assert!(!output.contains("\x1b[?1002h"));
        assert!(!output.contains("\x1b[?1003h"));
        assert!(!output.contains("\x1b[?1015h"));
        assert!(!output.contains("\x1b[?1006h"));
        assert!(!output.contains("\x1b[?1007h"));
    }

    #[test]
    fn terminal_modes_cleanup_resets_modes_and_cursor() {
        let mut output = Vec::new();

        disable_terminal_modes(&mut output, true).expect("mode commands should write to buffer");

        let output = String::from_utf8(output).expect("termina commands should be UTF-8");
        assert!(output.contains("\x1b[<1u"));

        assert!(output.contains("\x1b[?2004l"));
        assert!(output.contains("\x1b[?1007l"));
        assert!(output.contains("\x1b[?1000l"));
        assert!(output.contains("\x1b[0 q"));
        assert!(output.contains("\x1b[?25h"));
        assert!(output.contains("\x1b[?1049l"));
    }
}
