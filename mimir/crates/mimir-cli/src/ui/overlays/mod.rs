mod commands;
mod login;
mod sessions;
mod shell;
mod tool_output;

use ratatui::{buffer::Buffer, layout::Rect};

use crate::state::Overlay;

pub(super) fn render_overlay(
    overlay: &Overlay,
    area: Rect,
    prompt_area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    match overlay {
        Overlay::None => {}
        Overlay::CommandMenu(commands) => {
            commands::render_command_menu(commands, area, prompt_area, buf);
        }
        Overlay::Commands(commands) => {
            commands::render_command_palette(commands, area, cursor_visible, buf);
        }
        Overlay::Login(login) => login::render_login_overlay(login, area, cursor_visible, buf),
        Overlay::Sessions(sessions) => {
            sessions::render_sessions_overlay(sessions, area, cursor_visible, buf);
        }
        Overlay::ToolOutput(output) => {
            tool_output::render_tool_output_overlay(output, area, buf);
        }
    }
}
