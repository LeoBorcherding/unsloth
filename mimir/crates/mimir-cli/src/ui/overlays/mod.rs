mod agents;
mod commands;
mod login;
mod model;
mod sessions;
mod settings;
mod shell;
mod tree;

use ratatui::{buffer::Buffer, layout::Rect};

use crate::state::Overlay;

pub(super) use commands::command_menu_height;

pub(super) fn render_overlay(
    overlay: &Overlay,
    area: Rect,
    inline_menu: Option<Rect>,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    match overlay {
        Overlay::None => {}
        Overlay::CommandMenu(commands) => {
            commands::render_command_menu(commands, inline_menu, buf);
        }
        Overlay::Commands(commands) => {
            commands::render_command_palette(commands, area, cursor_visible, buf);
        }
        Overlay::Login(login) => login::render_login_overlay(login, area, cursor_visible, buf),
        Overlay::Model(model) => model::render_model_overlay(model, area, cursor_visible, buf),
        Overlay::Settings(settings) => settings::render_settings_overlay(settings, area, buf),
        Overlay::Sessions(sessions) => {
            sessions::render_sessions_overlay(sessions, area, cursor_visible, buf);
        }
        Overlay::Tree(tree) => tree::render_tree_overlay(tree, area, buf),
        Overlay::Agents(agent_overlay) => {
            agents::render(agent_overlay, area, cursor_visible, buf);
        }
    }
}
