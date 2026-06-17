mod codebase;
mod login;
mod model;
mod sessions;

#[cfg(test)]
mod tests;

use crate::commands::CommandPalette;

pub use self::codebase::{CodebaseOverlay, CodebaseOverlayItem};
pub use self::login::{LoginField, LoginOverlay, LoginStage, ProviderStatus};
pub use self::model::{ModelChoice, ModelOverlay, ModelOverlayAction, ModelOverlayMode};
pub use self::sessions::SessionsOverlay;

#[derive(Debug, Clone, Default)]
pub enum Overlay {
    #[default]
    None,
    CommandMenu(Box<CommandPalette>),
    Commands(Box<CommandPalette>),
    Codebase(Box<CodebaseOverlay>),
    Login(Box<LoginOverlay>),
    Model(Box<ModelOverlay>),
    Sessions(Box<SessionsOverlay>),
}

impl Overlay {
    pub const fn is_open(&self) -> bool {
        !matches!(self, Self::None)
    }

    pub fn insert_paste_text(&mut self, text: &str) -> bool {
        match self {
            Self::CommandMenu(commands) | Self::Commands(commands) => {
                commands.filter.insert_str(text);
                commands.clamp_selection();
                true
            }
            Self::Login(login) => login.insert_paste_text(text),
            Self::Model(model) => model.insert_paste_text(text),
            Self::Sessions(sessions) => {
                sessions.filter.insert_str(text);
                sessions.clamp_selection();
                true
            }
            Self::None | Self::Codebase(_) => false,
        }
    }
}
