use crate::codebase::{CodebaseSettings, CodebaseStatus};
use crate::commands::CommandPalette;

use super::{CodebaseOverlay, LoginOverlay, Overlay};

#[test]
fn overlay_paste_updates_filter_overlays() {
    let mut overlay = Overlay::CommandMenu(Box::new(CommandPalette::inline()));

    assert!(overlay.insert_paste_text("plan refactor"));

    let Overlay::CommandMenu(commands) = overlay else {
        panic!("expected command menu overlay");
    };
    assert_eq!(commands.filter.text(), "/plan refactor");
}

#[test]
fn overlay_paste_updates_login_editing_stage() {
    let mut login = LoginOverlay::new(1);
    login.open_custom_connection();
    login.next_field();
    let mut overlay = Overlay::Login(Box::new(login));

    assert!(overlay.insert_paste_text("http://localhost:11434"));

    let Overlay::Login(login) = overlay else {
        panic!("expected login overlay");
    };
    assert_eq!(login.base_url.text(), "http://localhost:11434");
}

#[test]
fn overlay_paste_ignores_non_editing_stage() {
    let mut overlay = Overlay::Codebase(Box::new(CodebaseOverlay::new(
        CodebaseSettings::default(),
        CodebaseStatus::disabled(),
    )));

    assert!(!overlay.insert_paste_text("ignored"));
}
