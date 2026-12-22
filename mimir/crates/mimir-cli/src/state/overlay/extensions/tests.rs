use super::*;
use crate::extensions::ExtensionTarget;

fn plugin(id: &str, runtime: bool) -> ExtensionEntry {
    ExtensionEntry {
        id: id.into(),
        tab: ExtensionTab::Plugins,
        scope: ExtensionScope::Global,
        name: id.into(),
        description: "test".into(),
        status: "installed".into(),
        details: vec![],
        target: ExtensionTarget::Plugin {
            id: id.into(),
            runtime,
        },
        enabled: true,
        editable: true,
    }
}

#[test]
fn extensions_selection_survives_refresh_and_scopes_show_session_plugin_policy() {
    let mut manager = ExtensionsOverlay::loading();
    manager.loaded(ExtensionInventory {
        entries: vec![plugin("one", false), plugin("two", true)],
    });
    manager.handle_input(OverlayInputAction::Next);
    assert_eq!(manager.selected.as_deref(), Some("two"));
    manager.loaded(ExtensionInventory {
        entries: vec![plugin("two", true), plugin("one", false)],
    });
    assert_eq!(manager.selected.as_deref(), Some("two"));
    manager.scope = ExtensionScope::Workspace;
    manager.reconcile_selection();
    assert_eq!(manager.entries().len(), 1);
    assert_eq!(manager.selected.as_deref(), Some("one"));
}

#[test]
fn extensions_search_paste_and_escape_are_local() {
    let mut manager = ExtensionsOverlay::loading();
    manager.loaded(ExtensionInventory {
        entries: vec![plugin("插件", false), plugin("other", false)],
    });
    manager.handle_input(OverlayInputAction::EditText(TextEdit::plain_char('/')));
    assert!(manager.insert_paste_text("插件"));
    assert_eq!(manager.entries().len(), 1);
    assert_eq!(
        manager.handle_input(OverlayInputAction::Back),
        OverlayEffect::None
    );
    assert!(!manager.searching);
    assert_eq!(
        manager.handle_input(OverlayInputAction::Back),
        OverlayEffect::Back
    );
    manager.handle_input(OverlayInputAction::Tab);
    assert_eq!(manager.tab, ExtensionTab::Skills);
    manager.handle_input(OverlayInputAction::BackTab);
    assert_eq!(manager.tab, ExtensionTab::Plugins);
}

#[test]
fn extensions_read_only_skill_body_can_still_toggle_policy() {
    let mut entry = plugin("bundled", false);
    entry.tab = ExtensionTab::Skills;
    entry.target = ExtensionTarget::Skill {
        name: "bundled".into(),
        path: None,
    };
    entry.editable = false;
    let mut manager = ExtensionsOverlay::loading();
    manager.tab = ExtensionTab::Skills;
    manager.loaded(ExtensionInventory {
        entries: vec![entry],
    });
    assert_eq!(
        manager.handle_input(OverlayInputAction::EditText(TextEdit::plain_char('e'))),
        OverlayEffect::None
    );
    assert_eq!(
        manager.handle_input(OverlayInputAction::EditText(TextEdit::plain_char('t'))),
        OverlayEffect::Extensions(ExtensionAction::Toggle)
    );
}
