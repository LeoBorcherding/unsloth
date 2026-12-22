use super::*;
use crate::extensions::{
    ExtensionDetail, ExtensionEntry, ExtensionInventory, ExtensionScope, ExtensionTarget,
    edit::ExtensionEdit,
};

fn manager() -> ExtensionsOverlay {
    let mut manager = ExtensionsOverlay::loading();
    manager.loaded(ExtensionInventory {
        entries: [
            "browser-review v0.8.2",
            "插件 👩‍💻 very long unicode name that must never overwrite status",
        ]
        .into_iter()
        .map(|name| ExtensionEntry {
            id: name.into(),
            tab: ExtensionTab::Plugins,
            scope: ExtensionScope::Global,
            name: name.into(),
            description: "A package".into(),
            status: "installed".into(),
            details: vec![ExtensionDetail::Field("Source", "/packages/plugin".into())],
            target: ExtensionTarget::Plugin {
                id: name.into(),
                runtime: false,
            },
            enabled: true,
            editable: true,
        })
        .collect(),
    });
    manager
}

#[test]
fn extensions_resize_tiny_narrow_and_editor_render_without_overflow() {
    for (width, height) in [(1, 1), (10, 4), (32, 10), (60, 18), (120, 40)] {
        let area = Rect::new(0, 0, width, height);
        let mut buffer = Buffer::empty(area);
        let mut manager = manager();
        render(&manager, area, true, &mut buffer);
        manager.page = ExtensionPage::Details;
        render(&manager, area, true, &mut buffer);
        manager.edit(ExtensionEdit::InstallPlugin);
        manager.insert_paste_text("路径\nsecond line");
        render(&manager, area, true, &mut buffer);
        assert_eq!(
            buffer.content.len(),
            usize::from(width) * usize::from(height)
        );
    }
}
