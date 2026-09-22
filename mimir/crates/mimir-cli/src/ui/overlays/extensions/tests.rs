use super::*;
use crate::extensions::{
    ExtensionEntry, ExtensionInventory, ExtensionScope, ExtensionTarget, edit::ExtensionEdit,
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
            details: vec!["Source: /packages/plugin".into()],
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
fn extensions_render_centered_tabs_and_right_aligned_statuses() {
    let area = Rect::new(0, 0, 120, 40);
    let mut buffer = Buffer::empty(area);
    render(&manager(), area, true, &mut buffer);
    let lines: Vec<String> = (0..area.height)
        .map(|y| (0..area.width).map(|x| buffer[(x, y)].symbol()).collect())
        .collect();
    let output = lines.join("\n");
    assert!(output.contains("Hooks"));
    assert!(output.contains("Plugins"));
    assert!(output.contains("MCP Servers"));
    assert!(output.contains("/ to search"));
    let positions: Vec<_> = (0..area.height)
        .filter_map(|y| {
            (0..area.width)
                .find(|&x| buffer[(x, y)].symbol() == "[")
                .filter(|&x| buffer[(x + 1, y)].symbol() == "i")
        })
        .collect();
    assert_eq!(positions.len(), 2);
    assert_eq!(positions[0], positions[1]);
    assert!(lines[0].trim().is_empty());
    assert!(lines[39].trim().is_empty());
    println!("{output}");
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

#[test]
fn extensions_report_preserves_multiline_diagnostics_and_scrolls() {
    let mut manager = manager();
    manager.page = ExtensionPage::Report;
    manager.message = Some("Applied with warnings\nFirst diagnostic\nSecond diagnostic".into());
    let area = Rect::new(0, 0, 60, 18);
    let mut buffer = Buffer::empty(area);
    render(&manager, area, true, &mut buffer);
    let output: String = buffer
        .content
        .iter()
        .map(ratatui::buffer::Cell::symbol)
        .collect();
    assert!(output.contains("First diagnostic"));
    assert!(output.contains("Second diagnostic"));
    manager.scroll = 2;
    let body = Rect::new(0, 0, 60, 1);
    let mut buffer = Buffer::empty(body);
    render_page(&manager, body, true, &mut buffer);
    let output: String = buffer
        .content
        .iter()
        .map(ratatui::buffer::Cell::symbol)
        .collect();
    assert!(output.starts_with("Second diagnostic"));
}

#[test]
fn extensions_empty_state_wraps_actions_on_narrow_terminals() {
    let mut manager = ExtensionsOverlay::loading();
    manager.loaded(ExtensionInventory::default());
    let area = Rect::new(0, 0, 56, 4);
    let mut buffer = Buffer::empty(area);
    render_list(&manager, area, &mut buffer);
    let output: String = buffer
        .content
        .iter()
        .map(ratatui::buffer::Cell::symbol)
        .collect();
    assert!(output.contains("No matching extensions"));
    assert!(output.contains("scope"));
}
