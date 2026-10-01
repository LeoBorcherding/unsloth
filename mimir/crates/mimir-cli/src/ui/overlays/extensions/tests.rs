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
fn plugin_skill_rows_show_local_names_sources_and_full_identity_in_details() {
    let mut manager = ExtensionsOverlay::loading();
    manager.tab = ExtensionTab::Skills;
    manager.loaded(ExtensionInventory {
        entries: vec![ExtensionEntry {
            id: "skill:plugin:org.example.research:review".into(),
            tab: ExtensionTab::Skills,
            scope: ExtensionScope::Global,
            name: "org.example.research:review".into(),
            description: "Inspect changes".into(),
            status: "available".into(),
            details: vec![ExtensionDetail::Field(
                "Source",
                "plugin org.example.research".into(),
            )],
            target: ExtensionTarget::Skill {
                name: "org.example.research:review".into(),
                path: None,
            },
            enabled: true,
            editable: false,
        }],
    });
    for (width, height) in [(60, 22), (100, 32)] {
        let (_, lines) = rendered(&manager, width, height);
        let (_, row) = row_with(&lines, "review");
        assert!(row.contains("[research]"), "{row}");
        assert!(!row.contains("org.example"), "{row}");
        assert!(row.contains("available"), "{row}");
    }
    manager.page = ExtensionPage::Details;
    let (_, lines) = rendered(&manager, 100, 32);
    let text = lines.join("\n");
    assert!(text.contains("org.example.research:review"), "{text}");
    assert_eq!(
        manager.selected_entry().unwrap().name,
        "org.example.research:review"
    );
}

#[test]
fn plugin_titles_that_match_skill_ids_are_not_relabeled() {
    let canonical = "org.example.research:review";
    let mut manager = ExtensionsOverlay::loading();
    manager.loaded(ExtensionInventory {
        entries: vec![
            plugin(canonical, "Plugin title", "installed", Vec::new()),
            ExtensionEntry {
                id: format!("skill:plugin:{canonical}"),
                tab: ExtensionTab::Skills,
                scope: ExtensionScope::Global,
                name: canonical.into(),
                description: "Skill".into(),
                status: "available".into(),
                details: Vec::new(),
                target: ExtensionTarget::Skill {
                    name: canonical.into(),
                    path: None,
                },
                enabled: true,
                editable: false,
            },
        ],
    });
    let (_, lines) = rendered(&manager, 100, 32);
    let (_, row) = row_with(&lines, "Plugin title");
    assert!(row.contains(canonical), "{row}");
    assert!(!row.contains("[research]"), "{row}");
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
                .find(|&x| buffer[(x, y)].symbol() == "●")
                .map(|x| (x, y))
        })
        .collect();
    assert_eq!(positions.len(), 2);
    assert_eq!(positions[0].0, positions[1].0);
    assert_eq!(buffer[positions[1]].fg, crate::ui::theme::success_color());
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

fn plugin(
    name: &str,
    description: &str,
    status: &str,
    details: Vec<ExtensionDetail>,
) -> ExtensionEntry {
    ExtensionEntry {
        id: format!("plugin:{name}"),
        tab: ExtensionTab::Plugins,
        scope: ExtensionScope::Global,
        name: name.into(),
        description: description.into(),
        status: status.into(),
        details,
        target: ExtensionTarget::Plugin {
            id: name.into(),
            runtime: false,
        },
        enabled: status != "disabled",
        editable: true,
    }
}

fn plugins_manager() -> ExtensionsOverlay {
    let home = dirs::home_dir().unwrap_or_default();
    let mut inventory = ExtensionInventory {
        entries: vec![
            plugin(
                "Unsloth Workbench",
                "Fine-tune and evaluate models with Unsloth from the sidebar",
                "mounted",
                vec![
                    ExtensionDetail::Field("Id", "dev.mimir.unsloth".into()),
                    ExtensionDetail::Field("Version", "0.3.0 · session".into()),
                    ExtensionDetail::Field(
                        "Source",
                        "https://example.test/unsloth-workbench/releases/download/v0.3.0/unsloth-workbench-0.3.0.mimir".into(),
                    ),
                    ExtensionDetail::Path(
                        "Path",
                        home.join(".mimir/plugins/packages/dev.mimir.unsloth/0.3.0/a1b2c3d4e5f60718293a4b5c6d7e8f90"),
                    ),
                    ExtensionDetail::Field("Config", "model, max_steps, output_dir".into()),
                    ExtensionDetail::Field("License", "Apache-2.0".into()),
                ],
            ),
            plugin("Browser Review", "dev.mimir.browser-review", "disabled", Vec::new()),
            plugin(
                "Board",
                "dev.mimir.board",
                "load failed",
                vec![ExtensionDetail::Issue(
                    "component rejected: import mimir:bus/provider@0.2.0 is not provided".into(),
                )],
            ),
        ],
    };
    inventory.diagnostic(
        ExtensionTab::Plugins,
        "dev.example.broken: manifest version 3 is not supported by this Mimir".into(),
    );
    let mut manager = ExtensionsOverlay::loading();
    manager.loaded(inventory);
    manager
}

fn rendered(manager: &ExtensionsOverlay, width: u16, height: u16) -> (Buffer, Vec<String>) {
    let area = Rect::new(0, 0, width, height);
    let mut buffer = Buffer::empty(area);
    render(manager, area, false, &mut buffer);
    let lines = (0..height)
        .map(|y| {
            (0..width)
                .map(|x| buffer[(x, y)].symbol())
                .collect::<String>()
                .trim_end()
                .to_owned()
        })
        .collect();
    (buffer, lines)
}

fn row_with<'a>(lines: &'a [String], needle: &str) -> (u16, &'a str) {
    lines
        .iter()
        .enumerate()
        .find(|(_, line)| line.contains(needle))
        .map_or_else(
            || panic!("no row contains {needle:?}:\n{}", lines.join("\n")),
            |(y, line)| (u16::try_from(y).unwrap(), line.as_str()),
        )
}

fn column_of(line: &str, needle: &str) -> u16 {
    let byte = line.find(needle).unwrap();
    line[..byte].cell_width()
}

#[test]
fn extensions_list_rows_show_name_description_and_status_badges() {
    let manager = plugins_manager();
    let (buffer, lines) = rendered(&manager, 94, 16);
    println!("{}", lines.join("\n"));

    let (_, row) = row_with(&lines, "Unsloth Workbench");
    assert!(row.contains("→ Unsloth Workbench  Fine-tune and evaluate"));
    assert!(row.ends_with("● mounted│"));
    let (y, row) = row_with(&lines, "Browser Review");
    assert!(row.ends_with("○ disabled│"));
    assert_eq!(
        buffer[(column_of(row, "Browser"), y)].fg,
        crate::ui::theme::text_color()
    );
    assert_eq!(
        buffer[(column_of(row, "dev.mimir"), y)].fg,
        crate::ui::theme::subtle_color()
    );
    assert_eq!(
        buffer[(column_of(row, "○"), y)].fg,
        crate::ui::theme::muted_color()
    );

    let (y, row) = row_with(&lines, "Board");
    assert!(row.ends_with("⚠ 1 · load failed│"));
    assert_eq!(
        buffer[(column_of(row, "⚠"), y)].fg,
        crate::ui::theme::warning_color()
    );

    let (_, row) = row_with(&lines, "dev.example.broken");
    assert!(row.contains("dev.example.broken  manifest version 3"));
    assert!(row.ends_with("⚠ warning│"));
    assert!(!lines.join("\n").contains("Configuration warning"));
}

#[test]
fn extension_details_show_labelled_facts_and_issues() {
    let mut manager = plugins_manager();
    manager.page = ExtensionPage::Details;
    let (buffer, lines) = rendered(&manager, 94, 30);
    println!("{}", lines.join("\n"));
    let text = lines.join("\n");

    let (y, row) = row_with(&lines, "Version");
    assert!(row.contains("Version  0.3.0 · session"));
    assert_eq!(
        buffer[(column_of(row, "Version"), y)].fg,
        crate::ui::theme::subtle_color()
    );
    assert_eq!(
        buffer[(column_of(row, "0.3.0"), y)].fg,
        crate::ui::theme::text_color()
    );
    let (_, path) = row_with(&lines, "Path");
    if dirs::home_dir().is_some() {
        assert!(path.contains("Path     ~/.mimir/plugins/"));
    }
    assert!(path.contains('…'), "{path}");
    assert!(path.contains("e8f90"), "{path}");
    assert!(text.contains("Config   model, max_steps, output_dir"));
    assert!(text.contains("Scope    Global"));
    assert!(!text.contains('{'));

    manager.selected = Some("plugin:Board".into());
    let (buffer, lines) = rendered(&manager, 94, 30);
    println!("{}", lines.join("\n"));
    let (y, row) = row_with(&lines, "⚠ component rejected");
    assert_eq!(
        buffer[(column_of(row, "component"), y)].fg,
        crate::ui::theme::error_color()
    );
}
