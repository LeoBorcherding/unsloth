use super::shell::render_modal_frame;
use crate::ui::{layout::centered_rect, text::width::truncate_to_width_with_ellipsis, theme};
use crate::{
    extensions::ExtensionTab,
    state::{ExtensionPage, ExtensionsOverlay},
};
use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::{Constraint, Layout, Rect},
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget, Wrap},
};

pub(super) fn render(
    manager: &ExtensionsOverlay,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    let height = if matches!(manager.page, ExtensionPage::List) {
        u16::try_from(manager.entries().len().clamp(3, 10)).unwrap_or(10) + 8
    } else {
        26
    };
    let modal = centered_rect(area, 94, height);
    let inner = render_modal_frame(modal, buf);
    if inner.is_empty() {
        return;
    }
    let [tabs, divider, search, separator, body, message, footer] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Min(0),
        Constraint::Length(1),
        Constraint::Length(1),
    ])
    .areas(inner);
    render_tabs(manager, tabs, buf);
    for line in [divider, separator] {
        Paragraph::new("─".repeat(usize::from(line.width)))
            .style(Style::default().fg(theme::muted_color()))
            .render(line, buf);
    }
    let scope = format!("{} ▾ [s]", manager.scope.label());
    let scope_width = scope.cell_width().min(search.width / 2);
    let [filter, scope_area] =
        Layout::horizontal([Constraint::Min(0), Constraint::Length(scope_width)]).areas(search);
    if manager.searching {
        render_text_editor(&manager.search, filter, cursor_visible, buf);
    } else {
        let label = if manager.search.is_empty() {
            "/ to search".into()
        } else {
            format!("/ {}", manager.search.text())
        };
        Paragraph::new(label)
            .style(Style::default().fg(theme::subtle_color()))
            .render(filter, buf);
    }
    Paragraph::new(scope)
        .style(Style::default().fg(theme::subtle_color()))
        .render(scope_area, buf);
    render_page(manager, body, cursor_visible, buf);
    let notice = manager
        .error
        .as_deref()
        .or(manager.message.as_deref())
        .unwrap_or("");
    let notice = if manager.request_id.is_some() {
        "Working… · Esc backs out without cancelling accepted work"
    } else {
        notice
    };
    Paragraph::new(notice)
        .style(Style::default().fg(if manager.error.is_some() {
            theme::accent_color()
        } else {
            theme::subtle_color()
        }))
        .render(message, buf);
    let help = match manager.page {
        ExtensionPage::List if inner.width < 65 => {
            "Tab tabs · / search · s scope · ↵ details · Esc close"
        }
        // Skills are created as SKILL.md files, not from here.
        ExtensionPage::List if manager.tab == ExtensionTab::Skills => {
            "Tab tabs · / search · s scope · ↵ details · a Apply · r refresh · Esc close"
        }
        ExtensionPage::List => {
            "Tab tabs · / search · s scope · ↵ details · n add · a Apply · r refresh · Esc close"
        }
        ExtensionPage::Details if manager.tab == ExtensionTab::Mcp => {
            "e Edit · t Toggle · d Remove · n Add · c Reconnect · a Apply/reload · Esc back"
        }
        ExtensionPage::Details if manager.tab == ExtensionTab::Skills => {
            "e Edit · t Toggle · d Remove · a Apply · Esc back"
        }
        ExtensionPage::Details => "e Edit · t Toggle · d Remove · n Add · a Apply · Esc back",
        ExtensionPage::Editor { .. } => {
            "Ctrl-S Save · Esc Cancel · Save persists; Apply changes the live session when idle"
        }
        ExtensionPage::Report => "↑↓ scroll · a Apply saved changes · Esc back",
        ExtensionPage::Remove { .. } => "y Remove · Esc Cancel",
    };
    Paragraph::new(help)
        .style(Style::default().fg(theme::subtle_color()))
        .render(footer, buf);
}

fn render_page(manager: &ExtensionsOverlay, body: Rect, cursor_visible: bool, buf: &mut Buffer) {
    match &manager.page {
        ExtensionPage::List => render_list(manager, body, buf),
        ExtensionPage::Details => render_details(manager, body, buf),
        ExtensionPage::Report => {
            Paragraph::new(
                manager
                    .error
                    .as_deref()
                    .or(manager.message.as_deref())
                    .unwrap_or("No result"),
            )
            .wrap(Wrap { trim: false })
            .scroll((manager.scroll, 0))
            .render(body, buf);
        }
        ExtensionPage::Editor {
            edit,
            text,
            discard,
            ..
        } => {
            if *discard {
                Paragraph::new("Discard unsaved changes?\n\n[y] Discard    [Esc] Keep editing")
                    .wrap(Wrap { trim: false })
                    .render(body, buf);
            } else {
                let [help, editor] =
                    Layout::vertical([Constraint::Length(2), Constraint::Min(0)]).areas(body);
                Paragraph::new(edit.help())
                    .style(Style::default().fg(theme::subtle_color()))
                    .wrap(Wrap { trim: false })
                    .render(help, buf);
                render_text_editor(text, editor, cursor_visible, buf);
            }
        }
        ExtensionPage::Remove { name, .. } => {
            Paragraph::new(format!("Remove {name}?\n\nThis deletes the selected source. An inherited definition may become effective again. Plugin private state and configuration are retained.\n\n[y] Confirm removal    [Esc] Cancel"))
                .wrap(Wrap { trim: false }).render(body, buf);
        }
    }
}

fn render_text_editor(
    editor: &crate::state::TextEditor,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    if area.is_empty() {
        return;
    }
    let mut textarea = editor.textarea().clone();
    textarea.set_style(
        Style::default()
            .fg(theme::text_color())
            .bg(theme::modal_bg()),
    );
    textarea.set_cursor_style(if cursor_visible {
        theme::cursor_style()
    } else {
        Style::default()
            .fg(theme::text_color())
            .bg(theme::modal_bg())
    });
    (&textarea).render(area, buf);
}

fn render_tabs(manager: &ExtensionsOverlay, area: Rect, buf: &mut Buffer) {
    let compact = area.width < 48;
    let spans = ExtensionTab::ALL
        .into_iter()
        .flat_map(|tab| {
            let label = if compact && tab == ExtensionTab::Mcp {
                "MCP"
            } else {
                tab.label()
            };
            let style = if manager.tab == tab {
                Style::default()
                    .fg(theme::text_color())
                    .bg(theme::highlight_bg())
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(theme::subtle_color())
            };
            [Span::styled(format!(" {label} "), style), Span::raw(" ")]
        })
        .collect::<Vec<_>>();
    Paragraph::new(Line::from(spans)).render(area, buf);
}

fn render_list(manager: &ExtensionsOverlay, area: Rect, buf: &mut Buffer) {
    if manager.inventory.is_none() {
        Paragraph::new(if manager.error.is_some() {
            "Inventory unavailable · r Retry"
        } else {
            "Loading extensions…"
        })
        .render(area, buf);
        return;
    }
    let entries = manager.entries();
    if entries.is_empty() {
        Paragraph::new("No matching extensions · n Add / install · s Change scope")
            .wrap(Wrap { trim: false })
            .render(area, buf);
        return;
    }
    let selected = entries
        .iter()
        .position(|entry| Some(&entry.id) == manager.selected.as_ref())
        .unwrap_or(0);
    let start = selected.saturating_sub(usize::from(area.height).saturating_sub(1));
    for (row, entry) in entries
        .iter()
        .skip(start)
        .take(usize::from(area.height))
        .enumerate()
    {
        let y = area.y + u16::try_from(row).unwrap_or(0);
        let selected = Some(&entry.id) == manager.selected.as_ref();
        let line = Rect::new(area.x, y, area.width, 1);
        let style = Style::default().fg(theme::text_color()).bg(if selected {
            theme::highlight_bg()
        } else {
            theme::modal_bg()
        });
        buf.set_style(line, style);
        let status = format!("[{}]", entry.status);
        let status_width = status.cell_width().min(area.width / 2);
        let [name, status_area] =
            Layout::horizontal([Constraint::Min(0), Constraint::Length(status_width)]).areas(line);
        let label = format!(
            "{} {} ({})",
            if selected { "›" } else { " " },
            entry.name,
            entry.scope.label()
        );
        Paragraph::new(truncate_to_width_with_ellipsis(
            &label,
            usize::from(name.width.saturating_sub(1)),
        ))
        .style(style)
        .render(name, buf);
        Paragraph::new(truncate_to_width_with_ellipsis(
            &status,
            usize::from(status_width),
        ))
        .alignment(ratatui::layout::Alignment::Right)
        .style(style.fg(if entry.enabled {
            theme::accent_color()
        } else {
            theme::subtle_color()
        }))
        .render(status_area, buf);
    }
}

fn render_details(manager: &ExtensionsOverlay, area: Rect, buf: &mut Buffer) {
    let Some(entry) = manager.selected_entry() else {
        return;
    };
    let mut lines = vec![
        Line::styled(
            entry.name.clone(),
            Style::default().add_modifier(Modifier::BOLD),
        ),
        Line::from(format!(
            "{} · {}{}",
            entry.scope.label(),
            entry.status,
            if entry.editable {
                ""
            } else {
                " · read-only body"
            }
        )),
        Line::from(entry.description.clone()),
        Line::default(),
    ];
    lines.extend(entry.details.iter().cloned().map(Line::from));
    Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .scroll((manager.scroll, 0))
        .render(area, buf);
}

#[cfg(test)]
mod tests;
