use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::state::CodebaseOverlay;

use super::super::{
    layout::pad_to_width,
    theme::{ACCENT, MODAL_BG, MUTED_TEXT, SUBTLE_TEXT, TEXT},
};
use super::shell::{
    DialogLayout, dialog_layout, justify_between, render_dialog_header, render_modal_frame,
    render_selectable_list, selected_row_style,
};

const CODEBASE_DIALOG_WIDTH: u16 = 72;
const CODEBASE_DIALOG_HEIGHT: u16 = 15;
const CODEBASE_VISIBLE_ROWS: u16 = 2;
const CODEBASE_HEADER_LABEL: &str = "Codebase";
const CODEBASE_HEADER_RUNES: &[char] = &['ᚲ', 'ᛟ', 'ᛞ', 'ᛖ'];
const CODEBASE_HIGHLIGHT_SYMBOL: &str = "→ ";

pub(super) fn render_codebase_overlay(codebase: &CodebaseOverlay, area: Rect, buf: &mut Buffer) {
    let layout = codebase_dialog_layout(area);
    render_modal_frame(layout.modal, buf);

    render_dialog_header(
        CODEBASE_HEADER_LABEL,
        CODEBASE_HEADER_RUNES,
        layout.header,
        buf,
    );

    render_selectable_list(
        setting_lines(
            codebase,
            row_width(layout.list.width, CODEBASE_HIGHLIGHT_SYMBOL),
        ),
        Some(codebase.selected),
        CODEBASE_HIGHLIGHT_SYMBOL,
        layout.list,
        Style::default().fg(TEXT).bg(MODAL_BG),
        selected_row_style(),
        buf,
    );

    render_status_lines(codebase, layout.input, buf);
    Paragraph::new(Span::styled(
        "↑/↓ choose · space toggle · esc back",
        Style::default().fg(SUBTLE_TEXT).bg(MODAL_BG),
    ))
    .render(layout.footer, buf);
}

fn codebase_dialog_layout(area: Rect) -> DialogLayout {
    let mut layout = dialog_layout(
        area,
        CODEBASE_DIALOG_WIDTH,
        CODEBASE_DIALOG_HEIGHT,
        CODEBASE_VISIBLE_ROWS,
    );
    layout.input = Rect::new(layout.input.x, layout.input.y, layout.input.width, 4);
    layout.list = Rect::new(
        layout.list.x,
        layout.input.bottom().saturating_add(1),
        layout.list.width,
        CODEBASE_VISIBLE_ROWS,
    );
    layout
}

fn setting_lines(codebase: &CodebaseOverlay, row_width: u16) -> Vec<Line<'static>> {
    vec![
        setting_line(
            "Codebase Mode",
            codebase.settings.enabled,
            row_width,
            codebase.settings.enabled,
        ),
        setting_line(
            "Auto-index current git repo",
            codebase.settings.auto_index,
            row_width,
            codebase.settings.enabled,
        ),
    ]
}

fn setting_line(label: &str, checked: bool, row_width: u16, active: bool) -> Line<'static> {
    let mark = if checked { "[x]" } else { "[ ]" };
    let value = if checked { "on" } else { "off" };
    let text = justify_between(&format!("{mark} {label}"), value, row_width);
    let style = if active {
        Style::default().fg(TEXT).bg(MODAL_BG)
    } else {
        Style::default().fg(MUTED_TEXT).bg(MODAL_BG)
    };
    Line::from(Span::styled(text, style))
}

fn render_status_lines(codebase: &CodebaseOverlay, area: Rect, buf: &mut Buffer) {
    let width = area.width;
    let sidecar = codebase.status.sidecar.to_string();
    let index = codebase.status.index.to_string();
    let lines = [
        status_line("Sidecar", &sidecar, width),
        status_line("Index", &index, width),
        status_line(
            "Project",
            codebase.status.project.as_deref().unwrap_or("-"),
            width,
        ),
        status_line(
            "Error",
            codebase.status.error.as_deref().unwrap_or("-"),
            width,
        ),
    ];

    for (offset, line) in lines.into_iter().enumerate() {
        let Ok(offset) = u16::try_from(offset) else {
            break;
        };
        Paragraph::new(line)
            .style(Style::default().bg(MODAL_BG))
            .render(
                Rect::new(area.x, area.y.saturating_add(offset), area.width, 1),
                buf,
            );
    }
}

fn status_line(label: &'static str, value: &str, row_width: u16) -> Line<'static> {
    let label = format!("{label}:");
    let label_width = usize::from(label.cell_width());
    let value_width = usize::from(row_width).saturating_sub(label_width + 1);
    let value = pad_to_width(
        value.to_string(),
        u16::try_from(value_width).unwrap_or(row_width),
    );
    Line::from(vec![
        Span::styled(
            label,
            Style::default()
                .fg(ACCENT)
                .bg(MODAL_BG)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(" ", Style::default().bg(MODAL_BG)),
        Span::styled(value, Style::default().fg(TEXT).bg(MODAL_BG)),
    ])
}

fn row_width(row_width: u16, highlight_symbol: &str) -> u16 {
    row_width.saturating_sub(highlight_symbol.cell_width())
}
