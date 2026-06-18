use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::state::GraphOverlay;

use super::super::{
    layout::pad_to_width,
    theme::{ACCENT, MODAL_BG, MUTED_TEXT, SUBTLE_TEXT, TEXT},
};
use super::shell::{
    DialogLayout, dialog_layout, justify_between, render_dialog_header, render_modal_frame,
    render_selectable_list, selected_row_style,
};

const GRAPH_DIALOG_WIDTH: u16 = 72;
const GRAPH_DIALOG_HEIGHT: u16 = 15;
const GRAPH_VISIBLE_ROWS: u16 = 2;
const GRAPH_HEADER_LABEL: &str = "Graph";
const GRAPH_HEADER_RUNES: &[char] = &['ᚷ', 'ᚱ', 'ᚨ', 'ᛈ'];
const GRAPH_HIGHLIGHT_SYMBOL: &str = "→ ";

pub(super) fn render_graph_overlay(graph: &GraphOverlay, area: Rect, buf: &mut Buffer) {
    let layout = graph_dialog_layout(area);
    render_modal_frame(layout.modal, buf);

    render_dialog_header(GRAPH_HEADER_LABEL, GRAPH_HEADER_RUNES, layout.header, buf);

    render_selectable_list(
        setting_lines(graph, row_width(layout.list.width, GRAPH_HIGHLIGHT_SYMBOL)),
        Some(graph.selected),
        GRAPH_HIGHLIGHT_SYMBOL,
        layout.list,
        Style::default().fg(TEXT).bg(MODAL_BG),
        selected_row_style(),
        buf,
    );

    render_status_lines(graph, layout.input, buf);
    Paragraph::new(Span::styled(
        "↑/↓ choose · space toggle · esc back",
        Style::default().fg(SUBTLE_TEXT).bg(MODAL_BG),
    ))
    .render(layout.footer, buf);
}

fn graph_dialog_layout(area: Rect) -> DialogLayout {
    let mut layout = dialog_layout(
        area,
        GRAPH_DIALOG_WIDTH,
        GRAPH_DIALOG_HEIGHT,
        GRAPH_VISIBLE_ROWS,
    );
    layout.input = Rect::new(layout.input.x, layout.input.y, layout.input.width, 4);
    layout.list = Rect::new(
        layout.list.x,
        layout.input.bottom().saturating_add(1),
        layout.list.width,
        GRAPH_VISIBLE_ROWS,
    );
    layout
}

fn setting_lines(graph: &GraphOverlay, row_width: u16) -> Vec<Line<'static>> {
    let graph_enabled = graph.profile.is_graph();
    vec![
        setting_line("Graph Mode", graph_enabled, row_width, graph_enabled),
        setting_line(
            "Auto-index current git repo",
            graph.settings.auto_index,
            row_width,
            graph_enabled,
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

fn render_status_lines(graph: &GraphOverlay, area: Rect, buf: &mut Buffer) {
    let width = area.width;
    let sidecar = graph.status.sidecar.to_string();
    let index = graph.status.index.to_string();
    let lines = [
        status_line("Sidecar", &sidecar, width),
        status_line("Index", &index, width),
        status_line(
            "Project",
            graph.status.project.as_deref().unwrap_or("-"),
            width,
        ),
        status_line("Error", graph.status.error.as_deref().unwrap_or("-"), width),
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
