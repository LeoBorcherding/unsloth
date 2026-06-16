use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use cersei::RunReferenceKind;

use crate::file_reference::{FileReferenceMatch, FileReferencePicker};

use super::{
    inline_menu::inline_menu_block,
    layout::pad_to_width,
    theme::{ACCENT, SUBTLE_TEXT, TEXT},
};

const FILE_REFERENCE_MENU_MAX_ROWS: u16 = 8;
const FILE_REFERENCE_HIGHLIGHT_SYMBOL: &str = "→ ";
const FILE_REFERENCE_SCROLL_GUTTER_WIDTH: u16 = 2;

pub(super) fn render_file_reference_picker(
    picker: &FileReferencePicker,
    area: Rect,
    prompt_area: Rect,
    buf: &mut Buffer,
) {
    if !picker.is_active() {
        return;
    }

    let available_rows = prompt_area.y.saturating_sub(area.y);
    if available_rows == 0 {
        return;
    }

    let row_count = file_reference_menu_rows(picker, available_rows);
    let menu_area = Rect::new(
        prompt_area.x,
        prompt_area.y.saturating_sub(row_count),
        prompt_area.width,
        row_count,
    );
    let menu_block = inline_menu_block();
    let list_area = menu_block.inner(menu_area);
    menu_block.render(menu_area, buf);
    let content_width = list_area
        .width
        .saturating_sub(FILE_REFERENCE_SCROLL_GUTTER_WIDTH);

    let lines = file_reference_lines(
        picker,
        content_width.saturating_sub(FILE_REFERENCE_HIGHLIGHT_SYMBOL.cell_width()),
    );
    for (index, line) in lines.into_iter().enumerate() {
        let y = list_area
            .y
            .saturating_add(u16::try_from(index).unwrap_or(u16::MAX));
        if y >= list_area.bottom() {
            break;
        }
        Paragraph::new(line).render(Rect::new(list_area.x, y, content_width, 1), buf);
    }
    render_scroll_indicators(picker, list_area, buf);
}

fn file_reference_menu_rows(picker: &FileReferencePicker, available_rows: u16) -> u16 {
    let matches = picker.snapshot().matches.len();
    let rows = matches.max(1);
    u16::try_from(rows)
        .unwrap_or(u16::MAX)
        .min(FILE_REFERENCE_MENU_MAX_ROWS)
        .min(available_rows)
}

fn file_reference_lines(picker: &FileReferencePicker, row_width: u16) -> Vec<Line<'static>> {
    let matches = &picker.snapshot().matches;
    if matches.is_empty() {
        let label = if picker.snapshot().walk_complete {
            "no matches"
        } else {
            "loading..."
        };
        return vec![Line::from(Span::styled(
            pad_to_width(label.to_string(), row_width),
            Style::default().fg(SUBTLE_TEXT),
        ))];
    }

    let mut lines = Vec::new();
    let max_match_rows = usize::from(FILE_REFERENCE_MENU_MAX_ROWS);
    let first_visible = picker
        .selected_index()
        .saturating_add(1)
        .saturating_sub(max_match_rows);
    for (index, file_match) in matches
        .iter()
        .enumerate()
        .skip(first_visible)
        .take(max_match_rows)
    {
        lines.push(file_reference_line(
            file_match,
            index == picker.selected_index(),
            row_width,
        ));
    }

    lines
}

fn file_reference_line(
    file_match: &FileReferenceMatch,
    selected: bool,
    row_width: u16,
) -> Line<'static> {
    let mut spans = Vec::new();
    let marker = if selected {
        FILE_REFERENCE_HIGHLIGHT_SYMBOL
    } else {
        "  "
    };
    let marker_style = if selected {
        Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(SUBTLE_TEXT)
    };
    spans.push(Span::styled(marker, marker_style));

    let mut path = file_match.display_path();
    if matches!(file_match.kind, RunReferenceKind::Directory) {
        path.push('/');
    }
    let mut used_width = marker.cell_width();
    used_width = used_width.saturating_add(path.cell_width());
    let path_style = if selected {
        Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(TEXT)
    };
    spans.push(Span::styled(path, path_style));

    let padding = usize::from(row_width)
        .saturating_add(usize::from(FILE_REFERENCE_HIGHLIGHT_SYMBOL.cell_width()))
        .saturating_sub(usize::from(used_width));
    spans.push(Span::raw(" ".repeat(padding)));
    Line::from(spans)
}

fn render_scroll_indicators(picker: &FileReferencePicker, area: Rect, buf: &mut Buffer) {
    if area.width == 0 || area.height == 0 {
        return;
    }

    let matches = picker.snapshot().matches.len();
    let up_active = picker.selected_index() > 0;
    let down_active = picker.selected_index().saturating_add(1) < matches;
    let x = area.right().saturating_sub(1);
    let up_y = area.y;
    let down_y = area.y.saturating_add(1);

    buf[(x, up_y)]
        .set_symbol("↑")
        .set_style(scroll_indicator_style(up_active));
    if down_y < area.bottom() {
        buf[(x, down_y)]
            .set_symbol("↓")
            .set_style(scroll_indicator_style(down_active));
    }
}

fn scroll_indicator_style(active: bool) -> Style {
    if active {
        Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(SUBTLE_TEXT)
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use crate::file_reference::FileReferenceSnapshot;

    use super::*;

    #[test]
    fn picker_rows_use_chatgpt_visible_cap_without_footer() {
        let mut picker = FileReferencePicker::default();
        picker.open_or_update(crate::state::ReferenceToken::new(0, 4, "sam".to_string()));
        picker.update_snapshot(FileReferenceSnapshot {
            query: "sam".to_string(),
            matches: (0..10)
                .map(|index| FileReferenceMatch {
                    score: 10,
                    path: PathBuf::from(format!("sample-{index}.txt")),
                    kind: RunReferenceKind::File,
                    root: PathBuf::from("."),
                    indices: vec![0, 1, 2],
                })
                .collect(),
            total_match_count: 10,
            scanned_file_count: 10,
            walk_complete: true,
            directory: false,
        });

        let lines = file_reference_lines(&picker, 40);
        assert_eq!(lines.len(), 8);
        let text = lines
            .iter()
            .flat_map(|line| line.spans.iter())
            .map(|span| span.content.as_ref())
            .collect::<String>();

        assert!(text.contains("sample-0.txt"));
        assert!(!text.contains("sample-8.txt"));
        assert!(!text.contains("files more"));
        assert!(lines[0].spans.iter().any(|span| {
            span.content.contains("sample-0.txt") && span.style.fg == Some(ACCENT)
        }));
        assert!(
            lines[1].spans.iter().any(|span| {
                span.content.contains("sample-1.txt") && span.style.fg == Some(TEXT)
            })
        );
    }

    #[test]
    fn picker_rows_scroll_to_selected_match() {
        let mut picker = FileReferencePicker::default();
        picker.open_or_update(crate::state::ReferenceToken::new(0, 1, String::new()));
        picker.update_snapshot(FileReferenceSnapshot {
            query: String::new(),
            matches: (0..10)
                .map(|index| FileReferenceMatch {
                    score: 10,
                    path: PathBuf::from(format!("sample-{index}.txt")),
                    kind: RunReferenceKind::File,
                    root: PathBuf::from("."),
                    indices: vec![0, 1, 2],
                })
                .collect(),
            total_match_count: 10,
            scanned_file_count: 10,
            walk_complete: true,
            directory: true,
        });
        for _ in 0..8 {
            picker.select_next();
        }

        let lines = file_reference_lines(&picker, 40);
        let text = lines
            .iter()
            .flat_map(|line| line.spans.iter())
            .map(|span| span.content.as_ref())
            .collect::<String>();

        assert!(!text.contains("sample-0.txt"));
        assert!(text.contains("sample-8.txt"));
        assert!(lines[7].spans.iter().any(|span| {
            span.content.contains("sample-8.txt") && span.style.fg == Some(ACCENT)
        }));
    }

    #[test]
    fn scroll_indicators_show_available_directions() {
        let mut picker = FileReferencePicker::default();
        picker.open_or_update(crate::state::ReferenceToken::new(0, 1, String::new()));
        picker.update_snapshot(FileReferenceSnapshot {
            query: String::new(),
            matches: (0..10)
                .map(|index| FileReferenceMatch {
                    score: 10,
                    path: PathBuf::from(format!("sample-{index}.txt")),
                    kind: RunReferenceKind::File,
                    root: PathBuf::from("."),
                    indices: vec![0, 1, 2],
                })
                .collect(),
            total_match_count: 10,
            scanned_file_count: 10,
            walk_complete: true,
            directory: true,
        });
        let area = Rect::new(0, 0, 30, 12);
        let prompt_area = Rect::new(0, 10, 30, 2);
        let mut buffer = Buffer::empty(area);

        render_file_reference_picker(&picker, area, prompt_area, &mut buffer);

        let x = 29;
        let y = 2;
        assert_eq!(buffer[(x, y)].symbol(), "↑");
        assert_eq!(buffer[(x, y)].style().fg, Some(SUBTLE_TEXT));
        assert_eq!(buffer[(x, y + 1)].symbol(), "↓");
        assert_eq!(buffer[(x, y + 1)].style().fg, Some(ACCENT));
    }
}
