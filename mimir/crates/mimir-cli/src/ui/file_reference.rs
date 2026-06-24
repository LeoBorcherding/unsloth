use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::file_reference::{MentionKind, MentionMatch, MentionPicker, MentionSearchMode};

use super::{
    inline_menu::inline_menu_block,
    layout::pad_to_width,
    theme::{ACCENT, SUBTLE_TEXT, TEXT},
};

const MENTION_MENU_MAX_ROWS: u16 = 8;
const MENTION_HIGHLIGHT_SYMBOL: &str = "→ ";
const MENTION_SCROLL_GUTTER_WIDTH: u16 = 2;

pub(super) fn render_mention_picker(
    picker: &MentionPicker,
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

    let menu_layout = mention_menu_layout(picker, available_rows);
    let row_count = menu_layout.row_count;
    let menu_area = Rect::new(
        prompt_area.x,
        prompt_area.y.saturating_sub(row_count),
        prompt_area.width,
        row_count,
    );
    let menu_block = inline_menu_block();
    let list_area = menu_block.inner(menu_area);
    menu_block.render(menu_area, buf);
    let content_width = list_area.width.saturating_sub(MENTION_SCROLL_GUTTER_WIDTH);

    let lines = mention_lines(
        picker,
        content_width.saturating_sub(MENTION_HIGHLIGHT_SYMBOL.cell_width()),
        menu_layout.match_rows,
    );
    for (index, line) in lines.into_iter().enumerate() {
        let y = list_area
            .y
            .saturating_add(u16::try_from(index).unwrap_or(u16::MAX));
        let content_bottom = if menu_layout.has_footer {
            list_area.bottom().saturating_sub(1)
        } else {
            list_area.bottom()
        };
        if y >= content_bottom {
            break;
        }
        Paragraph::new(line).render(Rect::new(list_area.x, y, content_width, 1), buf);
    }
    if menu_layout.has_footer {
        let footer_y = list_area.bottom().saturating_sub(1);
        Paragraph::new(footer_line(picker.mode(), content_width))
            .render(Rect::new(list_area.x, footer_y, content_width, 1), buf);
    }
    render_scroll_indicators(
        picker,
        Rect::new(
            list_area.x,
            list_area.y,
            list_area.width,
            menu_layout.match_rows,
        ),
        buf,
    );
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MentionMenuLayout {
    row_count: u16,
    match_rows: u16,
    has_footer: bool,
}

fn mention_menu_layout(picker: &MentionPicker, available_rows: u16) -> MentionMenuLayout {
    let capped_rows = available_rows.min(MENTION_MENU_MAX_ROWS);
    let has_footer = capped_rows >= 2;
    let available_match_rows = if has_footer {
        capped_rows.saturating_sub(1)
    } else {
        capped_rows
    };
    let matches = picker.mention_rows().len();
    let match_rows = u16::try_from(matches.max(1))
        .unwrap_or(u16::MAX)
        .min(available_match_rows);
    MentionMenuLayout {
        row_count: match_rows.saturating_add(u16::from(has_footer)),
        match_rows,
        has_footer,
    }
}

fn mention_lines(
    picker: &MentionPicker,
    row_width: u16,
    max_match_rows: u16,
) -> Vec<Line<'static>> {
    let matches = picker.mention_rows();
    if matches.is_empty() {
        let label = if picker.snapshot().walk_complete || picker.mode() == MentionSearchMode::Skills
        {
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
    let max_match_rows = usize::from(max_match_rows);
    let first_visible = picker
        .selected_index()
        .saturating_add(1)
        .saturating_sub(max_match_rows);
    for (index, mention_match) in matches
        .iter()
        .enumerate()
        .skip(first_visible)
        .take(max_match_rows)
    {
        lines.push(mention_line(
            mention_match,
            index == picker.selected_index(),
            row_width,
            picker.mode(),
        ));
    }

    lines
}

fn mention_line(
    mention_match: &MentionMatch,
    selected: bool,
    row_width: u16,
    mode: MentionSearchMode,
) -> Line<'static> {
    let mut spans = Vec::new();
    let marker = if selected {
        MENTION_HIGHLIGHT_SYMBOL
    } else {
        "  "
    };
    let marker_style = if selected {
        Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(SUBTLE_TEXT)
    };
    spans.push(Span::styled(marker, marker_style));

    let mut used_width = marker.cell_width();
    if mode != MentionSearchMode::Filesystem {
        let tag = mention_kind_label(mention_match.kind);
        used_width = used_width.saturating_add(tag.cell_width());
        spans.push(Span::styled(tag, kind_style(mention_match.kind, selected)));
        spans.push(Span::raw(" "));
        used_width = used_width.saturating_add(1);
    }

    let mut display = mention_match.display_name.clone();
    if mention_match.kind == MentionKind::Directory {
        display.push('/');
    }
    used_width = used_width.saturating_add(display.cell_width());
    let path_style = if selected {
        Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(TEXT)
    };
    spans.push(Span::styled(display, path_style));
    if mode != MentionSearchMode::Filesystem
        && let Some(description) = &mention_match.description
    {
        let separator = " - ";
        used_width = used_width.saturating_add(separator.cell_width());
        used_width = used_width.saturating_add(description.cell_width());
        spans.push(Span::styled(separator, Style::default().fg(SUBTLE_TEXT)));
        spans.push(Span::styled(
            description.clone(),
            Style::default().fg(SUBTLE_TEXT),
        ));
    }

    let padding = usize::from(row_width)
        .saturating_add(usize::from(MENTION_HIGHLIGHT_SYMBOL.cell_width()))
        .saturating_sub(usize::from(used_width));
    spans.push(Span::raw(" ".repeat(padding)));
    Line::from(spans)
}

fn mention_kind_label(kind: MentionKind) -> &'static str {
    match kind {
        MentionKind::Skill => "Skill",
        MentionKind::File => "File ",
        MentionKind::Directory => "Dir  ",
    }
}

fn kind_style(kind: MentionKind, selected: bool) -> Style {
    let style = match kind {
        MentionKind::Skill => Style::default().fg(SUBTLE_TEXT),
        MentionKind::File => Style::default().fg(super::theme::CYAN),
        MentionKind::Directory => Style::default().fg(TEXT),
    };
    if selected {
        style.add_modifier(Modifier::BOLD)
    } else {
        style
    }
}

fn footer_line(active: MentionSearchMode, row_width: u16) -> Line<'static> {
    let mut spans = Vec::new();
    for (index, (mode, label)) in [
        (MentionSearchMode::All, "All Results"),
        (MentionSearchMode::Filesystem, "Filesystem Only"),
        (MentionSearchMode::Skills, "Skills"),
    ]
    .into_iter()
    .enumerate()
    {
        if index > 0 {
            spans.push(Span::raw("  "));
        }
        let label = if mode == active {
            format!("[{label}]")
        } else {
            label.to_string()
        };
        let style = if mode == active {
            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(SUBTLE_TEXT)
        };
        spans.push(Span::styled(label, style));
    }

    let used_width = spans.iter().fold(0u16, |width, span| {
        width.saturating_add(span.content.cell_width())
    });
    if used_width < row_width {
        spans.push(Span::raw(" ".repeat(usize::from(row_width - used_width))));
    }
    Line::from(spans)
}

fn render_scroll_indicators(picker: &MentionPicker, area: Rect, buf: &mut Buffer) {
    if area.width == 0 || area.height == 0 {
        return;
    }

    let matches = picker.mention_rows().len();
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

    use cersei::RunReferenceKind;

    use crate::file_reference::{FileReferenceMatch, FileReferenceSnapshot};

    use super::*;

    #[test]
    fn picker_rows_reserve_footer_when_space_allows() {
        let mut picker = MentionPicker::default();
        picker.open_or_update(crate::state::ReferenceToken::new(0, 4, "sam".to_string()));
        picker.cycle_mode_next();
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

        let layout = mention_menu_layout(&picker, 8);
        let lines = mention_lines(&picker, 40, layout.match_rows);
        assert_eq!(layout.match_rows, 7);
        assert!(layout.has_footer);
        assert_eq!(lines.len(), 7);
        let text = lines
            .iter()
            .flat_map(|line| line.spans.iter())
            .map(|span| span.content.as_ref())
            .collect::<String>();

        assert!(text.contains("sample-0.txt"));
        assert!(!text.contains("sample-7.txt"));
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
        let mut picker = MentionPicker::default();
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

        let lines = mention_lines(&picker, 40, 7);
        let text = lines
            .iter()
            .flat_map(|line| line.spans.iter())
            .map(|span| span.content.as_ref())
            .collect::<String>();

        assert!(!text.contains("sample-0.txt"));
        assert!(text.contains("sample-8.txt"));
        assert!(lines[6].spans.iter().any(|span| {
            span.content.contains("sample-8.txt") && span.style.fg == Some(ACCENT)
        }));
    }

    #[test]
    fn scroll_indicators_show_available_directions() {
        let mut picker = MentionPicker::default();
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

        render_mention_picker(&picker, area, prompt_area, &mut buffer);

        let x = 29;
        let y = 2;
        assert_eq!(buffer[(x, y)].symbol(), "↑");
        assert_eq!(buffer[(x, y)].style().fg, Some(SUBTLE_TEXT));
        assert_eq!(buffer[(x, y + 1)].symbol(), "↓");
        assert_eq!(buffer[(x, y + 1)].style().fg, Some(ACCENT));
    }

    #[test]
    fn footer_marks_active_mode() {
        let line = footer_line(MentionSearchMode::Skills, 80);
        let text = line
            .spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect::<String>();

        assert!(text.contains("All Results"));
        assert!(text.contains("Filesystem Only"));
        assert!(text.contains("[Skills]"));
    }
}
