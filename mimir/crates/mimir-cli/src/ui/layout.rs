use ratatui::layout::Rect;
use unicode_width::UnicodeWidthStr;

pub(super) const PROMPT_GUTTER_WIDTH: u16 = 2;
pub(super) const PROMPT_HEIGHT: u16 = 3;

pub(super) fn centered_rect(area: Rect, width: u16, height: u16) -> Rect {
    let width = width.min(area.width.saturating_sub(2)).max(1);
    let height = height.min(area.height.saturating_sub(2)).max(1);
    Rect::new(
        area.x + area.width.saturating_sub(width) / 2,
        area.y + area.height.saturating_sub(height) / 2,
        width,
        height,
    )
}

pub(super) fn prompt_layout(area: Rect, line_count: usize) -> (u16, Rect) {
    let visible_height = line_count.max(1).min(usize::from(area.height)) as u16;
    let y = area.y + area.height.saturating_sub(visible_height) / 2;
    let marker_y = area.y + area.height.saturating_sub(1) / 2;
    let editor_area = Rect::new(
        area.x.saturating_add(PROMPT_GUTTER_WIDTH + 1),
        y,
        area.width.saturating_sub(PROMPT_GUTTER_WIDTH + 2),
        visible_height,
    );
    (marker_y, editor_area)
}

pub(super) fn effective_scroll_offset(
    content_height: usize,
    viewport_height: u16,
    sticky_bottom: bool,
    scroll_from_bottom: Option<u16>,
    scroll_offset: u16,
) -> u16 {
    let bottom_offset = content_height.saturating_sub(usize::from(viewport_height)) as u16;
    if sticky_bottom {
        return bottom_offset;
    }

    if let Some(rows_from_bottom) = scroll_from_bottom {
        return bottom_offset.saturating_sub(rows_from_bottom);
    }

    scroll_offset.min(bottom_offset)
}

pub(super) fn pad_to_width(mut value: String, width: u16) -> String {
    let width = usize::from(width);
    let current_width = UnicodeWidthStr::width(value.as_str());
    if current_width < width {
        value.push_str(&" ".repeat(width - current_width));
    }
    value
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sticky_bottom_uses_bottom_offset() {
        assert_eq!(effective_scroll_offset(20, 5, true, None, 0), 15);
    }

    #[test]
    fn bottom_relative_scroll_moves_up_from_bottom() {
        assert_eq!(effective_scroll_offset(20, 5, false, Some(1), 0), 14);
    }

    #[test]
    fn top_offset_scroll_clamps_to_bottom_offset() {
        assert_eq!(effective_scroll_offset(20, 5, false, None, u16::MAX), 15);
    }

    #[test]
    fn prompt_layout_centers_single_line() {
        let area = Rect::new(0, 10, 80, 3);

        let (marker_y, editor_area) = prompt_layout(area, 1);

        assert_eq!(marker_y, 11);
        assert_eq!(editor_area, Rect::new(3, 11, 76, 1));
    }

    #[test]
    fn prompt_layout_expands_multiline_within_bounds() {
        let area = Rect::new(4, 10, 80, 3);

        let (marker_y, editor_area) = prompt_layout(area, 3);

        assert_eq!(marker_y, 11);
        assert_eq!(editor_area, Rect::new(7, 10, 76, 3));
    }

    #[test]
    fn prompt_layout_reserves_left_gutter() {
        let area = Rect::new(7, 0, 20, 3);

        let (_, editor_area) = prompt_layout(area, 1);

        assert_eq!(editor_area.x, 10);
        assert_eq!(editor_area.width, 16);
    }
}
