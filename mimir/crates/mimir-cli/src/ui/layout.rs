use ratatui::{
    buffer::CellWidth,
    layout::{Constraint, Flex, Layout, Rect},
};

pub(super) const PROMPT_HEIGHT: u16 = 3;
pub(super) const STATUS_HEIGHT: u16 = 1;

pub(super) fn centered_rect(area: Rect, width: u16, height: u16) -> Rect {
    let width = width.min(area.width.saturating_sub(2)).max(1);
    let height = height.min(area.height.saturating_sub(2)).max(1);
    let [centered_vertical] = Layout::vertical([Constraint::Length(height)])
        .flex(Flex::Center)
        .areas(area);
    let [centered] = Layout::horizontal([Constraint::Length(width)])
        .flex(Flex::Center)
        .areas(centered_vertical);
    centered
}

pub(super) fn prompt_layout_with_gutter(
    area: Rect,
    line_count: usize,
    gutter_width: u16,
) -> (u16, Rect) {
    let bounded_height = line_count.max(1).min(usize::from(area.height));
    let visible_height = u16::try_from(bounded_height).unwrap_or(area.height);
    let y = area.y + area.height.saturating_sub(visible_height) / 2;
    let marker_y = area.y + area.height.saturating_sub(1) / 2;
    let editor_area = Rect::new(
        area.x.saturating_add(gutter_width),
        y,
        area.width.saturating_sub(gutter_width),
        visible_height,
    );
    (marker_y, editor_area)
}

pub(super) const fn inset_x(area: Rect, padding: u16) -> Rect {
    Rect::new(
        area.x.saturating_add(padding),
        area.y,
        area.width.saturating_sub(padding.saturating_mul(2)),
        area.height,
    )
}

pub(super) fn pad_to_width(mut value: String, width: u16) -> String {
    let width = usize::from(width);
    let current_width = usize::from(value.as_str().cell_width());
    if current_width < width {
        value.push_str(&" ".repeat(width - current_width));
    }
    value
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_layout_centers_single_line() {
        let area = Rect::new(0, 10, 80, PROMPT_HEIGHT);

        let (marker_y, editor_area) = prompt_layout_with_gutter(area, 1, 2);

        assert_eq!(marker_y, 11);
        assert_eq!(editor_area, Rect::new(2, 11, 78, 1));
    }

    #[test]
    fn prompt_layout_expands_multiline_within_bounds() {
        let area = Rect::new(4, 10, 80, PROMPT_HEIGHT);

        let (marker_y, editor_area) = prompt_layout_with_gutter(area, 3, 2);

        assert_eq!(marker_y, 11);
        assert_eq!(editor_area, Rect::new(6, 10, 78, 3));
    }

    #[test]
    fn prompt_layout_reserves_left_gutter() {
        let area = Rect::new(7, 0, 20, PROMPT_HEIGHT);

        let (_, editor_area) = prompt_layout_with_gutter(area, 1, 2);

        assert_eq!(editor_area.x, 9);
        assert_eq!(editor_area.width, 18);
    }

    #[test]
    fn inset_x_reserves_horizontal_padding() {
        assert_eq!(inset_x(Rect::new(2, 3, 20, 4), 1), Rect::new(3, 3, 18, 4));
        assert_eq!(inset_x(Rect::new(2, 3, 1, 4), 1), Rect::new(3, 3, 0, 4));
    }
}
