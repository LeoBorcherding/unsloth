use ratatui::text::Line;

pub const fn visual_height(lines: &[Line<'static>], _width: u16) -> usize {
    lines.len()
}

pub fn effective_offset(
    content_height: usize,
    viewport_height: u16,
    sticky_bottom: bool,
    scroll_from_bottom: Option<u16>,
    scroll_offset: u16,
) -> u16 {
    let bottom_offset = u16::try_from(content_height.saturating_sub(usize::from(viewport_height)))
        .unwrap_or(u16::MAX);
    if sticky_bottom {
        return bottom_offset;
    }

    if let Some(rows_from_bottom) = scroll_from_bottom {
        return bottom_offset.saturating_sub(rows_from_bottom);
    }

    scroll_offset.min(bottom_offset)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sticky_bottom_uses_bottom_offset() {
        assert_eq!(effective_offset(20, 5, true, None, 0), 15);
    }

    #[test]
    fn bottom_relative_scroll_moves_up_from_bottom() {
        assert_eq!(effective_offset(20, 5, false, Some(1), 0), 14);
    }
}
