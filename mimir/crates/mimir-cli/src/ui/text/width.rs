use ratatui::buffer::CellWidth;

/// Returns usable content width after reserving fixed columns.
pub const fn usable_content_width(total_width: u16, reserved_cols: u16) -> Option<usize> {
    let Some(width) = total_width.checked_sub(reserved_cols) else {
        return None;
    };
    if width == 0 {
        None
    } else {
        Some(width as usize)
    }
}

pub(in crate::ui) fn pad_to_width(mut value: String, width: u16) -> String {
    let width = usize::from(width);
    let current_width = usize::from(value.as_str().cell_width());
    if current_width < width {
        value.push_str(&" ".repeat(width - current_width));
    }
    value
}

pub(in crate::ui) fn truncate_to_width(text: &str, max_width: usize) -> String {
    let mut value = String::new();
    let mut current_width = 0usize;
    for character in text.chars() {
        let character_width = usize::from(character.to_string().cell_width());
        if current_width.saturating_add(character_width) > max_width {
            break;
        }
        value.push(character);
        current_width = current_width.saturating_add(character_width);
    }
    value
}

pub(in crate::ui) fn truncate_to_width_with_ellipsis(text: &str, max_width: usize) -> String {
    const ELLIPSIS: &str = "...";
    let text_width = usize::from(text.cell_width());
    if text_width <= max_width {
        return text.to_string();
    }
    if max_width <= ELLIPSIS.len() {
        return ".".repeat(max_width);
    }

    let mut output = truncate_to_width(text, max_width - ELLIPSIS.len());
    output.push_str(ELLIPSIS);
    output
}

pub(in crate::ui) fn pad_or_truncate_to_width(text: &str, target_width: usize) -> String {
    let mut value = truncate_to_width(text, target_width);
    let current_width = usize::from(value.as_str().cell_width());
    if current_width < target_width {
        value.push_str(&" ".repeat(target_width - current_width));
    }
    value
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn returns_none_when_reserved_width_exhausts_area() {
        assert_eq!(usable_content_width(2, 2), None);
        assert_eq!(usable_content_width(2, 3), None);
        assert_eq!(usable_content_width(5, 2), Some(3));
    }

    #[test]
    fn pads_and_truncates_to_cell_width() {
        assert_eq!(pad_to_width("ab".to_string(), 4), "ab  ");
        assert_eq!(truncate_to_width("abcdef", 3), "abc");
        assert_eq!(pad_or_truncate_to_width("abcdef", 3), "abc");
        assert_eq!(pad_or_truncate_to_width("ab", 4), "ab  ");
        assert_eq!(
            truncate_to_width_with_ellipsis("make this fit", 8),
            "make ..."
        );
    }
}
