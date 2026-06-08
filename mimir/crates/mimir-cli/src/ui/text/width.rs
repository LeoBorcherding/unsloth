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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn returns_none_when_reserved_width_exhausts_area() {
        assert_eq!(usable_content_width(2, 2), None);
        assert_eq!(usable_content_width(2, 3), None);
        assert_eq!(usable_content_width(5, 2), Some(3));
    }
}
