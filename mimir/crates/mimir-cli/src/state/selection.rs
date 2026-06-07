pub const fn previous_index(selected: usize, len: usize) -> usize {
    if len == 0 {
        0
    } else if selected == 0 {
        len - 1
    } else {
        selected - 1
    }
}

pub const fn next_index(selected: usize, len: usize) -> usize {
    if len == 0 { 0 } else { (selected + 1) % len }
}

pub const fn clamp_index(selected: usize, len: usize) -> usize {
    let max = len.saturating_sub(1);
    if selected > max { max } else { selected }
}

pub const fn visible_start(selected: usize, visible_rows: usize) -> usize {
    selected.saturating_sub(visible_rows.saturating_sub(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wraps_previous_and_next_selection() {
        assert_eq!(previous_index(0, 3), 2);
        assert_eq!(next_index(2, 3), 0);
    }

    #[test]
    fn empty_selection_stays_at_zero() {
        assert_eq!(previous_index(3, 0), 0);
        assert_eq!(next_index(3, 0), 0);
        assert_eq!(clamp_index(3, 0), 0);
    }
}
