pub(crate) const fn previous(selected: usize, len: usize) -> usize {
    if len == 0 {
        0
    } else if selected == 0 {
        len - 1
    } else {
        selected - 1
    }
}

pub(crate) const fn next(selected: usize, len: usize) -> usize {
    if len == 0 { 0 } else { (selected + 1) % len }
}

pub(crate) const fn clamp(selected: usize, len: usize) -> usize {
    let max = len.saturating_sub(1);
    if selected > max { max } else { selected }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wraps_previous_and_next_choice() {
        assert_eq!(previous(0, 3), 2);
        assert_eq!(next(2, 3), 0);
    }

    fn empty_choices_stay_at_zero() {
        assert_eq!(previous(3, 0), 0);
        assert_eq!(next(3, 0), 0);
        assert_eq!(clamp(3, 0), 0);
    }

    #[test]
    fn choice_index_boundaries() {
        let cases: [(&str, fn()); 2] = [
            (
                "wraps_previous_and_next_choice",
                wraps_previous_and_next_choice,
            ),
            ("empty_choices_stay_at_zero", empty_choices_stay_at_zero),
        ];
        for (label, run) in cases {
            assert!(
                std::panic::catch_unwind(run).is_ok(),
                "choice-index-boundaries case `{label}` failed"
            );
        }
    }
}
