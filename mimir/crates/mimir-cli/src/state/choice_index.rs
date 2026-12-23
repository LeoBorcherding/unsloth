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
