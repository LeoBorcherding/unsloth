/// The first visible row of a scrolled list, remembered by that row's identity so the position
/// survives filtering, reloads and resizes. A lost identity starts the list at its first row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ListTop<K>(Option<K>);

impl<K> Default for ListTop<K> {
    fn default() -> Self {
        Self(None)
    }
}

impl<K: PartialEq + Clone> ListTop<K> {
    /// Index of the first row of a `rows`-high window over `keys` that keeps `selected` visible,
    /// moving the remembered top only as far as needed.
    pub(crate) fn start<'a>(
        &self,
        keys: impl Iterator<Item = &'a K>,
        selected: usize,
        rows: usize,
    ) -> usize
    where
        K: 'a,
    {
        let rows = rows.max(1);
        let (mut len, mut anchor) = (0_usize, None);
        for key in keys {
            if Some(key) == self.0.as_ref() {
                anchor = Some(len);
            }
            len += 1;
        }
        let top = anchor.unwrap_or(0).min(len.saturating_sub(rows));
        if selected < top {
            selected
        } else if selected >= top + rows {
            selected + 1 - rows
        } else {
            top
        }
    }

    /// The remembered top after revealing `selected`; a window with no rows reveals nothing.
    pub(crate) fn revealed<'a>(
        &self,
        keys: impl Iterator<Item = &'a K> + Clone,
        selected: usize,
        rows: usize,
    ) -> Self
    where
        K: 'a,
    {
        if rows == 0 {
            return self.clone();
        }
        let start = self.start(keys.clone(), selected, rows);
        Self(keys.into_iter().nth(start).cloned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEYS: [&str; 10] = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"];

    fn top(key: &str) -> ListTop<&'static str> {
        ListTop::default().revealed(KEYS.iter(), KEYS.iter().position(|k| *k == key).unwrap(), 1)
    }

    #[test]
    fn selection_inside_the_window_keeps_the_remembered_top() {
        assert_eq!(top("d").start(KEYS.iter(), 5, 4), 3);
    }

    #[test]
    fn selection_outside_the_window_moves_it_the_minimum() {
        assert_eq!(top("d").start(KEYS.iter(), 1, 4), 1);
        assert_eq!(top("d").start(KEYS.iter(), 9, 4), 6);
    }

    #[test]
    fn a_lost_or_unset_top_starts_at_the_first_row() {
        assert_eq!(ListTop::<&str>::default().start(KEYS.iter(), 2, 4), 0);
        assert_eq!(top("d").start(["x", "y", "z"].iter(), 1, 4), 0);
    }

    #[test]
    fn the_window_never_leaves_blank_rows_after_a_taller_terminal() {
        assert_eq!(top("h").start(KEYS.iter(), 9, 8), 2);
    }

    #[test]
    fn revealing_remembers_the_row_identity_not_the_index() {
        let revealed = ListTop::default().revealed(KEYS.iter(), 7, 3);
        assert_eq!(revealed.start(["x", "f", "g", "h", "i"].iter(), 2, 3), 1);
    }
}
