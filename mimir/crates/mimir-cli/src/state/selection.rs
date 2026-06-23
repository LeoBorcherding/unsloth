use ratatui::{
    buffer::Buffer,
    layout::{Position, Rect},
    style::Modifier,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SelectionPoint {
    pub(crate) column: u16,
    pub(crate) row: u16,
}

impl SelectionPoint {
    pub(crate) const fn new(column: u16, row: u16) -> Self {
        Self { column, row }
    }
}

impl From<SelectionPoint> for Position {
    fn from(point: SelectionPoint) -> Self {
        Self {
            x: point.column,
            y: point.row,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SelectionSnapshot {
    area: Rect,
    rows: Vec<Vec<String>>,
}

impl SelectionSnapshot {
    pub(crate) fn from_buffer(buffer: &Buffer, area: Rect) -> Self {
        let rows = (area.top()..area.bottom())
            .map(|row| {
                (area.left()..area.right())
                    .map(|column| buffer[(column, row)].symbol().to_string())
                    .collect()
            })
            .collect();
        Self { area, rows }
    }

    pub(crate) const fn area(&self) -> Rect {
        self.area
    }

    pub(crate) fn selected_text(
        &self,
        anchor: SelectionPoint,
        focus: SelectionPoint,
    ) -> Option<String> {
        let (start, end) = self.normalized_points(anchor, focus)?;
        let mut lines = Vec::new();
        for row in start.row..=end.row {
            let start_column = if row == start.row {
                start.column
            } else {
                self.area.left()
            };
            let end_column = if row == end.row {
                end.column
            } else {
                self.area.right().saturating_sub(1)
            };
            let line = self.row_slice(row, start_column, end_column);
            lines.push(line.trim_end().to_string());
        }

        while lines.last().is_some_and(String::is_empty) {
            lines.pop();
        }

        let text = lines.join("\n");
        (!text.is_empty()).then_some(text)
    }

    pub(crate) fn highlight(
        &self,
        buffer: &mut Buffer,
        anchor: SelectionPoint,
        focus: SelectionPoint,
    ) {
        let Some((start, end)) = self.normalized_points(anchor, focus) else {
            return;
        };
        for row in start.row..=end.row {
            let start_column = if row == start.row {
                start.column
            } else {
                self.area.left()
            };
            let end_column = if row == end.row {
                end.column
            } else {
                self.area.right().saturating_sub(1)
            };
            for column in start_column..=end_column {
                let cell = &mut buffer[(column, row)];
                cell.set_style(cell.style().add_modifier(Modifier::REVERSED));
            }
        }
    }

    fn normalized_points(
        &self,
        anchor: SelectionPoint,
        focus: SelectionPoint,
    ) -> Option<(SelectionPoint, SelectionPoint)> {
        if self.area.is_empty() {
            return None;
        }

        let anchor = self.clamp_point(anchor);
        let focus = self.clamp_point(focus);
        if (anchor.row, anchor.column) <= (focus.row, focus.column) {
            Some((anchor, focus))
        } else {
            Some((focus, anchor))
        }
    }

    fn clamp_point(&self, point: SelectionPoint) -> SelectionPoint {
        let column = point.column.clamp(
            self.area.left(),
            self.area.right().saturating_sub(1).max(self.area.left()),
        );
        let row = point.row.clamp(
            self.area.top(),
            self.area.bottom().saturating_sub(1).max(self.area.top()),
        );
        SelectionPoint { column, row }
    }

    fn row_slice(&self, row: u16, start_column: u16, end_column: u16) -> String {
        let row_index = usize::from(row.saturating_sub(self.area.top()));
        let Some(cells) = self.rows.get(row_index) else {
            return String::new();
        };
        let start = usize::from(start_column.saturating_sub(self.area.left()));
        let end = usize::from(end_column.saturating_sub(self.area.left()));
        cells
            .iter()
            .skip(start)
            .take(end.saturating_sub(start).saturating_add(1))
            .map(String::as_str)
            .collect()
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct TextSelection {
    anchor: Option<SelectionPoint>,
    focus: Option<SelectionPoint>,
    snapshot: Option<SelectionSnapshot>,
    dragged: bool,
}

impl TextSelection {
    pub(crate) fn set_snapshot(&mut self, snapshot: SelectionSnapshot) {
        self.snapshot = Some(snapshot);
    }

    pub(crate) fn begin(&mut self, point: SelectionPoint) {
        self.anchor = Some(point);
        self.focus = Some(point);
        self.dragged = false;
    }

    pub(crate) fn drag_to(&mut self, point: SelectionPoint) {
        if self.anchor.is_none() {
            self.begin(point);
            return;
        }
        self.focus = Some(point);
        self.dragged = true;
    }

    pub(crate) fn finish_at(&mut self, point: SelectionPoint) -> Option<String> {
        self.focus = Some(point);
        let text = self.dragged.then(|| self.selected_text()).flatten();
        self.clear();
        text
    }

    pub(crate) fn clear(&mut self) -> bool {
        let had_selection = self.anchor.is_some() || self.focus.is_some();
        self.anchor = None;
        self.focus = None;
        self.dragged = false;
        had_selection
    }

    pub(crate) const fn is_active(&self) -> bool {
        self.anchor.is_some()
    }

    pub(crate) fn selected_text(&self) -> Option<String> {
        let snapshot = self.snapshot.as_ref()?;
        snapshot.selected_text(self.anchor?, self.focus?)
    }

    pub(crate) fn highlight(&self, buffer: &mut Buffer) {
        let Some(snapshot) = self.snapshot.as_ref() else {
            return;
        };
        let (Some(anchor), Some(focus)) = (self.anchor, self.focus) else {
            return;
        };
        if self.dragged {
            snapshot.highlight(buffer, anchor, focus);
        }
    }

    pub(crate) fn snapshot_area(&self) -> Option<Rect> {
        self.snapshot.as_ref().map(SelectionSnapshot::area)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::buffer::Buffer;
    use ratatui::layout::Rect;
    use ratatui::style::Style;

    #[test]
    fn selected_text_extracts_multiline_visible_cells() {
        let area = Rect::new(0, 0, 8, 3);
        let mut buffer = Buffer::empty(area);
        buffer.set_string(0, 0, "first   ", Style::default());
        buffer.set_string(0, 1, "second  ", Style::default());
        buffer.set_string(0, 2, "third   ", Style::default());
        let snapshot = SelectionSnapshot::from_buffer(&buffer, area);

        let text = snapshot.selected_text(SelectionPoint::new(2, 0), SelectionPoint::new(3, 1));

        assert_eq!(text.as_deref(), Some("rst\nseco"));
    }

    #[test]
    fn selected_text_supports_reverse_drag() {
        let area = Rect::new(0, 0, 6, 1);
        let mut buffer = Buffer::empty(area);
        buffer.set_string(0, 0, "abcdef", Style::default());
        let snapshot = SelectionSnapshot::from_buffer(&buffer, area);

        let text = snapshot.selected_text(SelectionPoint::new(4, 0), SelectionPoint::new(1, 0));

        assert_eq!(text.as_deref(), Some("bcde"));
    }

    #[test]
    fn text_selection_does_not_copy_plain_clicks() {
        let area = Rect::new(0, 0, 5, 1);
        let mut buffer = Buffer::empty(area);
        buffer.set_string(0, 0, "hello", Style::default());
        let mut selection = TextSelection::default();
        selection.set_snapshot(SelectionSnapshot::from_buffer(&buffer, area));
        selection.begin(SelectionPoint::new(1, 0));

        let text = selection.finish_at(SelectionPoint::new(1, 0));

        assert_eq!(text, None);
        assert!(!selection.is_active());
    }

    #[test]
    fn text_selection_clears_after_finishing_drag() {
        let area = Rect::new(0, 0, 5, 1);
        let mut buffer = Buffer::empty(area);
        buffer.set_string(0, 0, "hello", Style::default());
        let mut selection = TextSelection::default();
        selection.set_snapshot(SelectionSnapshot::from_buffer(&buffer, area));
        selection.begin(SelectionPoint::new(0, 0));
        selection.drag_to(SelectionPoint::new(3, 0));

        let text = selection.finish_at(SelectionPoint::new(3, 0));

        assert_eq!(text.as_deref(), Some("hell"));
        assert!(!selection.is_active());
    }
}
