use pulldown_cmark::Alignment;
use ratatui::buffer::CellWidth;
use ratatui::style::Style;
use ratatui::text::{Line, Span};

use crate::ui::{text::wrap, theme};

const CELL_PADDING: usize = 2;
const TOKEN_DELIMITERS: &[char] = &[' ', '\t', '\n', '/', '.', '-'];

#[derive(Clone, Debug, Default)]
pub(super) struct Cell {
    pub(super) spans: Vec<Span<'static>>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct Row {
    pub(super) cells: Vec<Cell>,
}

#[derive(Clone, Debug)]
pub(super) struct Table {
    pub(super) alignments: Vec<Alignment>,
    pub(super) header: Row,
    pub(super) rows: Vec<Row>,
}

#[derive(Debug)]
pub(super) struct TableBuilder {
    alignments: Vec<Alignment>,
    header: Row,
    rows: Vec<Row>,
    current_row: Option<Row>,
    in_header: bool,
}

impl TableBuilder {
    pub(super) fn new(alignments: Vec<Alignment>) -> Self {
        Self {
            alignments,
            header: Row::default(),
            rows: Vec::new(),
            current_row: None,
            in_header: false,
        }
    }

    pub(super) fn start_header(&mut self) {
        self.in_header = true;
    }

    pub(super) fn finish_header(&mut self) {
        self.finish_row();
        self.in_header = false;
    }

    pub(super) fn start_row(&mut self) {
        self.current_row = Some(Row::default());
    }

    pub(super) fn finish_row(&mut self) {
        let Some(row) = self.current_row.take() else {
            return;
        };
        if self.in_header {
            self.header = row;
        } else {
            self.rows.push(row);
        }
    }

    pub(super) fn push_cell(&mut self, spans: Vec<Span<'static>>) {
        self.current_row
            .get_or_insert_with(Row::default)
            .cells
            .push(Cell { spans });
    }

    pub(super) fn finish(mut self) -> Table {
        if let Some(row) = self.current_row.take() {
            if self.in_header {
                self.header = row;
            } else {
                self.rows.push(row);
            }
        }

        Table {
            alignments: self.alignments,
            header: self.header,
            rows: self.rows,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ColumnSize {
    min: usize,
    ideal: usize,
}

pub(super) fn render(table: &Table, width: u16) -> Vec<Line<'static>> {
    let column_count = column_count(table);
    if column_count == 0 {
        return Vec::new();
    }

    let mut all_rows = Vec::with_capacity(table.rows.len().saturating_add(1));
    all_rows.push(table.header.clone());
    all_rows.extend(table.rows.iter().cloned());

    let sizes = measure_column_sizes(&all_rows, column_count);
    let borders = column_count.saturating_add(1);
    let available_content_width = usize::from(width.max(1))
        .saturating_sub(borders)
        .saturating_sub(CELL_PADDING.saturating_mul(column_count))
        .max(column_count);
    let content_widths = allocate_content_widths(&sizes, available_content_width);
    let border_widths = content_widths
        .iter()
        .map(|width| width.saturating_add(CELL_PADDING))
        .collect::<Vec<_>>();

    let mut lines = Vec::new();
    lines.push(render_border(&border_widths, '╭', '┬', '╮'));
    lines.extend(render_row(
        &table.header,
        column_count,
        &content_widths,
        &table.alignments,
        theme::table_header_style(),
    ));
    lines.push(render_border(&border_widths, '├', '┼', '┤'));
    for row in &table.rows {
        lines.extend(render_row(
            row,
            column_count,
            &content_widths,
            &table.alignments,
            theme::table_cell_style(),
        ));
    }
    lines.push(render_border(&border_widths, '╰', '┴', '╯'));
    lines
}

fn column_count(table: &Table) -> usize {
    table
        .rows
        .iter()
        .map(|row| row.cells.len())
        .chain(std::iter::once(table.header.cells.len()))
        .max()
        .unwrap_or_default()
}

fn measure_column_sizes(rows: &[Row], column_count: usize) -> Vec<ColumnSize> {
    (0..column_count)
        .map(|column| {
            let mut min = 1usize;
            let mut ideal = 1usize;
            for row in rows {
                let Some(cell) = row.cells.get(column) else {
                    continue;
                };
                let text = cell_text(cell);
                min = min.max(max_token_width(&text));
                ideal = ideal.max(usize::from(text.as_str().cell_width()));
            }
            ColumnSize {
                min,
                ideal: ideal.max(min),
            }
        })
        .collect()
}

fn allocate_content_widths(sizes: &[ColumnSize], available: usize) -> Vec<usize> {
    let ideals = sizes.iter().map(|size| size.ideal).collect::<Vec<_>>();
    if ideals.iter().sum::<usize>() <= available {
        return ideals;
    }

    let mins = sizes.iter().map(|size| size.min).collect::<Vec<_>>();
    if mins.iter().sum::<usize>() >= available {
        return mins;
    }

    let mut widths = mins.clone();
    let mut capped = sizes
        .iter()
        .enumerate()
        .map(|(index, size)| size.ideal <= widths[index])
        .collect::<Vec<_>>();
    let mut slack = available.saturating_sub(widths.iter().sum::<usize>());

    while slack > 0 {
        let want_total = sizes
            .iter()
            .enumerate()
            .filter(|(index, _)| !capped[*index])
            .map(|(index, size)| size.ideal.saturating_sub(widths[index]))
            .sum::<usize>();
        if want_total == 0 {
            break;
        }

        let slack_this_round = slack;
        let mut changed = false;
        for (index, size) in sizes.iter().enumerate() {
            if capped[index] || slack == 0 {
                continue;
            }

            let want = size.ideal.saturating_sub(widths[index]);
            let proportional = slack_this_round.saturating_mul(want) / want_total;
            let give = want.min(slack).min(proportional.max(1));
            if give == 0 {
                continue;
            }

            widths[index] = widths[index].saturating_add(give);
            slack = slack.saturating_sub(give);
            if widths[index] >= size.ideal {
                capped[index] = true;
            }
            changed = true;
        }

        if !changed {
            break;
        }
    }

    widths
}

fn render_border(widths: &[usize], left: char, middle: char, right: char) -> Line<'static> {
    let border_style = theme::table_border_style();
    let mut text = String::new();
    for (index, width) in widths.iter().enumerate() {
        text.push(if index == 0 { left } else { middle });
        text.extend(std::iter::repeat_n('─', *width));
    }
    text.push(right);
    Line::from(Span::styled(text, border_style))
}

fn render_row(
    row: &Row,
    column_count: usize,
    content_widths: &[usize],
    alignments: &[Alignment],
    base_style: Style,
) -> Vec<Line<'static>> {
    let border_style = theme::table_border_style();
    let wrapped_cells = (0..column_count)
        .map(|column| {
            let cell = row.cells.get(column).cloned().unwrap_or_default();
            wrap_cell(&cell, content_widths[column], base_style)
        })
        .collect::<Vec<_>>();
    let row_height = wrapped_cells.iter().map(Vec::len).max().unwrap_or(1).max(1);

    (0..row_height)
        .map(|line_index| {
            let mut spans = Vec::new();
            for column in 0..column_count {
                spans.push(Span::styled("│", border_style));
                spans.push(Span::styled(" ", base_style));
                let cell_line = wrapped_cells[column]
                    .get(line_index)
                    .cloned()
                    .unwrap_or_default();
                push_aligned_cell(
                    &mut spans,
                    cell_line,
                    content_widths[column],
                    alignments.get(column).copied().unwrap_or(Alignment::Left),
                    base_style,
                );
                spans.push(Span::styled(" ", base_style));
            }
            spans.push(Span::styled("│", border_style));
            Line::from(spans)
        })
        .collect()
}

fn wrap_cell(cell: &Cell, width: usize, base_style: Style) -> Vec<Line<'static>> {
    let width = width.max(1);
    let line = Line::from(
        cell.spans
            .iter()
            .map(|span| Span::styled(span.content.to_string(), base_style.patch(span.style)))
            .collect::<Vec<_>>(),
    );
    if line.spans.is_empty() {
        return vec![Line::default()];
    }

    wrap::adaptive_wrap_line(&line, &wrap::WrapOptions::new(width))
        .into_iter()
        .flat_map(|line| force_wrap_line(&line, width))
        .collect()
}

fn force_wrap_line(line: &Line<'_>, width: usize) -> Vec<Line<'static>> {
    if line.width() <= width {
        return vec![Line::from(
            line.spans
                .iter()
                .map(|span| Span::styled(span.content.to_string(), span.style))
                .collect::<Vec<_>>(),
        )];
    }

    let mut lines = Vec::new();
    let mut spans = Vec::new();
    let mut current_width = 0usize;
    for span in &line.spans {
        for ch in span.content.chars() {
            let ch_text = ch.to_string();
            let ch_width = usize::from(ch_text.as_str().cell_width());
            if current_width > 0 && current_width.saturating_add(ch_width) > width {
                lines.push(Line::from(std::mem::take(&mut spans)));
                current_width = 0;
            }
            current_width = current_width.saturating_add(ch_width);
            spans.push(Span::styled(ch_text, span.style));
        }
    }
    if !spans.is_empty() {
        lines.push(Line::from(spans));
    }
    if lines.is_empty() {
        lines.push(Line::default());
    }
    lines
}

fn push_aligned_cell(
    spans: &mut Vec<Span<'static>>,
    line: Line<'static>,
    width: usize,
    alignment: Alignment,
    base_style: Style,
) {
    let line_width = line.width();
    let extra = width.saturating_sub(line_width);
    let (left, right) = match alignment {
        Alignment::Center => {
            let left = extra / 2;
            (left, extra.saturating_sub(left))
        }
        Alignment::Right => (extra, 0),
        Alignment::Left | Alignment::None => (0, extra),
    };

    if left > 0 {
        spans.push(Span::styled(" ".repeat(left), base_style));
    }
    spans.extend(line.spans);
    if right > 0 {
        spans.push(Span::styled(" ".repeat(right), base_style));
    }
}

fn cell_text(cell: &Cell) -> String {
    cell.spans
        .iter()
        .map(|span| span.content.as_ref())
        .collect()
}

fn max_token_width(text: &str) -> usize {
    text.split(TOKEN_DELIMITERS)
        .map(|token| usize::from(token.cell_width()))
        .max()
        .unwrap_or(1)
        .max(1)
}
