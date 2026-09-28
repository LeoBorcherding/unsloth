use super::{
    Align, BTreeMap, BrokerState, ColumnWidth, ControlEvent, Emphasis, FocusTarget, InputHandlerId,
    InputKey, MARKER_WIDTH, PointerAction, PreparedSurface, SceneBlock, SceneCallback,
    SceneControl, SceneRect, SceneSnapshot, SceneSpan, SceneTab, SceneTable, SurfaceFocus,
    SurfaceKind, TabStyle, Tone, TuiInput, UnicodeWidthStr, ViewExtent,
};

/// Shared drawing and input geometry, prepared once for the current viewport.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PreparedContent {
    pub rows: Vec<PreparedRow>,
    pub cursor: Option<SceneRect>,
    /// Cells of each selected `filled` tab, drawn with the highlight background.
    pub selections: Vec<SceneRect>,
    /// Beside the focused row or tab strip; while focus is elsewhere, beside
    /// the last focused one, or the first row focus can reach.
    pub marker: Option<FocusMarker>,
    /// Scroll thumb in the right padding while the body overflows.
    pub scroll_thumb: Option<SceneRect>,
    pub(super) hits: Vec<Hit>,
    pub(super) targets: Vec<(InputHandlerId, Option<String>)>,
    body: SceneRect,
    body_height: usize,
    /// The body row that reveals each focusable row handler or control.
    body_targets: Vec<(SurfaceFocus, usize)>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FocusMarker {
    /// One cell left of the marked row.
    pub area: SceneRect,
    /// Input focus is on the row, not merely remembered there.
    pub focused: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PreparedRow {
    pub area: SceneRect,
    pub spans: Vec<SceneSpan>,
    /// The first cell is an activity glyph animated by the host's visual timer.
    pub indeterminate: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TabPosition {
    pub index: usize,
    pub start: u16,
    pub width: u16,
}

/// One row of tabs, laid out for plugin scenes and native views alike.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TabStrip {
    pub spans: Vec<SceneSpan>,
    /// The visible tabs, left to right.
    pub tabs: Vec<TabPosition>,
    /// Columns `(start, width)` of the selected tab when its style is filled.
    pub fill: Option<(u16, u16)>,
}

/// Lay out `labels` as padded tabs one column apart in `columns`, keeping the
/// selected tab visible. When they overflow, the edge columns show `‹` and `›`
/// for tabs hidden on either side. Only normal-tone label spans are restyled:
/// muted when unselected, bold when selected, and accent too for `plain` tabs.
#[must_use]
pub fn tab_strip(
    labels: &[Vec<SceneSpan>],
    selected: usize,
    style: TabStyle,
    columns: u16,
) -> TabStrip {
    let mut strip = TabStrip::default();
    if labels.is_empty() || columns == 0 {
        return strip;
    }
    let selected = selected.min(labels.len() - 1);
    let widths = labels
        .iter()
        .map(|label| u16::try_from(width(label).saturating_add(2)).unwrap_or(u16::MAX))
        .collect::<Vec<_>>();
    let total = widths
        .iter()
        .map(|width| usize::from(*width))
        .sum::<usize>()
        + widths.len()
        - 1;
    let cues = total > usize::from(columns) && columns > 2;
    let offset = u16::from(cues);
    let positions = tab_positions(&widths, columns - 2 * offset, selected);
    if cues {
        let hidden = positions.first().is_some_and(|first| first.index > 0);
        strip.spans.push(SceneSpan::toned(
            if hidden { "‹" } else { " " },
            Tone::Muted,
        ));
    }
    let mut x = offset;
    for position in positions {
        let position = TabPosition {
            start: position.start + offset,
            ..position
        };
        if position.start > x {
            strip.spans.push(SceneSpan::plain(
                " ".repeat(usize::from(position.start - x)),
            ));
        }
        let chosen = position.index == selected;
        let label = labels[position.index]
            .iter()
            .map(|span| {
                let mut span = span.clone();
                if span.tone == Tone::Normal && span.style.is_none() {
                    match (chosen, style) {
                        (false, _) => span.tone = Tone::Muted,
                        (true, TabStyle::Filled) => span.emphasis = Emphasis::Bold,
                        (true, TabStyle::Plain) => {
                            span.tone = Tone::Accent;
                            span.emphasis = Emphasis::Bold;
                        }
                    }
                }
                span
            })
            .collect::<Vec<_>>();
        let inner = usize::from(position.width).saturating_sub(2);
        let mut cell = vec![SceneSpan::plain(" ")];
        cell.extend(clip(&label, inner));
        cell.push(SceneSpan::plain(" "));
        let mut cell = clip(&cell, usize::from(position.width));
        let padding = usize::from(position.width).saturating_sub(width(&cell));
        if padding > 0 {
            cell.push(SceneSpan::plain(" ".repeat(padding)));
        }
        strip.spans.extend(cell);
        if chosen && style == TabStyle::Filled {
            strip.fill = Some((position.start, position.width));
        }
        x = position.start + position.width;
        strip.tabs.push(position);
    }
    if cues {
        let hidden = strip
            .tabs
            .last()
            .is_some_and(|last| last.index + 1 < labels.len() || last.width < widths[last.index]);
        let end = columns - 1;
        if end > x {
            strip
                .spans
                .push(SceneSpan::plain(" ".repeat(usize::from(end - x))));
        }
        strip.spans.push(SceneSpan::toned(
            if hidden { "›" } else { " " },
            Tone::Muted,
        ));
    }
    strip
}

/// Padded tab widths one column apart, keeping the selected tab visible.
fn tab_positions(widths: &[u16], available: u16, selected: usize) -> Vec<TabPosition> {
    if widths.is_empty() || available == 0 {
        return Vec::new();
    }
    let selected = selected.min(widths.len() - 1);
    let mut start = 0;
    let mut occupied = widths[..=selected]
        .iter()
        .map(|width| usize::from(*width))
        .sum::<usize>()
        + selected;
    while start < selected && occupied > usize::from(available) {
        occupied -= usize::from(widths[start]) + 1;
        start += 1;
    }
    let mut x = 0u16;
    widths
        .iter()
        .enumerate()
        .skip(start)
        .map_while(|(index, width)| {
            if x >= available {
                return None;
            }
            let width = (*width).min(available - x);
            let position = TabPosition {
                index,
                start: x,
                width,
            };
            x = x.saturating_add(width).saturating_add(1);
            Some(position)
        })
        .collect()
}

/// Allocate fixed header/footer rows around a scrollable body.
#[must_use]
pub fn split_viewport(area: SceneRect, header: u16, footer: u16) -> [SceneRect; 3] {
    let header = header.min(area.height);
    let footer = footer.min(area.height - header);
    [
        SceneRect {
            height: header,
            ..area
        },
        SceneRect {
            y: area.y.saturating_add(header),
            height: area.height - header - footer,
            ..area
        },
        SceneRect {
            y: area.y.saturating_add(area.height - footer),
            height: footer,
            ..area
        },
    ]
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct Hit {
    pub area: SceneRect,
    pub handler: InputHandlerId,
    pub control: Option<String>,
    pub item: Option<String>,
    text_start: Option<usize>,
}

impl Hit {
    pub fn contains(&self, x: u16, y: u16) -> bool {
        x >= self.area.x && y == self.area.y && x < self.area.x.saturating_add(self.area.width)
    }

    fn addresses(&self, focus: &SurfaceFocus) -> bool {
        match focus {
            SurfaceFocus::Handler(handler) => self.control.is_none() && self.handler == *handler,
            SurfaceFocus::Control(control) => self.control.as_ref() == Some(control),
        }
    }

    fn focus(&self) -> SurfaceFocus {
        self.control
            .clone()
            .map_or(SurfaceFocus::Handler(self.handler), SurfaceFocus::Control)
    }
}

#[derive(Default)]
pub(super) struct SurfaceState {
    scroll: usize,
    fields: BTreeMap<String, Field>,
    viewport: (u16, u16),
    /// The last focus inside this surface, kept while focus is elsewhere.
    anchor: Option<SurfaceFocus>,
    anchor_row: Option<usize>,
    generation: Option<super::ContributionGeneration>,
    refreshed: bool,
}

#[derive(Default)]
struct Field {
    canonical: String,
    value: String,
    cursor: usize,
    start: usize,
}

impl Field {
    fn sync(&mut self, value: &str, refreshed: bool) {
        if refreshed || self.canonical != value {
            self.canonical = value.into();
            self.value = value.into();
            self.cursor = boundary(value, self.cursor.min(value.len()));
            self.start = boundary(value, self.start.min(self.cursor));
        }
    }
}

fn boundary(text: &str, mut index: usize) -> usize {
    while !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

#[derive(Default)]
struct Row {
    spans: Vec<SceneSpan>,
    indeterminate: bool,
    hits: Vec<Hit>,
    cursor: Option<u16>,
    /// Columns `(start, width)` of the selected filled tab in this row.
    selection: Option<(u16, u16)>,
}

impl Row {
    fn text(spans: Vec<SceneSpan>) -> Self {
        Self {
            spans,
            ..Self::default()
        }
    }

    fn callback(mut self, handler: Option<InputHandlerId>, width: u16) -> Self {
        if let Some(handler) = handler {
            self.hits.push(Hit {
                area: SceneRect {
                    width,
                    height: 1,
                    ..SceneRect::default()
                },
                handler,
                control: None,
                item: None,
                text_start: None,
            });
        }
        self
    }
}

pub(super) fn block_control(block: &SceneBlock) -> Option<&SceneControl> {
    match block {
        SceneBlock::Tabs { control, .. } | SceneBlock::TextField { control, .. } => Some(control),
        _ => None,
    }
}

fn width(spans: &[SceneSpan]) -> usize {
    spans.iter().map(|span| span.text.width()).sum()
}

/// Fits `spans` into `limit` columns and ends text that does not fit in "…".
fn clip(spans: &[SceneSpan], limit: usize) -> Vec<SceneSpan> {
    let (kept, cut) = truncate(spans, limit);
    if !cut || limit == 0 {
        return kept;
    }
    let (mut kept, _) = truncate(spans, limit - 1);
    while let Some(last) = kept.last_mut() {
        last.text.truncate(last.text.trim_end().len());
        if !last.text.is_empty() {
            break;
        }
        kept.pop();
    }
    match kept.last_mut() {
        Some(last) => last.text.push('…'),
        None => kept.push(spans[0].restyled("…")),
    }
    kept
}

/// Keeps the leading graphemes that fit `limit` columns and reports whether
/// anything but whitespace was cut.
fn truncate(spans: &[SceneSpan], limit: usize) -> (Vec<SceneSpan>, bool) {
    use unicode_segmentation::UnicodeSegmentation as _;
    let mut remaining = limit;
    let mut exhausted = false;
    let mut cut = false;
    let mut kept = Vec::new();
    for span in spans {
        let mut text = String::new();
        for grapheme in span.text.graphemes(true) {
            let columns = grapheme.width();
            if exhausted || columns > remaining {
                exhausted = true;
                cut |= !grapheme.chars().all(char::is_whitespace);
            } else {
                remaining -= columns;
                text.push_str(grapheme);
            }
        }
        if !text.is_empty() {
            kept.push(span.restyled(text));
        }
    }
    (kept, cut)
}

/// Columns between table cells.
const TABLE_GAP: usize = 2;

fn prepare_rows(
    blocks: &[SceneBlock],
    columns: u16,
    callbacks: &[SceneCallback],
    state: &mut SurfaceState,
    focused: Option<&str>,
    markdown: Option<super::MarkdownRenderer>,
) -> Vec<Row> {
    let mut rows = Vec::new();
    for block in blocks {
        match block {
            SceneBlock::Line(line) => rows.push(
                Row::text(row_spans(&line.spans, line.callback, callbacks))
                    .callback(line.callback, columns),
            ),
            SceneBlock::Paragraph(spans) => rows.extend(paragraph_rows(spans, columns)),
            SceneBlock::Markdown(source) => rows.extend(markdown_rows(source, columns, markdown)),
            SceneBlock::Table(table) => rows.extend(table_rows(table, columns, callbacks)),
            SceneBlock::Tabs {
                control,
                style,
                items,
                selected,
            } => rows.push(tab_row(control, *style, items, selected, columns)),
            SceneBlock::TextField {
                control,
                label,
                value,
                placeholder,
            } => rows.push(field_row(
                control,
                label,
                value,
                placeholder,
                columns,
                state,
                focused == Some(control.id.as_str()),
            )),
            SceneBlock::Progress {
                label,
                current,
                total,
            } => {
                let mut row = Row::text(progress_spans(label, *current, *total, columns));
                row.indeterminate = total.is_none() && columns > 0;
                rows.push(row);
            }
            SceneBlock::Divider => rows.push(Row::text(vec![SceneSpan::toned(
                "─".repeat(usize::from(columns)),
                Tone::Muted,
            )])),
            SceneBlock::Spacer(height) => rows.extend((0..*height).map(|_| Row::default())),
        }
    }
    rows
}

/// A row's spans, all muted while its callback is disabled.
fn row_spans(
    spans: &[SceneSpan],
    callback: Option<InputHandlerId>,
    callbacks: &[SceneCallback],
) -> Vec<SceneSpan> {
    let disabled = callback.is_some_and(|handler| {
        callbacks
            .iter()
            .any(|declared| declared.handler == handler && !declared.enabled)
    });
    spans
        .iter()
        .map(|span| {
            let mut span = span.clone();
            if disabled {
                span.tone = Tone::Muted;
            }
            span
        })
        .collect()
}

fn table_rows(table: &SceneTable, columns: u16, callbacks: &[SceneCallback]) -> Vec<Row> {
    let widths = column_widths(table, columns);
    table
        .rows
        .iter()
        .map(|row| {
            let mut spans = Vec::new();
            let cells = row.cells.iter().zip(&table.columns).zip(&widths);
            for ((cell, column), &cell_width) in cells.filter(|(_, width)| **width > 0) {
                if !spans.is_empty() {
                    spans.push(SceneSpan::plain(" ".repeat(TABLE_GAP)));
                }
                let cell = clip(cell, cell_width);
                let padding = cell_width - width(&cell);
                let padding = (padding > 0).then(|| SceneSpan::plain(" ".repeat(padding)));
                match column.align {
                    Align::Start => spans.extend(cell.into_iter().chain(padding)),
                    Align::End => spans.extend(padding.into_iter().chain(cell)),
                }
            }
            Row::text(row_spans(&spans, row.callback, callbacks)).callback(row.callback, columns)
        })
        .collect()
}

/// Fixed columns take their width first; fit columns want their widest cell,
/// the widest giving way first when they overflow; fill columns share the rest.
fn column_widths(table: &SceneTable, columns: u16) -> Vec<usize> {
    let count = table.columns.len();
    let mut available = usize::from(columns).saturating_sub(TABLE_GAP * count.saturating_sub(1));
    let mut widths = vec![0; count];
    for (index, column) in table.columns.iter().enumerate() {
        if let ColumnWidth::Fixed(fixed) = column.width {
            widths[index] = usize::from(fixed).min(available);
            available -= widths[index];
        }
    }
    let fit = (0..count)
        .filter(|index| table.columns[*index].width == ColumnWidth::Fit)
        .collect::<Vec<_>>();
    for &index in &fit {
        widths[index] = table
            .rows
            .iter()
            .filter_map(|row| row.cells.get(index))
            .map(|cell| width(cell))
            .max()
            .unwrap_or(0)
            .min(available);
    }
    let mut wanted = fit.iter().map(|index| widths[*index]).sum::<usize>();
    while wanted > available {
        let widest = fit
            .iter()
            .copied()
            .max_by_key(|index| (widths[*index], std::cmp::Reverse(*index)))
            .expect("fit columns overflow only when present");
        widths[widest] -= 1;
        wanted -= 1;
    }
    available -= wanted;
    let fill = (0..count)
        .filter(|index| table.columns[*index].width == ColumnWidth::Fill)
        .collect::<Vec<_>>();
    for (order, index) in fill.iter().enumerate() {
        widths[*index] = available / fill.len() + usize::from(order < available % fill.len());
    }
    widths
}

fn markdown_rows(source: &str, columns: u16, render: Option<super::MarkdownRenderer>) -> Vec<Row> {
    if columns == 0 {
        return Vec::new();
    }
    match render {
        Some(render) => render(source, columns).into_iter().map(Row::text).collect(),
        None => paragraph_rows(&[SceneSpan::plain(source)], columns),
    }
}

pub(super) fn markdown_height(
    source: &str,
    columns: u16,
    render: Option<super::MarkdownRenderer>,
) -> usize {
    markdown_rows(source, columns, render).len()
}

fn progress_spans(
    label: &[SceneSpan],
    current: u64,
    total: Option<u64>,
    columns: u16,
) -> Vec<SceneSpan> {
    let columns = usize::from(columns);
    if columns == 0 {
        return Vec::new();
    }
    let Some(total) = total.filter(|total| *total > 0) else {
        let mut spans = vec![SceneSpan::plain(if current == 0 {
            "⠋ ".into()
        } else {
            format!("⠋ {current} ")
        })];
        spans.extend_from_slice(label);
        return clip(&spans, columns);
    };
    let count = format!(" {current}/{total}");
    let show_count = columns >= count.len() + 4;
    let remaining = columns - if show_count { count.len() } else { 0 };
    let mut spans = clip(label, remaining.saturating_sub(5).min(columns / 3));
    if !spans.is_empty() {
        spans.push(SceneSpan::plain(" "));
    }
    let bar_width = remaining.saturating_sub(width(&spans));
    // u128 keeps the multiplication exact even for u64::MAX totals.
    let filled =
        usize::try_from(u128::from(current.min(total)) * bar_width as u128 / u128::from(total))
            .expect("filled columns cannot exceed the u16 viewport width");
    spans.push(SceneSpan::toned("━".repeat(filled), Tone::Accent));
    spans.push(SceneSpan::toned(
        "─".repeat(bar_width - filled),
        Tone::Muted,
    ));
    if show_count {
        spans.push(SceneSpan::plain(count));
    }
    spans
}

fn paragraph_rows(spans: &[SceneSpan], columns: u16) -> Vec<Row> {
    let mut rows: Vec<Row> = Vec::new();
    let height = layout_paragraph(spans, columns, |index, text, span| {
        rows.resize_with(index + 1, Row::default);
        let row = &mut rows[index].spans;
        if let Some(last) = row.last_mut().filter(|last| last.same_style(span)) {
            last.text.push_str(text);
        } else {
            row.push(span.restyled(text));
        }
    });
    rows.resize_with(height, Row::default);
    rows
}

/// Measurement and rendering share grapheme boundaries and wrap decisions.
/// Rows wrap at whitespace, which a wrap drops; indentation after a newline
/// stays. A word wider than the row breaks between graphemes, and no-break
/// spaces join words. A cluster crossing a style boundary takes the style of
/// its first scalar. The measuring caller need not allocate rows or individual
/// grapheme strings.
pub(super) fn layout_paragraph(
    spans: &[SceneSpan],
    columns: u16,
    mut emit: impl FnMut(usize, &str, &SceneSpan),
) -> usize {
    use unicode_segmentation::UnicodeSegmentation as _;
    if columns == 0 {
        return 0;
    }
    let text: String = spans.iter().map(|span| span.text.as_str()).collect();
    let mut wrap = Wrap {
        columns: usize::from(columns),
        row: 0,
        occupied: 0,
        spaces: Vec::new(),
        word: Vec::new(),
        emit: |row, grapheme, span: usize| emit(row, grapheme, &spans[span]),
    };
    let mut span_index = 0;
    let mut span_end = spans.first().map_or(0, |span| span.text.len());
    for (offset, grapheme) in text.grapheme_indices(true) {
        while offset >= span_end {
            span_index += 1;
            span_end += spans[span_index].text.len();
        }
        if grapheme == "\n" || grapheme == "\r\n" {
            wrap.place_word();
            wrap.spaces.clear();
            wrap.row += 1;
            wrap.occupied = 0;
        } else if grapheme
            .chars()
            .all(|ch| ch.is_whitespace() && !matches!(ch, '\u{a0}' | '\u{2007}' | '\u{202f}'))
        {
            wrap.place_word();
            wrap.spaces.push((grapheme, span_index));
        } else if grapheme.width() > wrap.columns {
            // An indivisible wide grapheme cannot fit a one-column allocation.
            wrap.word.push(("�", span_index));
        } else {
            wrap.word.push((grapheme, span_index));
        }
    }
    wrap.place_word();
    wrap.row + 1
}

/// Places the words of one paragraph for [`layout_paragraph`].
struct Wrap<'t, F> {
    columns: usize,
    row: usize,
    occupied: usize,
    /// Whitespace before `word`: dropped by a wrap, drawn only before a word.
    spaces: Vec<(&'t str, usize)>,
    word: Vec<(&'t str, usize)>,
    emit: F,
}

impl<'t, F: FnMut(usize, &'t str, usize)> Wrap<'t, F> {
    fn place_word(&mut self) {
        if self.word.is_empty() {
            return;
        }
        let word: usize = self.word.iter().map(|(grapheme, _)| grapheme.width()).sum();
        let spaces: usize = self
            .spaces
            .iter()
            .map(|(grapheme, _)| grapheme.width())
            .sum();
        // A word wider than any row starts where it is instead.
        if self.occupied > 0 && self.occupied + spaces + word > self.columns && word <= self.columns
        {
            self.row += 1;
            self.occupied = 0;
            self.spaces.clear();
        }
        for (grapheme, span) in self.spaces.drain(..) {
            // Whitespace alone never opens a row.
            if self.occupied + grapheme.width() <= self.columns {
                (self.emit)(self.row, grapheme, span);
                self.occupied += grapheme.width();
            }
        }
        for (grapheme, span) in self.word.drain(..) {
            if self.occupied + grapheme.width() > self.columns {
                self.row += 1;
                self.occupied = 0;
            }
            (self.emit)(self.row, grapheme, span);
            self.occupied += grapheme.width();
        }
    }
}

fn tab_row(
    control: &SceneControl,
    style: TabStyle,
    items: &[SceneTab],
    selected: &str,
    columns: u16,
) -> Row {
    let labels = items
        .iter()
        .map(|item| item.label.clone())
        .collect::<Vec<_>>();
    let index = items
        .iter()
        .position(|item| item.id == selected)
        .unwrap_or(0);
    let strip = tab_strip(&labels, index, style, columns);
    let mut row = Row::text(strip.spans);
    row.selection = strip.fill;
    row.hits = strip
        .tabs
        .iter()
        .map(|tab| Hit {
            area: SceneRect {
                x: tab.start,
                width: tab.width,
                height: 1,
                ..SceneRect::default()
            },
            handler: control.handler,
            control: Some(control.id.clone()),
            item: Some(items[tab.index].id.clone()),
            text_start: None,
        })
        .collect();
    row
}

fn field_row(
    control: &SceneControl,
    label: &[SceneSpan],
    value: &str,
    placeholder: &str,
    columns: u16,
    state: &mut SurfaceState,
    focused: bool,
) -> Row {
    let field = state
        .fields
        .entry(control.id.clone())
        .or_insert_with(|| Field {
            canonical: value.into(),
            value: value.into(),
            cursor: value.len(),
            start: 0,
        });
    field.sync(value, state.refreshed);
    let mut spans = clip(label, usize::from(columns / 3));
    if !spans.is_empty() {
        spans.push(SceneSpan::plain(": "));
    }
    let prefix = u16::try_from(width(&spans)).unwrap_or(columns).min(columns);
    let available = columns.saturating_sub(prefix);
    field.start = field.start.min(field.cursor);
    while field.start < field.cursor
        && field.value[field.start..field.cursor].width() >= usize::from(available.max(1))
    {
        field.start += field.value[field.start..]
            .chars()
            .next()
            .map_or(0, char::len_utf8);
    }
    let shown = if field.value.is_empty() {
        vec![SceneSpan::toned(placeholder, Tone::Muted)]
    } else {
        vec![SceneSpan::plain(&field.value[field.start..])]
    };
    // The value scrolls with its cursor, so its cut edge carries no ellipsis.
    spans.extend(truncate(&shown, usize::from(available)).0);
    let mut row = Row::text(spans);
    row.hits.push(Hit {
        area: SceneRect {
            x: prefix,
            width: available,
            height: 1,
            ..SceneRect::default()
        },
        handler: control.handler,
        control: Some(control.id.clone()),
        item: None,
        text_start: Some(field.start),
    });
    if focused && available > 0 {
        row.cursor = Some(
            prefix
                .saturating_add(
                    u16::try_from(field.value[field.start..field.cursor].width())
                        .unwrap_or(available),
                )
                .min(columns - 1),
        );
    }
    row
}

impl BrokerState {
    pub(super) fn remap_input(&mut self) {
        let generations = self
            .input
            .prepared
            .iter()
            .filter_map(|old| {
                self.current
                    .get(&(old.owner.clone(), old.stable_id.clone()))
                    .map(|current| (old.generation, *current))
            })
            .collect::<BTreeMap<_, _>>();
        let remap = |target: &mut FocusTarget| {
            if let FocusTarget::Surface { generation, .. } = target
                && let Some(current) = generations.get(generation)
            {
                *generation = *current;
            }
        };
        if let Some(focus) = &mut self.input.focus {
            remap(focus);
        }
        self.input.modal = self
            .input
            .modal
            .map(|generation| generations.get(&generation).copied().unwrap_or(generation));
    }

    pub(super) fn prepare_controls(&mut self, surfaces: &mut [PreparedSurface]) {
        self.remap_input();
        self.input
            .controls
            .retain(|key, _| self.current.contains_key(key));
        let previous_focus = self.input.focus.clone();
        for surface in surfaces.iter_mut() {
            let focus = self
                .input
                .focus
                .as_ref()
                .and_then(|focus| focus.within(surface));
            let state = self
                .input
                .controls
                .entry((surface.owner.clone(), surface.stable_id.clone()))
                .or_default();
            surface.content = prepare(surface, state, focus.as_ref(), self.markdown_renderer);
        }
        self.input.prepared = surfaces.to_vec();
        self.reconcile_input();
        if previous_focus != self.input.focus {
            self.reveal_focus();
            for surface in surfaces.iter_mut() {
                if let Some(focus) = self
                    .input
                    .focus
                    .as_ref()
                    .and_then(|focus| focus.within(surface))
                    && let Some(state) = self
                        .input
                        .controls
                        .get_mut(&(surface.owner.clone(), surface.stable_id.clone()))
                {
                    surface.content = prepare(surface, state, Some(&focus), self.markdown_renderer);
                }
            }
            self.input.prepared = surfaces.to_vec();
        }
    }
}

impl FocusTarget {
    /// The handler row or control this target focuses inside `surface`.
    fn within(&self, surface: &PreparedSurface) -> Option<SurfaceFocus> {
        match self {
            Self::Surface {
                generation,
                handler,
                control,
                ..
            } if *generation == surface.generation => control
                .clone()
                .map(SurfaceFocus::Control)
                .or(handler.map(SurfaceFocus::Handler)),
            _ => None,
        }
    }
}

fn prepare(
    surface: &PreparedSurface,
    state: &mut SurfaceState,
    focus: Option<&SurfaceFocus>,
    markdown: Option<super::MarkdownRenderer>,
) -> PreparedContent {
    let focused_control = match focus {
        Some(SurfaceFocus::Control(control)) => Some(control.as_str()),
        _ => None,
    };
    let scene = &surface.scene;
    let area = surface.kind.row_area(scene, surface.area);
    state.sync(surface, focus);
    let mut rows = |blocks: &[SceneBlock]| {
        prepare_rows(
            blocks,
            area.width,
            &scene.callbacks,
            state,
            focused_control,
            markdown,
        )
    };
    let (header, body, footer) = (
        rows(&scene.header),
        rows(&scene.blocks),
        rows(&scene.footer),
    );
    let [header_area, body_area, footer_area] = split_viewport(
        area,
        u16::try_from(header.len()).unwrap_or(u16::MAX),
        u16::try_from(footer.len()).unwrap_or(u16::MAX),
    );
    let header_height = usize::from(header_area.height);
    let footer_height = usize::from(footer_area.height);
    let body_height = usize::from(body_area.height);
    let mut content = PreparedContent {
        body: body_area,
        body_height: body.len(),
        ..PreparedContent::default()
    };
    content.index_body_targets(&body);
    let marked = marked_target(
        scene,
        [&header, &body, &footer],
        focus,
        state.anchor.as_ref(),
    );
    // Only focus, current or remembered, moves the view.
    state.update_viewport(
        area,
        body.len(),
        body_height,
        state
            .anchor
            .as_ref()
            .and_then(|anchor| content.body_row(anchor)),
    );
    for row in header
        .iter()
        .take(header_height)
        .chain(&body)
        .chain(footer.iter().take(footer_height))
    {
        for hit in &row.hits {
            let target = (hit.handler, hit.control.clone());
            if !content.targets.contains(&target) {
                content.targets.push(target);
            }
        }
    }
    let visible = header
        .into_iter()
        .take(header_height)
        .enumerate()
        .chain(
            body.into_iter()
                .skip(state.scroll)
                .take(body_height)
                .enumerate()
                .map(|(index, row)| (header_height + index, row)),
        )
        .chain(
            footer
                .into_iter()
                .take(footer_height)
                .enumerate()
                .map(|(index, row)| (usize::from(area.height) - footer_height + index, row)),
        );
    for (index, row) in visible {
        let row_area = SceneRect {
            y: area.y + u16::try_from(index).unwrap_or(0),
            height: 1,
            ..area
        };
        content.place_row(row, row_area);
    }
    if area.x >= surface.area.x.saturating_add(MARKER_WIDTH) {
        content.mark(marked, area.x - MARKER_WIDTH, focus.is_some());
    }
    content.scroll_thumb =
        scroll_thumb(surface, area, body_area, content.body_height, state.scroll);
    content
}

/// What the focus marker stands beside: focus on a row or tab strip (text
/// fields show their cursor instead). Unfocused, it stays where focus was, or
/// marks the first row focus can reach.
fn marked_target(
    scene: &SceneSnapshot,
    rows: [&[Row]; 3],
    focus: Option<&SurfaceFocus>,
    anchor: Option<&SurfaceFocus>,
) -> Option<SurfaceFocus> {
    let hits = || rows.into_iter().flatten().flat_map(|row| &row.hits);
    let markable = |target: &SurfaceFocus| {
        hits().any(|hit| hit.addresses(target) && (hit.control.is_none() || hit.item.is_some()))
    };
    match focus {
        Some(focus) => markable(focus).then(|| focus.clone()),
        None => anchor
            .filter(|anchor| markable(anchor))
            .cloned()
            .or_else(|| {
                hits()
                    .find(|hit| {
                        hit.control.is_none()
                            && scene
                                .callback(hit.handler)
                                .is_some_and(|callback| callback.enabled && callback.focusable)
                    })
                    .map(Hit::focus)
            }),
    }
}

/// A thumb in the first right padding column, proportional to the visible body.
fn scroll_thumb(
    surface: &PreparedSurface,
    area: SceneRect,
    body: SceneRect,
    rows: usize,
    scroll: usize,
) -> Option<SceneRect> {
    let visible = usize::from(body.height);
    let right = area.x.saturating_add(area.width);
    if visible == 0
        || rows <= visible
        || right >= surface.area.x.saturating_add(surface.area.width)
        || matches!(
            surface.kind,
            SurfaceKind::View {
                extent: ViewExtent::Composer,
                ..
            }
        )
    {
        return None;
    }
    let height = (visible * visible / rows).max(1);
    let top = scroll * (visible - height) / (rows - visible);
    Some(SceneRect {
        x: right,
        y: body.y + u16::try_from(top).unwrap_or(0),
        width: 1,
        height: u16::try_from(height).unwrap_or(1),
    })
}

impl PreparedContent {
    fn place_row(&mut self, mut row: Row, area: SceneRect) {
        self.rows.push(PreparedRow {
            area,
            spans: clip(&row.spans, usize::from(area.width)),
            indeterminate: row.indeterminate,
        });
        for hit in &mut row.hits {
            hit.area.x += area.x;
            hit.area.y = area.y;
        }
        self.hits.extend(row.hits);
        if let Some(x) = row.cursor {
            self.cursor = Some(SceneRect {
                x: area.x + x,
                width: 1,
                ..area
            });
        }
        if let Some((x, width)) = row.selection {
            self.selections.push(SceneRect {
                x: area.x + x,
                width,
                ..area
            });
        }
    }

    /// Places the marker at column `x` of the first placed row that `marked` addresses.
    fn mark(&mut self, marked: Option<SurfaceFocus>, x: u16, focused: bool) {
        self.marker = marked
            .and_then(|marked| self.hits.iter().find(|hit| hit.addresses(&marked)))
            .map(|hit| FocusMarker {
                area: SceneRect {
                    x,
                    y: hit.area.y,
                    width: 1,
                    height: 1,
                },
                focused,
            });
    }

    fn index_body_targets(&mut self, body: &[Row]) {
        for (index, row) in body.iter().enumerate() {
            for hit in &row.hits {
                if !self
                    .body_targets
                    .iter()
                    .any(|(focus, _)| hit.addresses(focus))
                {
                    self.body_targets.push((hit.focus(), index));
                }
            }
        }
    }

    fn body_row(&self, focus: &SurfaceFocus) -> Option<usize> {
        self.body_targets
            .iter()
            .find_map(|(target, index)| (target == focus).then_some(*index))
    }
}

pub(super) enum ControlInput {
    Unhandled,
    Consumed,
    Event(ControlEvent),
}

impl SurfaceState {
    /// Starts a frame of `surface`: a new generation drops the drafts of text
    /// fields it no longer has, and focus becomes the anchor.
    fn sync(&mut self, surface: &PreparedSurface, focus: Option<&SurfaceFocus>) {
        self.refreshed = self.generation != Some(surface.generation);
        self.generation = Some(surface.generation);
        if self.refreshed {
            self.fields.retain(|id, _| {
                surface.scene.all_blocks().any(
                    |block| matches!(block, SceneBlock::TextField { control, .. } if &control.id == id),
                )
            });
        }
        if focus.is_some() {
            self.anchor = focus.cloned();
        }
    }

    /// Reveal the anchored row when it moves or the viewport changes; scrolling
    /// alone leaves it where the reader put it.
    fn update_viewport(
        &mut self,
        area: SceneRect,
        body_rows: usize,
        body_height: usize,
        anchor_row: Option<usize>,
    ) {
        if self.viewport != (area.width, area.height) || self.anchor_row != anchor_row {
            if let Some(index) = anchor_row {
                self.reveal(index, body_height);
            }
            self.viewport = (area.width, area.height);
            self.anchor_row = anchor_row;
        }
        self.scroll = self.scroll.min(body_rows.saturating_sub(body_height));
    }

    /// Scroll just enough to show body row `index`.
    fn reveal(&mut self, index: usize, body_height: usize) {
        if index < self.scroll {
            self.scroll = index;
        }
        if index >= self.scroll + body_height {
            self.scroll = index.saturating_add(1).saturating_sub(body_height);
        }
    }

    fn scroll_input(&mut self, input: &TuiInput, content: &PreparedContent) -> bool {
        if let TuiInput::Key {
            key: InputKey::PageUp | InputKey::PageDown,
            ..
        }
        | TuiInput::Pointer {
            action: PointerAction::ScrollUp | PointerAction::ScrollDown,
            ..
        } = input
        {
            let up = matches!(
                input,
                TuiInput::Key {
                    key: InputKey::PageUp,
                    ..
                } | TuiInput::Pointer {
                    action: PointerAction::ScrollUp,
                    ..
                }
            );
            let amount = if matches!(input, TuiInput::Pointer { .. }) {
                3
            } else {
                usize::from(content.body.height).max(1)
            };
            self.scroll = if up {
                self.scroll.saturating_sub(amount)
            } else {
                self.scroll.saturating_add(amount).min(
                    content
                        .body_height
                        .saturating_sub(usize::from(content.body.height)),
                )
            };
            return true;
        }

        false
    }
}

impl BrokerState {
    pub(super) fn control_input(&mut self, target: &FocusTarget, input: &TuiInput) -> ControlInput {
        let FocusTarget::Surface {
            owner,
            generation,
            control,
            ..
        } = target
        else {
            return ControlInput::Unhandled;
        };
        let Some(surface) = self
            .input
            .prepared
            .iter()
            .find(|surface| surface.generation == *generation)
        else {
            return ControlInput::Unhandled;
        };
        let state = self
            .input
            .controls
            .entry((owner.clone(), surface.stable_id.clone()))
            .or_default();
        if state.scroll_input(input, &surface.content) {
            return ControlInput::Consumed;
        }
        let Some(id) = control else {
            return ControlInput::Unhandled;
        };
        let Some(block) = surface
            .scene
            .all_blocks()
            .find(|block| block_control(block).is_some_and(|control| &control.id == id))
        else {
            return ControlInput::Unhandled;
        };
        let hit = if let TuiInput::Pointer { x, y, .. } = input {
            surface
                .content
                .hits
                .iter()
                .find(|hit| hit.control.as_ref() == Some(id) && hit.contains(*x, *y))
        } else {
            None
        };
        match block {
            SceneBlock::TextField { value, .. } => {
                let field = state.fields.entry(id.clone()).or_default();
                field.sync(value, false);
                edit(field, id, input, hit)
            }
            SceneBlock::Tabs {
                items, selected, ..
            } => selection(id, items, selected, input, hit),
            _ => ControlInput::Unhandled,
        }
    }

    pub(super) fn reveal_focus(&mut self) {
        let Some(focus) = &self.input.focus else {
            return;
        };
        let Some((surface, focus)) = self
            .input
            .prepared
            .iter()
            .find_map(|surface| focus.within(surface).map(|focus| (surface, focus)))
        else {
            return;
        };
        let Some(state) = self
            .input
            .controls
            .get_mut(&(surface.owner.clone(), surface.stable_id.clone()))
        else {
            return;
        };
        if let Some(index) = surface.content.body_row(&focus) {
            state.reveal(index, usize::from(surface.content.body.height));
        }
    }
}

fn edit(field: &mut Field, id: &str, input: &TuiInput, hit: Option<&Hit>) -> ControlInput {
    let before = field.value.clone();
    match input {
        TuiInput::Key { key, modifiers } => match key {
            InputKey::Character(ch)
                if !modifiers.control && !modifiers.alt && !modifiers.super_key =>
            {
                field.value.insert(field.cursor, *ch);
                field.cursor += ch.len_utf8();
            }
            InputKey::Backspace if field.cursor > 0 => {
                let start = boundary(&field.value, field.cursor - 1);
                field.value.replace_range(start..field.cursor, "");
                field.cursor = start;
            }
            InputKey::Delete if field.cursor < field.value.len() => {
                let end = field.cursor
                    + field.value[field.cursor..]
                        .chars()
                        .next()
                        .map_or(0, char::len_utf8);
                field.value.replace_range(field.cursor..end, "");
            }
            InputKey::Left => field.cursor = boundary(&field.value, field.cursor.saturating_sub(1)),
            InputKey::Right => {
                field.cursor += field.value[field.cursor..]
                    .chars()
                    .next()
                    .map_or(0, char::len_utf8);
            }
            InputKey::Home => field.cursor = 0,
            InputKey::End => field.cursor = field.value.len(),
            InputKey::Enter => {
                return ControlInput::Event(ControlEvent::Submit {
                    control: id.into(),
                    value: field.value.clone(),
                });
            }
            _ => return ControlInput::Unhandled,
        },
        TuiInput::Paste(text) => {
            let text: String = text.chars().filter(|ch| !ch.is_control()).collect();
            field.value.insert_str(field.cursor, &text);
            field.cursor += text.len();
        }
        TuiInput::Pointer {
            x,
            action: PointerAction::Down,
            button: 1,
            ..
        } => {
            if let Some(hit) = hit {
                let start = hit.text_start.unwrap_or(0);
                let columns = usize::from(x.saturating_sub(hit.area.x));
                let mut consumed = 0;
                field.cursor = start;
                for ch in field.value[start..].chars() {
                    let width = unicode_width::UnicodeWidthChar::width(ch).unwrap_or(0);
                    if consumed + width > columns {
                        break;
                    }
                    consumed += width;
                    field.cursor += ch.len_utf8();
                }
            }
        }
        _ => return ControlInput::Unhandled,
    }
    if field.value == before {
        ControlInput::Consumed
    } else {
        ControlInput::Event(ControlEvent::Change {
            control: id.into(),
            value: field.value.clone(),
        })
    }
}

fn selection(
    id: &str,
    items: &[SceneTab],
    selected: &str,
    input: &TuiInput,
    hit: Option<&Hit>,
) -> ControlInput {
    let index = items
        .iter()
        .position(|item| item.id == selected)
        .unwrap_or(0);
    let next = match input {
        TuiInput::Key {
            key: InputKey::Left | InputKey::Up,
            ..
        } => Some(index.saturating_sub(1)),
        TuiInput::Key {
            key: InputKey::Right | InputKey::Down,
            ..
        } => Some((index + 1).min(items.len().saturating_sub(1))),
        TuiInput::Key {
            key: InputKey::Home,
            ..
        } => Some(0),
        TuiInput::Key {
            key: InputKey::End, ..
        } => Some(items.len().saturating_sub(1)),
        TuiInput::Pointer {
            action: PointerAction::Down,
            button: 1,
            ..
        } => hit.and_then(|hit| {
            items
                .iter()
                .position(|item| Some(&item.id) == hit.item.as_ref())
        }),
        _ => return ControlInput::Unhandled,
    };
    next.and_then(|index| items.get(index))
        .map_or(ControlInput::Consumed, |item| {
            ControlInput::Event(ControlEvent::Selection {
                control: id.into(),
                value: item.id.clone(),
            })
        })
}

#[cfg(test)]
mod presentation_tests {
    use super::*;

    #[test]
    fn paragraph_graphemes_cross_span_boundaries() {
        let spans = [SceneSpan::plain("👩\u{200d}"), SceneSpan::plain("💻")];
        let rows = paragraph_rows(&spans, 2);
        assert_eq!(
            rows.iter().map(|r| text(&r.spans)).collect::<Vec<_>>(),
            ["👩‍💻"]
        );
    }

    #[test]
    fn paragraph_measurement_matches_rows_at_style_and_newline_boundaries() {
        let spans = [
            SceneSpan::plain(""),
            SceneSpan {
                text: "e".into(),
                tone: Tone::Accent,
                emphasis: Emphasis::Bold,
                ..SceneSpan::default()
            },
            SceneSpan::plain("\u{301}鳥\r"),
            SceneSpan::plain("\n\nlast\n"),
        ];
        for columns in 0..=20 {
            let rows = paragraph_rows(&spans, columns);
            assert_eq!(rows.len(), layout_paragraph(&spans, columns, |_, _, _| {}));
            assert!(
                rows.iter()
                    .all(|row| width(&row.spans) <= usize::from(columns))
            );
        }
        let rows = paragraph_rows(&spans, 8);
        assert_eq!(
            rows.iter().map(|r| text(&r.spans)).collect::<Vec<_>>(),
            ["e\u{301}鳥", "", "last", ""]
        );
        assert_eq!(rows[0].spans[0].text, "e\u{301}");
        assert_eq!(rows[0].spans[0].tone, Tone::Accent);
        assert_eq!(rows[0].spans[1].tone, Tone::Normal);
    }

    #[test]
    fn paragraph_surface_height_tracks_wrapping() {
        use crate::{
            HostFrame, HostRegion, ResponsiveScenes, SceneBounds, SceneSnapshot,
            SurfaceContribution, SurfaceKind, TuiBrokerService, TuiOwner,
        };
        let broker = TuiBrokerService::new();
        broker
            .sync_owner(
                TuiOwner::native("wrap"),
                vec![SurfaceContribution {
                    stable_id: "wrap".into(),
                    author_order: 0,
                    kind: SurfaceKind::Replacement {
                        region: HostRegion::Header,
                    },
                    scenes: Some(ResponsiveScenes {
                        wide: SceneSnapshot {
                            bounds: SceneBounds {
                                min_width: 1,
                                preferred_width: 10,
                                min_height: 1,
                                max_height: 20,
                            },
                            callbacks: vec![],
                            header: vec![],
                            footer: vec![],
                            blocks: vec![SceneBlock::Paragraph(vec![SceneSpan::plain(
                                "abcdefghijABCDEFGHIJ",
                            )])],
                        },
                        narrow: None,
                        tiny: None,
                    }),
                }],
            )
            .unwrap();
        for (columns, height) in [(10, 2), (5, 4), (20, 1)] {
            let frame = broker.prepare(columns, 24, 0, HostFrame::default());
            let surface = &frame.surfaces[0];
            assert_eq!(surface.area.height, height);
            assert_eq!(
                surface
                    .content
                    .rows
                    .iter()
                    .map(|r| text(&r.spans))
                    .collect::<String>(),
                "abcdefghijABCDEFGHIJ"
            );
        }
    }

    fn text(spans: &[SceneSpan]) -> String {
        spans.iter().map(|span| span.text.as_str()).collect()
    }

    #[test]
    fn progress_bars_fit_every_width_and_do_not_overflow() {
        let label = [SceneSpan::plain("Index 鳥 👩‍💻 files with a long label")];
        for columns in 0..=120 {
            for (current, total) in [
                (0, Some(10)),
                (5, Some(10)),
                (10, Some(10)),
                (u64::MAX, Some(u64::MAX)),
                (42, None),
            ] {
                let spans = progress_spans(&label, current, total, columns);
                assert!(width(&spans) <= usize::from(columns));
            }
        }
        let half = text(&progress_spans(&[], 5, Some(10), 20));
        assert!(half.contains('━') && half.contains('─'));
        assert!(half.ends_with(" 5/10"));
        let unknown = text(&progress_spans(&label, 42, None, 40));
        assert!(unknown.starts_with("⠋ 42 "));
        assert!(!unknown.contains('%'));
        assert!(progress_spans(&label, 0, None, 0).is_empty());
    }

    #[test]
    fn paragraphs_wrap_graphemes_and_keep_style() {
        let spans = [SceneSpan {
            tone: Tone::Accent,
            emphasis: Emphasis::Bold,
            ..SceneSpan::plain("ab鳥e\u{301}👩‍💻\nnext")
        }];
        let rows = paragraph_rows(&spans, 4);
        assert_eq!(
            rows.iter().map(|row| text(&row.spans)).collect::<Vec<_>>(),
            ["ab鳥", "e\u{301}👩‍💻", "next"]
        );
        assert!(
            rows.iter()
                .flat_map(|row| &row.spans)
                .all(|span| span.tone == Tone::Accent && span.emphasis == Emphasis::Bold)
        );
        assert!(paragraph_rows(&spans, 0).is_empty());
        for columns in 1..=20 {
            assert!(
                paragraph_rows(&spans, columns)
                    .iter()
                    .all(|row| width(&row.spans) <= usize::from(columns))
            );
        }
    }

    #[test]
    fn clipped_text_ends_in_an_ellipsis_in_its_own_style() {
        let plain = |text: &str| [SceneSpan::plain(text)];
        assert_eq!(text(&clip(&plain("hello world"), 11)), "hello world");
        assert_eq!(text(&clip(&plain("hello world"), 8)), "hello w…");
        assert_eq!(text(&clip(&plain("hello world"), 7)), "hello…");
        assert_eq!(text(&clip(&plain("hello   "), 5)), "hello");
        assert_eq!(text(&clip(&plain("👩‍💻x"), 2)), "…");
        assert!(clip(&plain("hello"), 0).is_empty());
        let styled = [
            SceneSpan {
                text: "ab".into(),
                tone: Tone::Accent,
                emphasis: Emphasis::Bold,
                ..SceneSpan::default()
            },
            SceneSpan::plain("cd"),
        ];
        let clipped = clip(&styled, 3);
        assert_eq!(clipped.len(), 1);
        assert_eq!(clipped[0].text, "ab…");
        assert_eq!(clipped[0].tone, Tone::Accent);
        for limit in 0..=12 {
            assert!(width(&clip(&plain("Index 鳥 👩‍💻 files"), limit)) <= limit);
        }
    }

    #[test]
    fn paragraphs_wrap_at_whitespace_and_break_only_overlong_words() {
        let wrapped = |sample: &str, columns| {
            paragraph_rows(&[SceneSpan::plain(sample)], columns)
                .iter()
                .map(|row| text(&row.spans))
                .collect::<Vec<_>>()
        };
        assert_eq!(wrapped("alpha beta gamma", 11), ["alpha beta", "gamma"]);
        assert_eq!(wrapped("alpha  beta", 5), ["alpha", "beta"]);
        assert_eq!(wrapped("list:\n  item one", 10), ["list:", "  item one"]);
        assert_eq!(wrapped("list:\n  item one", 8), ["list:", "  item", "one"]);
        assert_eq!(
            wrapped("see https://example.com/x", 10),
            ["see https:", "//example.", "com/x"]
        );
        assert_eq!(wrapped("a b\u{a0}c", 3), ["a", "b\u{a0}c"]);
        assert_eq!(wrapped("end   \nnext", 4), ["end", "next"]);
        for sample in ["alpha beta gamma", "  item 鳥 one\n\ttwo", "a b\u{a0}c   d"] {
            let spans = [SceneSpan::plain(sample)];
            for columns in 0..=20 {
                let rows = paragraph_rows(&spans, columns);
                assert_eq!(rows.len(), layout_paragraph(&spans, columns, |_, _, _| {}));
                assert!(
                    rows.iter()
                        .all(|row| width(&row.spans) <= usize::from(columns))
                );
            }
        }
    }

    fn table(columns: &[(ColumnWidth, Align)], rows: &[&[&str]]) -> SceneTable {
        SceneTable {
            columns: columns
                .iter()
                .map(|&(width, align)| super::super::SceneColumn { width, align })
                .collect(),
            rows: rows
                .iter()
                .map(|cells| super::super::SceneTableRow {
                    cells: cells
                        .iter()
                        .map(|cell| vec![SceneSpan::plain(*cell)])
                        .collect(),
                    callback: None,
                })
                .collect(),
        }
    }

    #[test]
    fn table_columns_share_the_row_and_give_way_in_order() {
        use ColumnWidth::{Fill, Fit, Fixed};
        let models = table(
            &[
                (Fit, Align::Start),
                (Fixed(4), Align::End),
                (Fill, Align::Start),
            ],
            &[&["a", "1", "x"], &["鳥鳥", "22", "y"]],
        );
        assert_eq!(column_widths(&models, 20), [4, 4, 8]);
        let rows = table_rows(&models, 20, &[]);
        assert_eq!(text(&rows[0].spans).trim_end(), "a        1  x");
        assert_eq!(text(&rows[1].spans).trim_end(), "鳥鳥    22  y");
        // Fill yields first, then fit columns shrink; empty columns drop their gap.
        assert_eq!(column_widths(&models, 9), [1, 4, 0]);
        assert_eq!(text(&table_rows(&models, 9, &[])[1].spans), "…    22");
        for columns in 0..30 {
            assert!(
                table_rows(&models, columns, &[])
                    .iter()
                    .all(|row| width(&row.spans) <= usize::from(columns)),
                "{columns}"
            );
        }
        let wide = table(
            &[(Fit, Align::Start), (Fit, Align::End)],
            &[&["abcdefgh", "abcd"]],
        );
        assert_eq!(
            column_widths(&wide, 10),
            [4, 4],
            "the widest fit column shrinks first"
        );
        let single = table(&[(Fill, Align::End)], &[&["right"]]);
        assert_eq!(text(&table_rows(&single, 8, &[])[0].spans), "   right");
    }

    #[test]
    fn disabled_rows_and_dividers_are_muted() {
        let callback = InputHandlerId(1);
        let mut models = table(&[(ColumnWidth::Fill, Align::Start)], &[&["off"]]);
        models.rows[0].callback = Some(callback);
        let declared = [SceneCallback {
            handler: callback,
            enabled: false,
            focusable: true,
        }];
        let rows = prepare_rows(
            &[SceneBlock::Table(models), SceneBlock::Divider],
            10,
            &declared,
            &mut SurfaceState::default(),
            None,
            None,
        );
        assert!(
            rows.iter()
                .flat_map(|row| &row.spans)
                .all(|span| span.tone == Tone::Muted)
        );
        assert_eq!(rows[0].hits[0].handler, callback);
    }

    #[test]
    fn tab_strips_mark_hidden_tabs_and_style_only_normal_labels() {
        let labels = ["Alpha", "Bravo", "Charlie", "Delta"]
            .map(|label| vec![SceneSpan::plain(label)])
            .to_vec();
        let all = tab_strip(&labels, 1, TabStyle::Plain, 40);
        assert_eq!(text(&all.spans), " Alpha   Bravo   Charlie   Delta ");
        assert_eq!(all.fill, None);
        let chosen = all.spans.iter().find(|span| span.text == "Bravo").unwrap();
        assert_eq!(
            (chosen.tone, chosen.emphasis),
            (Tone::Accent, Emphasis::Bold)
        );
        let other = all.spans.iter().find(|span| span.text == "Alpha").unwrap();
        assert_eq!(other.tone, Tone::Muted);
        let narrow = tab_strip(&labels, 3, TabStyle::Filled, 16);
        let shown = text(&narrow.spans);
        assert!(shown.starts_with('‹') && shown.contains("Delta"), "{shown}");
        assert_eq!(shown.chars().count(), 16);
        let fill = narrow.fill.unwrap();
        let delta = narrow.tabs.iter().find(|tab| tab.index == 3).unwrap();
        assert_eq!(fill, (delta.start, delta.width));
        let warning = vec![vec![SceneSpan::toned("!", Tone::Warning)]];
        assert_eq!(
            tab_strip(&warning, 0, TabStyle::Plain, 8).spans[1].tone,
            Tone::Warning
        );
        assert!(tab_strip(&labels, 0, TabStyle::Plain, 0).spans.is_empty());
    }

    #[test]
    fn focus_gutter_is_reserved_only_for_focusable_rows() {
        use crate::{
            HostSlot, ResponsiveScenes, SceneBounds, SceneLine, SceneSnapshot, SurfaceContribution,
            SurfaceKind, TuiBrokerService, TuiOwner,
        };
        for focusable in [false, true] {
            let broker = TuiBrokerService::new();
            let scene = SceneSnapshot {
                bounds: SceneBounds {
                    min_width: 1,
                    preferred_width: 30,
                    min_height: 1,
                    max_height: 20,
                },
                callbacks: vec![SceneCallback {
                    handler: InputHandlerId(1),
                    enabled: true,
                    focusable,
                }],
                header: vec![],
                footer: vec![],
                blocks: vec![
                    SceneBlock::Line(SceneLine {
                        spans: vec![SceneSpan::plain("open")],
                        callback: Some(InputHandlerId(1)),
                    }),
                    SceneBlock::Paragraph(vec![SceneSpan::plain(
                        "a paragraph long enough to wrap differently in a gutter",
                    )]),
                ],
            };
            broker
                .sync_owner(
                    TuiOwner::native("slot"),
                    vec![SurfaceContribution {
                        stable_id: "slot".into(),
                        author_order: 0,
                        kind: SurfaceKind::HostSlot {
                            slot: HostSlot::AboveComposer,
                        },
                        scenes: Some(ResponsiveScenes {
                            wide: scene,
                            narrow: None,
                            tiny: None,
                        }),
                    }],
                )
                .unwrap();
            let prepared = broker.prepare(30, 24, 0, crate::HostFrame::default());
            let surface = &prepared.surfaces[0];
            let gutter = if focusable { MARKER_WIDTH } else { 0 };
            assert_eq!(surface.content.rows[0].area.x, surface.area.x + gutter);
            assert_eq!(
                usize::from(surface.area.height),
                surface.content.rows.len(),
                "measured at the width it is drawn"
            );
            let marker = surface.content.marker;
            assert_eq!(marker.is_some(), focusable);
            assert!(marker.is_none_or(|marker| !marker.focused && marker.area.x == surface.area.x));
        }
    }

    #[test]
    fn focus_marker_keeps_clear_of_borders_and_rules() {
        use crate::{PanelRole, SceneBounds, SceneLine, SceneSnapshot, SurfaceKind};
        let scene = SceneSnapshot {
            bounds: SceneBounds {
                min_width: 1,
                preferred_width: 30,
                min_height: 1,
                max_height: 10,
            },
            callbacks: vec![SceneCallback {
                handler: InputHandlerId(1),
                enabled: true,
                focusable: true,
            }],
            header: vec![],
            footer: vec![],
            blocks: vec![SceneBlock::Line(SceneLine {
                spans: vec![SceneSpan::plain("open")],
                callback: Some(InputHandlerId(1)),
            })],
        };
        let area = SceneRect {
            x: 10,
            y: 0,
            width: 40,
            height: 12,
        };
        for kind in [
            SurfaceKind::Overlay { modal: true },
            SurfaceKind::Panel {
                role: PanelRole::Inspection,
                fill_height: true,
            },
        ] {
            // Chrome, a blank column, the marker, a space, then the row.
            assert_eq!(kind.row_area(&scene, area).x, area.x + 4, "{kind:?}");
        }
        let calm = SceneSnapshot {
            callbacks: vec![],
            ..scene
        };
        let overlay = SurfaceKind::Overlay { modal: true };
        assert_eq!(
            overlay.row_area(&calm, area),
            overlay.content_area(area),
            "without focusable rows the content keeps its padding"
        );
    }

    #[test]
    fn tables_links_and_tabs_are_validated() {
        let scene = |block: SceneBlock| super::super::SceneSnapshot {
            bounds: super::super::SceneBounds {
                min_width: 1,
                preferred_width: 20,
                min_height: 1,
                max_height: 10,
            },
            callbacks: vec![],
            header: vec![],
            footer: vec![],
            blocks: vec![block],
        };
        let valid = |block| super::super::validation::validate_scene("s", &scene(block)).is_ok();
        let linked = |link: &str| {
            SceneBlock::Paragraph(vec![SceneSpan {
                link: Some(link.into()),
                ..SceneSpan::plain("docs")
            }])
        };
        assert!(valid(linked("https://example.com/docs")));
        assert!(valid(linked("mailto:help@example.com")));
        for link in [
            "javascript:alert(1)",
            "https://",
            "example.com",
            "https://a.b/\x1b]8",
        ] {
            assert!(!valid(linked(link)), "{link}");
        }
        let mut uneven = table(&[(ColumnWidth::Fill, Align::Start)], &[&["a"]]);
        assert!(valid(SceneBlock::Table(uneven.clone())));
        uneven.rows[0].cells.push(vec![]);
        assert!(!valid(SceneBlock::Table(uneven)));
        let mut undeclared = table(&[(ColumnWidth::Fill, Align::Start)], &[&["a"]]);
        undeclared.rows[0].callback = Some(InputHandlerId(9));
        assert!(!valid(SceneBlock::Table(undeclared)));
        assert!(!valid(SceneBlock::Table(table(&[], &[]))));
    }

    #[test]
    fn progress_validation_accepts_unknown_but_rejects_invalid_known_totals() {
        for (current, total, valid) in [
            (42, None, true),
            (0, Some(0), false),
            (2, Some(1), false),
            (1, Some(1), true),
        ] {
            let scene = super::super::SceneSnapshot {
                bounds: super::super::SceneBounds {
                    min_width: 1,
                    preferred_width: 20,
                    min_height: 1,
                    max_height: 10,
                },
                callbacks: vec![],
                header: vec![],
                footer: vec![],
                blocks: vec![SceneBlock::Progress {
                    label: vec![],
                    current,
                    total,
                }],
            };
            assert_eq!(
                super::super::validation::validate_scene("progress", &scene).is_ok(),
                valid
            );
        }
    }
}
