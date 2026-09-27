use super::{
    BTreeMap, BrokerState, ControlEvent, Emphasis, FocusTarget, InputHandlerId, InputKey,
    PointerAction, PreparedSurface, SceneBlock, SceneControl, SceneRect, SceneSpan, SurfaceFocus,
    Tone, TuiInput, UnicodeWidthStr,
};

/// Shared drawing and input geometry, prepared once for the current viewport.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PreparedContent {
    pub rows: Vec<PreparedRow>,
    pub cursor: Option<SceneRect>,
    /// Cells of each selected tab and list item and of the focused row handler,
    /// drawn with the selection background.
    pub selections: Vec<SceneRect>,
    pub(super) hits: Vec<Hit>,
    pub(super) targets: Vec<(InputHandlerId, Option<String>)>,
    body: SceneRect,
    body_height: usize,
    /// The body row that reveals each focusable row handler or control.
    body_targets: Vec<(SurfaceFocus, usize)>,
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

/// Lay out padded tab widths with one-column gaps, keeping the selected tab visible.
#[must_use]
pub fn tab_positions(widths: &[u16], available: u16, selected: usize) -> Vec<TabPosition> {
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
    focused_row: Option<usize>,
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
    /// Columns `(start, width)` of the selected tab or list item in this row.
    selection: Option<(u16, u16)>,
    focus_anchor: bool,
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

    fn control(mut self, control: &SceneControl, width: u16, item: Option<String>) -> Self {
        self.hits.push(Hit {
            area: SceneRect {
                width,
                height: 1,
                ..SceneRect::default()
            },
            handler: control.handler,
            control: Some(control.id.clone()),
            item,
            text_start: None,
        });
        self
    }
}

pub(super) fn block_control(block: &SceneBlock) -> Option<&SceneControl> {
    match block {
        SceneBlock::Tabs { control, .. }
        | SceneBlock::TextField { control, .. }
        | SceneBlock::SelectList { control, .. }
        | SceneBlock::Action { control, .. } => Some(control),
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
        None => kept.push(SceneSpan {
            text: "…".into(),
            ..spans[0].clone()
        }),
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
            kept.push(SceneSpan {
                style: span.style,
                text,
                tone: span.tone,
                emphasis: span.emphasis,
            });
        }
    }
    (kept, cut)
}

fn emphasized(spans: &[SceneSpan], selected: bool) -> Vec<SceneSpan> {
    spans
        .iter()
        .map(|span| {
            let mut span = span.clone();
            if selected {
                span.tone = Tone::Accent;
                span.emphasis = Emphasis::Bold;
            }
            span
        })
        .collect()
}

fn prepare_rows(
    blocks: &[SceneBlock],
    columns: u16,
    state: &mut SurfaceState,
    focused: Option<&str>,
    markdown: Option<super::MarkdownRenderer>,
) -> Vec<Row> {
    let mut rows = Vec::new();
    for block in blocks {
        match block {
            SceneBlock::AlignedRow { left, right } => {
                let right = clip(right, usize::from(columns));
                let right_width = width(&right);
                let mut left = clip(
                    left,
                    usize::from(columns).saturating_sub(right_width + usize::from(right_width > 0)),
                );
                left.push(SceneSpan::plain(" ".repeat(
                    usize::from(columns).saturating_sub(width(&left) + right_width),
                )));
                left.extend(right);
                rows.push(Row::text(left));
            }
            SceneBlock::Tabs {
                control,
                items,
                selected,
            } => rows.push(tab_row(control, items, selected, columns)),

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

            SceneBlock::SelectList {
                control,
                items,
                selected,
                height,
            } => rows.extend(list_rows(
                control,
                items,
                selected.as_deref(),
                *height,
                columns,
            )),

            SceneBlock::Action { control, label } => {
                let mut spans = vec![SceneSpan::plain("[ ")];
                spans.extend(emphasized(label, focused == Some(control.id.as_str())));
                spans.push(SceneSpan::plain(" ]"));
                let hit_width = u16::try_from(width(&spans)).unwrap_or(columns).min(columns);
                rows.push(Row::text(spans).control(control, hit_width, None));
            }
            SceneBlock::Line(line) => {
                rows.push(Row::text(line.spans.clone()).callback(line.callback, columns));
            }
            SceneBlock::Paragraph(spans) => rows.extend(paragraph_rows(spans, columns)),
            SceneBlock::Markdown(source) => rows.extend(markdown_rows(source, columns, markdown)),
            SceneBlock::List(lines) => {
                for line in lines {
                    let mut row = Row::text(vec![SceneSpan::plain("• ")]);
                    row.spans.extend(line.spans.clone());
                    rows.push(row.callback(line.callback, columns));
                }
            }
            SceneBlock::KeyValue { key, value } => {
                let mut spans = key.clone();
                spans.push(SceneSpan::plain(": "));
                spans.extend(value.clone());
                rows.push(Row::text(spans));
            }
            SceneBlock::Progress {
                label,
                current,
                total,
            } => {
                let mut row = Row::text(progress_spans(label, *current, *total, columns));
                row.indeterminate = total.is_none() && columns > 0;
                rows.push(row);
            }
            SceneBlock::ActivityCalendar { days } => {
                rows.extend(activity_calendar_rows(days, columns));
            }

            SceneBlock::Divider => rows.push(Row::text(vec![SceneSpan::plain(
                "─".repeat(usize::from(columns)),
            )])),
            SceneBlock::Spacer(height) => rows.extend((0..*height).map(|_| Row::default())),
        }
    }
    rows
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
    spans.push(SceneSpan {
        style: None,
        text: "━".repeat(filled),
        tone: Tone::Accent,
        emphasis: Emphasis::Plain,
    });
    spans.push(SceneSpan {
        style: None,
        text: "─".repeat(bar_width - filled),
        tone: Tone::Muted,
        emphasis: Emphasis::Plain,
    });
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
        if let Some(last) = row.last_mut().filter(|last| {
            last.tone == span.tone && last.emphasis == span.emphasis && last.style == span.style
        }) {
            last.text.push_str(text);
        } else {
            row.push(SceneSpan {
                style: span.style,
                text: text.into(),
                tone: span.tone,
                emphasis: span.emphasis,
            });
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

fn activity_calendar_rows(days: &[super::ActivityDay], columns: u16) -> Vec<Row> {
    super::activity_calendar_lines(days, columns)
        .into_iter()
        .map(Row::text)
        .collect()
}

fn tab_row(
    control: &SceneControl,
    items: &[super::SceneItem],
    selected: &str,
    columns: u16,
) -> Row {
    let selected_index = items
        .iter()
        .position(|item| item.id == selected)
        .unwrap_or(0);
    let widths = items
        .iter()
        .map(|item| u16::try_from(width(&item.label).saturating_add(2)).unwrap_or(u16::MAX))
        .collect::<Vec<_>>();
    let mut row = Row::default();
    for position in tab_positions(&widths, columns, selected_index) {
        let item = &items[position.index];
        let chosen = item.id == selected;
        if chosen {
            row.selection = Some((position.start, position.width));
        }
        let spans = emphasized(&item.label, chosen);
        let mut label = vec![SceneSpan::plain(" ")];
        label.extend(clip(&spans, usize::from(position.width).saturating_sub(2)));
        label.push(SceneSpan::plain(" "));
        let mut label = clip(&label, usize::from(position.width));
        let padding = usize::from(position.width).saturating_sub(width(&label));
        label.push(SceneSpan::plain(" ".repeat(padding)));
        row.spans.extend(label);
        row.hits.push(Hit {
            area: SceneRect {
                x: position.start,
                width: position.width,
                height: 1,
                ..SceneRect::default()
            },
            handler: control.handler,
            control: Some(control.id.clone()),
            item: Some(item.id.clone()),
            text_start: None,
        });
        if position.start.saturating_add(position.width) < columns {
            row.spans.push(SceneSpan::plain(" "));
        }
    }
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
        vec![SceneSpan {
            style: None,
            text: placeholder.into(),
            tone: Tone::Muted,
            emphasis: Emphasis::Plain,
        }]
    } else {
        vec![SceneSpan::plain(&field.value[field.start..])]
    };
    // The value scrolls with its cursor, so its cut edge carries no ellipsis.
    spans.extend(truncate(&shown, usize::from(available)).0);
    let mut row = Row::text(spans).control(control, columns, None);
    row.hits[0].area.x = prefix;
    row.hits[0].area.width = available;
    row.hits[0].text_start = Some(field.start);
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

fn list_rows(
    control: &SceneControl,
    items: &[super::SceneItem],
    selected: Option<&str>,
    height: u16,
    columns: u16,
) -> Vec<Row> {
    let mut rows = Vec::new();
    let index = selected
        .as_ref()
        .and_then(|id| items.iter().position(|item| &item.id == id))
        .unwrap_or(0);
    let start = index.saturating_add(1).saturating_sub(usize::from(height));
    for item in items.iter().skip(start).take(usize::from(height)) {
        let selected = selected == Some(item.id.as_str());
        let mut spans = vec![SceneSpan::plain(if selected { "› " } else { "  " })];
        spans.extend(emphasized(&item.label, selected));
        let mut row = Row::text(spans).control(control, columns, Some(item.id.clone()));
        row.focus_anchor = selected;
        row.selection = selected.then_some((0, columns));
        rows.push(row);
    }
    for _ in items.len().min(usize::from(height))..usize::from(height) {
        rows.push(Row::default());
    }

    rows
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
        let focused = match &self.input.focus {
            Some(FocusTarget::Surface { generation, .. }) => Some(*generation),
            _ => None,
        };
        for surface in surfaces.iter_mut().chain(&mut self.input.prepared) {
            surface.focused = focused == Some(surface.generation);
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
    let area = surface.content_area();
    state.refreshed = state.generation != Some(surface.generation);
    state.generation = Some(surface.generation);
    if state.refreshed {
        state.fields.retain(|id, _| surface.scene.header.iter().chain(&surface.scene.blocks).chain(&surface.scene.footer).any(|block| {
            matches!(block, SceneBlock::TextField { control, .. } if &control.id == id)
        }));
    }
    let header = prepare_rows(
        &surface.scene.header,
        area.width,
        state,
        focused_control,
        markdown,
    );
    let body = prepare_rows(
        &surface.scene.blocks,
        area.width,
        state,
        focused_control,
        markdown,
    );
    let footer = prepare_rows(
        &surface.scene.footer,
        area.width,
        state,
        focused_control,
        markdown,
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
    state.update_viewport(
        area,
        body.len(),
        body_height,
        focus.and_then(|focus| content.body_row(focus)),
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
        content.place_row(
            row,
            SceneRect {
                y: area.y + u16::try_from(index).unwrap_or(0),
                height: 1,
                ..area
            },
            focus,
        );
    }
    content
}

impl PreparedContent {
    fn place_row(&mut self, mut row: Row, area: SceneRect, focus: Option<&SurfaceFocus>) {
        self.rows.push(PreparedRow {
            area,
            spans: clip(&row.spans, usize::from(area.width)),
            indeterminate: row.indeterminate,
        });
        let focused_row = matches!(focus, Some(SurfaceFocus::Handler(_)))
            && focus.is_some_and(|focus| row.hits.iter().any(|hit| hit.addresses(focus)));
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
        if let Some((x, width)) = row.selection.or(focused_row.then_some((0, area.width))) {
            self.selections.push(SceneRect {
                x: area.x + x,
                width,
                ..area
            });
        }
    }

    fn index_body_targets(&mut self, body: &[Row]) {
        for (index, row) in body.iter().enumerate() {
            for hit in &row.hits {
                if let Some((_, anchor)) = self
                    .body_targets
                    .iter_mut()
                    .find(|(focus, _)| hit.addresses(focus))
                {
                    if row.focus_anchor {
                        *anchor = index;
                    }
                } else {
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
    fn update_viewport(
        &mut self,
        area: SceneRect,
        body_rows: usize,
        body_height: usize,
        focused_row: Option<usize>,
    ) {
        if self.viewport != (area.width, area.height) || self.focused_row != focused_row {
            if let Some(index) = focused_row {
                if index < self.scroll {
                    self.scroll = index;
                }
                if index >= self.scroll + body_height {
                    self.scroll = index.saturating_add(1).saturating_sub(body_height);
                }
            }
            self.viewport = (area.width, area.height);
            self.focused_row = focused_row;
        }
        self.scroll = self.scroll.min(body_rows.saturating_sub(body_height));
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
            .header
            .iter()
            .chain(&surface.scene.blocks)
            .chain(&surface.scene.footer)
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
            } => selection(id, items, Some(selected), input, hit, false),
            SceneBlock::SelectList {
                items, selected, ..
            } => selection(id, items, selected.as_deref(), input, hit, true),
            SceneBlock::Action { .. }
                if matches!(
                    input,
                    TuiInput::Key {
                        key: InputKey::Enter | InputKey::Character(' '),
                        ..
                    } | TuiInput::Pointer {
                        action: PointerAction::Down,
                        button: 1,
                        ..
                    }
                ) =>
            {
                ControlInput::Event(ControlEvent::Activate {
                    control: id.clone(),
                    item: None,
                })
            }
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
        let Some(index) = surface.content.body_row(&focus) else {
            return;
        };
        if index < state.scroll {
            state.scroll = index;
        }
        if index >= state.scroll + usize::from(surface.content.body.height) {
            state.scroll = index
                .saturating_add(1)
                .saturating_sub(usize::from(surface.content.body.height));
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
    items: &[super::SceneItem],
    selected: Option<&str>,
    input: &TuiInput,
    hit: Option<&Hit>,
    activate: bool,
) -> ControlInput {
    let index = items
        .iter()
        .position(|item| Some(item.id.as_str()) == selected)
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
        TuiInput::Key {
            key: InputKey::Enter,
            ..
        } if activate => {
            return ControlInput::Event(ControlEvent::Activate {
                control: id.into(),
                item: items.get(index).map(|item| item.id.clone()),
            });
        }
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
                style: None,
                text: "e".into(),
                tone: Tone::Accent,
                emphasis: Emphasis::Bold,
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
            style: None,
            text: "ab鳥e\u{301}👩‍💻\nnext".into(),
            tone: Tone::Accent,
            emphasis: Emphasis::Bold,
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
                style: None,
                text: "ab".into(),
                tone: Tone::Accent,
                emphasis: Emphasis::Bold,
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
