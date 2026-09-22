use super::{
    BTreeMap, BrokerState, ControlEvent, Emphasis, FocusTarget, InputHandlerId, InputKey,
    PointerAction, PreparedSurface, SceneBlock, SceneControl, SceneRect, SceneSpan, Tone, TuiInput,
    UnicodeWidthStr,
};

/// Shared drawing and input geometry, prepared once for the current viewport.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PreparedContent {
    pub rows: Vec<PreparedRow>,
    pub cursor: Option<SceneRect>,
    pub(super) hits: Vec<Hit>,
    pub(super) targets: Vec<(InputHandlerId, Option<String>)>,
    body: SceneRect,
    body_height: usize,
    body_targets: Vec<(String, usize)>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PreparedRow {
    pub area: SceneRect,
    pub spans: Vec<SceneSpan>,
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
    hits: Vec<Hit>,
    cursor: Option<u16>,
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

fn clip(spans: &[SceneSpan], limit: usize) -> Vec<SceneSpan> {
    use unicode_segmentation::UnicodeSegmentation as _;
    let mut remaining = limit;
    let mut exhausted = false;
    spans
        .iter()
        .filter_map(|span| {
            let mut result = span.clone();
            result.text = span
                .text
                .graphemes(true)
                .take_while(|grapheme| {
                    let columns = grapheme.width();
                    if exhausted || columns > remaining {
                        exhausted = true;
                        return false;
                    }
                    remaining -= columns;
                    true
                })
                .collect();
            (!result.text.is_empty()).then_some(result)
        })
        .collect()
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
                rows.push(Row::text(progress_spans(label, *current, *total, columns)));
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
        let mut spans = vec![SceneSpan::plain(format!("⋯ {current} "))];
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
        text: "━".repeat(filled),
        tone: Tone::Accent,
        emphasis: Emphasis::Plain,
    });
    spans.push(SceneSpan {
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
        if let Some(last) = row
            .last_mut()
            .filter(|last| last.tone == span.tone && last.emphasis == span.emphasis)
        {
            last.text.push_str(text);
        } else {
            row.push(SceneSpan {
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
/// A cluster crossing a style boundary takes the style of its first scalar.
/// The measuring caller need not allocate rows or individual grapheme strings.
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
    let mut span_index = 0;
    let mut span_end = spans.first().map_or(0, |span| span.text.len());
    let mut row = 0;
    let mut occupied = 0;
    for (offset, grapheme) in text.grapheme_indices(true) {
        while offset >= span_end {
            span_index += 1;
            span_end += spans[span_index].text.len();
        }
        if grapheme == "\n" || grapheme == "\r\n" {
            row += 1;
            occupied = 0;
            continue;
        }
        // An indivisible wide grapheme cannot fit a one-column allocation.
        let grapheme = if grapheme.width() > usize::from(columns) {
            "�"
        } else {
            grapheme
        };
        let size = grapheme.width();
        if occupied + size > usize::from(columns) {
            row += 1;
            occupied = 0;
        }
        emit(row, grapheme, &spans[span_index]);
        occupied += size;
    }
    row + 1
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
        let spans = emphasized(&item.label, item.id == selected);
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
            text: placeholder.into(),
            tone: Tone::Muted,
            emphasis: Emphasis::Plain,
        }]
    } else {
        vec![SceneSpan::plain(&field.value[field.start..])]
    };
    spans.extend(clip(&shown, usize::from(available)));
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
            let focus = match &self.input.focus {
                Some(FocusTarget::Surface {
                    generation,
                    control,
                    ..
                }) if *generation == surface.generation => control.as_deref(),
                _ => None,
            };
            let state = self
                .input
                .controls
                .entry((surface.owner.clone(), surface.stable_id.clone()))
                .or_default();
            surface.content = prepare(surface, state, focus);
        }
        self.input.prepared = surfaces.to_vec();
        self.reconcile_input();
        if previous_focus != self.input.focus {
            self.reveal_focus();
            for surface in surfaces.iter_mut() {
                if let Some(FocusTarget::Surface {
                    generation,
                    control,
                    ..
                }) = &self.input.focus
                    && *generation == surface.generation
                    && let Some(state) = self
                        .input
                        .controls
                        .get_mut(&(surface.owner.clone(), surface.stable_id.clone()))
                {
                    surface.content = prepare(surface, state, control.as_deref());
                }
            }
            self.input.prepared = surfaces.to_vec();
        }
    }
}

fn prepare(
    surface: &PreparedSurface,
    state: &mut SurfaceState,
    focus: Option<&str>,
) -> PreparedContent {
    let area = surface.content_area();
    state.refreshed = state.generation != Some(surface.generation);
    state.generation = Some(surface.generation);
    if state.refreshed {
        state.fields.retain(|id, _| surface.scene.header.iter().chain(&surface.scene.blocks).chain(&surface.scene.footer).any(|block| {
            matches!(block, SceneBlock::TextField { control, .. } if &control.id == id)
        }));
    }
    let header = prepare_rows(&surface.scene.header, area.width, state, focus);
    let body = prepare_rows(&surface.scene.blocks, area.width, state, focus);
    let footer = prepare_rows(&surface.scene.footer, area.width, state, focus);
    let [header_area, body_area, footer_area] = split_viewport(
        area,
        u16::try_from(header.len()).unwrap_or(u16::MAX),
        u16::try_from(footer.len()).unwrap_or(u16::MAX),
    );
    let header_height = usize::from(header_area.height);
    let footer_height = usize::from(footer_area.height);
    let body_height = usize::from(body_area.height);
    state.update_viewport(area, &body, body_height, focus);
    let mut content = PreparedContent {
        body: body_area,
        body_height: body.len(),
        ..PreparedContent::default()
    };
    content.index_body_controls(&body);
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
    for (index, mut row) in visible {
        let y = area.y + u16::try_from(index).unwrap_or(0);
        let row_area = SceneRect {
            y,
            height: 1,
            ..area
        };
        content.rows.push(PreparedRow {
            area: row_area,
            spans: clip(&row.spans, usize::from(area.width)),
        });
        for hit in &mut row.hits {
            hit.area.x += area.x;
            hit.area.y = y;
        }
        content.hits.extend(row.hits);
        if let Some(x) = row.cursor {
            content.cursor = Some(SceneRect {
                x: area.x + x,
                y,
                width: 1,
                height: 1,
            });
        }
    }
    content.targets.retain(|(handler, control)| {
        control.is_some()
            || content
                .hits
                .iter()
                .any(|hit| hit.handler == *handler && hit.control.is_none())
    });
    content
}

impl PreparedContent {
    fn index_body_controls(&mut self, body: &[Row]) {
        for (index, row) in body.iter().enumerate() {
            for hit in &row.hits {
                if let Some(id) = &hit.control {
                    if let Some((_, anchor)) = self
                        .body_targets
                        .iter_mut()
                        .find(|(control, _)| control == id)
                    {
                        if row.focus_anchor {
                            *anchor = index;
                        }
                    } else {
                        self.body_targets.push((id.clone(), index));
                    }
                }
            }
        }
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
        body: &[Row],
        body_height: usize,
        focus: Option<&str>,
    ) {
        let focused_row = focus.and_then(|id| {
            body.iter()
                .enumerate()
                .filter(|(_, row)| {
                    row.hits
                        .iter()
                        .any(|hit| hit.control.as_deref() == Some(id))
                })
                .max_by_key(|(_, row)| row.focus_anchor)
                .map(|(index, _)| index)
        });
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
        self.scroll = self.scroll.min(body.len().saturating_sub(body_height));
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
        let Some(FocusTarget::Surface {
            owner,
            generation,
            control: Some(control),
            ..
        }) = &self.input.focus
        else {
            return;
        };
        let Some(surface) = self
            .input
            .prepared
            .iter()
            .find(|surface| surface.generation == *generation)
        else {
            return;
        };
        let Some(state) = self
            .input
            .controls
            .get_mut(&(owner.clone(), surface.stable_id.clone()))
        else {
            return;
        };
        let Some(index) = surface
            .content
            .body_targets
            .iter()
            .find_map(|(id, index)| (id == control).then_some(*index))
        else {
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
        assert!(unknown.starts_with("⋯ 42 "));
        assert!(!unknown.contains('%'));
        assert!(progress_spans(&label, 0, None, 0).is_empty());
    }

    #[test]
    fn paragraphs_wrap_graphemes_and_keep_style() {
        let spans = [SceneSpan {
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
        assert_eq!(text(&clip(&[SceneSpan::plain("👩‍💻x")], 2)), "👩‍💻");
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
