use crate::ui::hyperlink::LineLinks;
use std::{
    collections::HashMap,
    collections::hash_map::DefaultHasher,
    hash::{Hash, Hasher},
    ops::Range,
    sync::Arc,
};

use ratatui::{
    layout::{Alignment, Rect},
    text::{Line, Span},
};

use crate::{
    app::App,
    state::{
        SelectionSnapshot, TranscriptExpansion, TranscriptSelectionSection,
        TranscriptSelectionSegment, Turn, TurnRole,
    },
    ui::{splash::startup_splash_transcript_lines, theme},
};

use super::{
    RenderedSegment, STARTUP_SPLASH_MESSAGE_GAP_ROWS, VISIBLE_OVERSCAN_ROWS,
    cell::ThinkingState,
    tool::ToolOutputMode,
    turn::{
        PartsRenderCache, render_active_thinking_segment, render_live_parts_segments_with_cache,
        render_turn_segments,
    },
};

#[derive(Debug, Default)]
pub(crate) struct TranscriptRenderCache {
    epoch: Option<TranscriptCacheEpoch>,
    progressing: Option<CachedTranscriptSegments>,
    current_layout: Option<CachedTranscriptLayout>,
    // Normal history survives expansion; the full-session copy lives only while expanded.
    committed: Option<CachedTranscriptPart>,
    full_session: Option<CachedTranscriptPart>,
    segments: HashMap<TranscriptSegmentKey, RenderedSegment>,
    // A turn owns either its whole part range or its current inline-delimited slices.
    turns: HashMap<(usize, usize, usize), (u64, PartsRenderCache)>,
    inline_active: bool,
    history_start: usize,
    live: PartsRenderCache,
    #[cfg(test)]
    committed_preview_render_key: Option<TranscriptRenderKey>,
    #[cfg(test)]
    committed_full_render_key: Option<TranscriptRenderKey>,
    #[cfg(test)]
    committed_preview_render_count: usize,
    #[cfg(test)]
    committed_full_render_count: usize,

    #[cfg(test)]
    committed_segment_visits: usize,

    #[cfg(test)]
    progressing_segment_render_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TranscriptCacheEpoch {
    session_scope: u64,
    width: u16,
    transcript_generation: u64,
    progressing_generation: u64,
    theme_revision: u64,
    view: TranscriptExpansion,
}

#[derive(Debug, Clone)]
pub(crate) struct PreparedTranscriptViewport {
    pub(crate) total_height: usize,
    pub(crate) first_line: usize,
    pub(crate) visible_lines: Vec<Line<'static>>,
    pub(crate) pending_headers: Vec<usize>,
    pub(crate) annotations: Vec<LineLinks>,
    layout: Arc<ChainedTranscriptLayout>,
}

impl PreparedTranscriptViewport {
    pub(crate) fn selection_snapshot(&self, area: Rect) -> SelectionSnapshot {
        SelectionSnapshot::from_transcript_sections(
            area,
            self.first_line,
            self.total_height,
            self.layout.selection_sections(),
        )
    }

    pub(crate) fn inline_placements(
        &self,
        area: Rect,
    ) -> Vec<(
        mimir_plugin::ContributionGeneration,
        mimir_plugin::SceneRect,
    )> {
        let viewport_end = self.first_line.saturating_add(usize::from(area.height));
        self.layout
            .inline_ranges
            .iter()
            .filter(|(_, range)| range.start >= self.first_line && range.start < viewport_end)
            .filter_map(|(generation, range)| {
                let y = u16::try_from(range.start - self.first_line).ok()?;
                let height = u16::try_from(range.end.min(viewport_end) - range.start).ok()?;
                (height > 0).then_some((
                    *generation,
                    mimir_plugin::SceneRect {
                        x: area.x,
                        y: area.y.saturating_add(y),
                        width: area.width,
                        height,
                    },
                ))
            })
            .collect()
    }
    #[cfg(test)]
    pub(super) fn selection_descriptor_ptrs(&self) -> Vec<usize> {
        self.layout
            .sections
            .iter()
            .map(|section| section.layout.selection_segments.as_ptr() as usize)
            .collect()
    }
}

#[derive(Debug, Clone)]
struct CachedTranscriptSegments {
    key: TranscriptRenderKey,
    segments: Vec<RenderedSegment>,

    active_thinking_segment: Option<usize>,
}

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
struct TranscriptRenderKey {
    session_scope: u64,

    width: u16,
    generation: u64,
    thinking_elapsed_secs: Option<u64>,
    output_mode: ToolOutputMode,

    theme_revision: u64,
}

#[derive(Debug, Clone)]
struct CachedTranscriptLayout {
    key: TranscriptLayoutKey,
    layout: Arc<ChainedTranscriptLayout>,
}

#[derive(Debug, Clone)]
struct CachedTranscriptPart {
    key: TranscriptLayoutKey,
    layout: Arc<TranscriptLayout>,
    content_present: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TranscriptLayoutKey {
    view: TranscriptLayoutView,
    session_scope: u64,
    width: u16,
    transcript_generation: u64,
    progressing_generation: u64,
    thinking_elapsed_secs: Option<u64>,
    has_live_parts: bool,
    splash_signature: u64,
    workflow_signature: Option<u64>,

    theme_revision: u64,
}

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
enum TranscriptLayoutView {
    Normal,
    LatestAssistant,
    FullSession,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum TranscriptSegmentKey {
    StartupSplash {
        width: u16,
        signature: u64,
        theme_revision: u64,
    },

    Header {
        view: TranscriptLayoutView,
        width: u16,
        theme_revision: u64,
    },
    Blank {
        rows: usize,
    },
    NoResponse {
        width: u16,
        theme_revision: u64,
    },
}

#[derive(Debug, Clone)]
struct ChainedTranscriptLayout {
    sections: Arc<[TranscriptLayoutSection]>,
    selection_sections: Arc<[TranscriptSelectionSection]>,
    total_height: usize,

    inline_ranges: Arc<[(mimir_plugin::ContributionGeneration, Range<usize>)]>,
}

#[derive(Debug, Clone)]
struct TranscriptLayoutSection {
    start: usize,
    layout: Arc<TranscriptLayout>,
}

#[derive(Debug, Clone)]
struct TranscriptLayout {
    segments: Arc<[TranscriptLayoutSegment]>,
    selection_segments: Arc<[TranscriptSelectionSegment]>,
    total_height: usize,

    active_thinking_range: Option<Range<usize>>,
    pending_headers: Arc<[usize]>,
}

#[derive(Debug, Clone)]
struct TranscriptLayoutSegment {
    start: usize,
    lines: Arc<[Line<'static>]>,
    annotations: Arc<[LineLinks]>,
}

struct TranscriptAssembly {
    segments: Vec<RenderedSegment>,
    inline_ranges: Vec<(mimir_plugin::ContributionGeneration, Range<usize>)>,
    content_present: bool,
}

impl TranscriptAssembly {
    fn new(segments: Vec<RenderedSegment>, content_present: bool) -> Self {
        Self {
            segments,
            inline_ranges: Vec::new(),
            content_present,
        }
    }

    fn append(
        &mut self,
        rendered: impl IntoIterator<Item = RenderedSegment>,
        separator: &RenderedSegment,
    ) {
        let mut rendered = rendered
            .into_iter()
            .filter(|segment| !segment.lines.is_empty())
            .peekable();
        if rendered.peek().is_none() {
            return;
        }
        if self.content_present {
            self.segments.push(separator.clone());
        }
        self.segments.extend(rendered);
        self.content_present = true;
    }

    fn append_separated(
        &mut self,
        rendered: impl IntoIterator<Item = RenderedSegment>,
        separator: &RenderedSegment,
    ) {
        for segment in rendered {
            self.append([segment], separator);
        }
    }

    fn append_surface(
        &mut self,
        surface: &mimir_plugin::PreparedSurface,
        separator: &RenderedSegment,
    ) {
        let height = usize::from(surface.area.height);
        if height == 0 {
            return;
        }
        if self.content_present {
            self.segments.push(separator.clone());
        }
        let mut lines = vec![Line::default(); height];
        let origin = surface.content_area().y;
        for row in &surface.content.rows {
            let index = usize::from(row.area.y.saturating_sub(origin));
            if let Some(line) = lines.get_mut(index) {
                *line = crate::ui::scenes::scene_row(row);
            }
        }
        let start = self
            .segments
            .iter()
            .map(|segment| segment.lines.len())
            .sum::<usize>();
        self.segments.push(lines.into());
        self.inline_ranges
            .push((surface.generation, start..start.saturating_add(height)));
        self.content_present = true;
    }

    fn insert_after_first(&mut self, segment: RenderedSegment) {
        let height = segment.lines.len();
        self.segments.insert(1, segment);
        for (_, range) in &mut self.inline_ranges {
            range.start = range.start.saturating_add(height);
            range.end = range.end.saturating_add(height);
        }
    }

    fn finish(self) -> Arc<ChainedTranscriptLayout> {
        Arc::new(ChainedTranscriptLayout::new_with_inline_ranges(
            [Arc::new(TranscriptLayout::from_line_segments(
                self.segments,
            ))],
            self.inline_ranges,
        ))
    }
}

impl TranscriptRenderCache {
    /// Prepare the existing render cache off the UI thread when restoring history.
    pub(crate) fn for_history(
        session_id: &str,
        state: &crate::state::AppState,
        width: u16,
    ) -> Self {
        let session_scope = session_scope(session_id);
        let mut cache = Self {
            epoch: Some(TranscriptCacheEpoch {
                session_scope,
                width,
                transcript_generation: state.transcript_generation(),
                progressing_generation: state.progressing_generation(),
                theme_revision: theme::theme_revision(),
                view: TranscriptExpansion::None,
            }),
            ..Self::default()
        };
        cache.history_start = state.transcript.turns.len();
        cache.prepare_older_turns(state, width, 128);
        cache
    }

    fn prepare_older_turns(&mut self, state: &crate::state::AppState, width: u16, rows: usize) {
        let mut prepared_rows = 0;
        while self.history_start > 0 && prepared_rows < rows {
            self.history_start -= 1;
            let index = self.history_start;
            let turn = &state.transcript.turns[index];
            let segments = self.history_turn_segments(
                state.transcript.turn_render_version(index),
                (index, 0, turn.parts.len()),
                turn,
                width,
                ToolOutputMode::Preview,
                state.transcript.details(),
            );
            prepared_rows += segments
                .iter()
                .map(|segment| segment.lines.len())
                .sum::<usize>()
                + 1;
        }
        self.current_layout = None;
        self.committed = None;
    }

    pub(crate) fn prepare_history_window(&mut self, app: &mut App, width: u16, height: u16) {
        self.sync_epoch(app, width);
        if self.history_start == 0 || app.state.transcript_expansion() != TranscriptExpansion::None
        {
            return;
        }
        let top_requested = app.state.transcript.transcript_top_requested();
        let previous_height = self.total_height(app, width);
        app.state
            .update_transcript_scroll_dimensions(previous_height, height);
        let offset = app.state.transcript.transcript_scroll_offset();
        if !top_requested
            && offset >= usize::from(height)
            && previous_height >= usize::from(height).saturating_mul(2)
        {
            return;
        }
        self.prepare_older_turns(
            &app.state,
            width,
            if top_requested {
                usize::MAX
            } else {
                usize::from(height).saturating_mul(3).max(128)
            },
        );
        let total_height = self.total_height(app, width);
        let added = total_height.saturating_sub(previous_height);
        app.state
            .update_transcript_scroll_dimensions(total_height, height);
        app.state.view.text_selection.prepend_transcript_rows(added);
        let mut remaining = if top_requested { 0 } else { added };
        while remaining > 0 {
            let rows = u16::try_from(remaining).unwrap_or(u16::MAX);
            app.state.transcript.scroll_down(rows);
            remaining -= usize::from(rows);
        }
    }

    pub(super) fn viewport(
        &mut self,
        app: &App,
        width: u16,
        scroll_offset: usize,
        viewport_height: u16,
    ) -> PreparedTranscriptViewport {
        let layout = self.layout(app, width);
        let active_thinking =
            render_active_thinking_segment(app.state.transcript.progressing_parts(), width);
        PreparedTranscriptViewport {
            total_height: layout.total_height(),
            first_line: scroll_offset.min(layout.total_height()),
            visible_lines: layout.visible_lines(
                scroll_offset,
                viewport_height,
                active_thinking.as_deref(),
            ),
            pending_headers: layout.pending_headers(scroll_offset, viewport_height),
            annotations: layout.visible_links(scroll_offset, viewport_height),
            layout,
        }
    }

    pub(super) fn total_height(&mut self, app: &App, width: u16) -> usize {
        self.layout(app, width).total_height()
    }

    fn layout(&mut self, app: &App, width: u16) -> Arc<ChainedTranscriptLayout> {
        self.sync_epoch(app, width);
        let has_inline = !app.tui_broker().prepared_inline_surfaces().is_empty();
        let inline_active =
            has_inline && app.state.transcript_expansion() != TranscriptExpansion::LatestAssistant;
        if inline_active || (self.inline_active && !has_inline) {
            // Inline layouts are rebuilt from current surface geometry, but share body slices.
            self.current_layout = None;
            self.committed = None;
            self.full_session = None;
            if !inline_active {
                self.turns.retain(|&(index, start, end), _| {
                    start == 0 && end == app.state.transcript.turns[index].parts.len()
                });
            }
        }
        self.inline_active = has_inline;
        match app.state.transcript_expansion() {
            TranscriptExpansion::None if has_inline => {
                self.inline_layout(app, width, ToolOutputMode::Preview, false)
            }
            TranscriptExpansion::FullSession if has_inline => {
                self.inline_layout(app, width, ToolOutputMode::Full, true)
            }
            TranscriptExpansion::None => {
                self.standard_layout(app, width, TranscriptLayoutView::Normal)
            }
            TranscriptExpansion::LatestAssistant => self.latest_assistant_layout(app, width),
            TranscriptExpansion::FullSession => {
                self.standard_layout(app, width, TranscriptLayoutView::FullSession)
            }
        }
    }

    fn sync_epoch(&mut self, app: &App, width: u16) {
        let next = TranscriptCacheEpoch {
            session_scope: transcript_session_scope(app),
            width,
            transcript_generation: app.state.transcript_generation(),
            progressing_generation: app.state.progressing_generation(),
            theme_revision: theme::theme_revision(),
            view: app.state.transcript_expansion(),
        };
        let Some(current) = self.epoch else {
            self.epoch = Some(next);
            return;
        };

        if current.session_scope != next.session_scope {
            // A reopened session starts at its tail; the history window renders older turns on demand.
            self.history_start = app.state.transcript.turns.len();
        }
        self.history_start = self
            .history_start
            .min(app.state.transcript.turns.len().saturating_sub(1));
        if current.session_scope != next.session_scope
            || current.width != next.width
            || current.theme_revision != next.theme_revision
        {
            self.clear_rendered_entries();
        } else if current.transcript_generation != next.transcript_generation {
            self.retain_current_transcript_segments(app, next);
        }
        if current.view != next.view && next.view == TranscriptExpansion::None {
            self.release_expanded();
        }
        if current.progressing_generation != next.progressing_generation {
            self.progressing = None;
        }
        self.epoch = Some(next);
    }

    /// Closing expansion keeps normal layout and text, but drops full-mode renders.
    fn release_expanded(&mut self) {
        self.full_session = None;
        for (_, parts) in self.turns.values_mut() {
            parts.release(ToolOutputMode::Full);
        }
        self.live.release(ToolOutputMode::Full);
        self.segments.retain(|key, _| {
            !matches!(
                key,
                TranscriptSegmentKey::Header { .. } | TranscriptSegmentKey::NoResponse { .. }
            )
        });
    }

    fn clear_rendered_entries(&mut self) {
        self.progressing = None;
        self.current_layout = None;
        self.committed = None;
        self.full_session = None;
        self.segments.clear();
        self.turns.clear();
        self.live = PartsRenderCache::default();
    }

    fn retain_current_transcript_segments(&mut self, app: &App, epoch: TranscriptCacheEpoch) {
        let turns = &app.state.transcript.turns;
        self.turns.retain(|&(index, _, _), (version, _)| {
            turns.get(index).is_some()
                && *version == app.state.transcript.turn_render_version(index)
        });
        self.segments.retain(|key, _| match key {
            TranscriptSegmentKey::StartupSplash {
                width,
                theme_revision,
                ..
            }
            | TranscriptSegmentKey::Header {
                width,
                theme_revision,
                ..
            }
            | TranscriptSegmentKey::NoResponse {
                width,
                theme_revision,
            } => *width == epoch.width && *theme_revision == epoch.theme_revision,
            TranscriptSegmentKey::Blank { .. } => true,
        });
        self.current_layout = None;
        self.committed = None;
        self.full_session = None;
    }

    fn standard_layout(
        &mut self,
        app: &App,
        width: u16,
        view: TranscriptLayoutView,
    ) -> Arc<ChainedTranscriptLayout> {
        let key = layout_key(app, width, view);
        if let Some(cached) = &self.current_layout
            && cached.key == key
        {
            return cached.layout.clone();
        }
        let (output_mode, normal) = match view {
            TranscriptLayoutView::Normal => (ToolOutputMode::Preview, true),
            TranscriptLayoutView::FullSession => (ToolOutputMode::Full, false),
            TranscriptLayoutView::LatestAssistant => unreachable!("latest view has distinct body"),
        };
        let committed_key = committed_layout_key(key);
        let cached = match view {
            TranscriptLayoutView::Normal => &self.committed,
            _ => &self.full_session,
        };
        let committed = if let Some(cached) = cached
            && cached.key == committed_key
        {
            cached.clone()
        } else {
            #[cfg(test)]
            self.note_committed_render_key(app, width, output_mode);
            let content = self.committed_turn_segments(app, width, output_mode);
            let content_present = !content.is_empty();
            let mut segments = if normal && self.history_start > 0 {
                Vec::new()
            } else if normal {
                vec![self.startup_splash_segment(app, width)]
            } else {
                let mut header = self.transcript_mode_header_segment(
                    TranscriptLayoutView::FullSession,
                    "Transcript for the current session",
                    "Showing full transcript",
                    width,
                );
                header.push(self.blank_segment(1));
                header
            };
            if normal && content_present && self.history_start == 0 {
                segments.push(self.blank_segment(STARTUP_SPLASH_MESSAGE_GAP_ROWS));
            }
            segments.extend(content);
            let committed = CachedTranscriptPart {
                key: committed_key,
                layout: Arc::new(TranscriptLayout::from_line_segments(segments)),
                content_present,
            };
            match view {
                TranscriptLayoutView::Normal => self.committed = Some(committed.clone()),
                _ => self.full_session = Some(committed.clone()),
            }
            committed
        };
        let mut tail = Vec::new();
        let mut active_thinking_segment = self.append_live_tail_segments(
            &mut tail,
            app,
            width,
            output_mode,
            committed.content_present,
        );
        if normal && !tail.is_empty() && !committed.content_present {
            tail.insert(0, self.blank_segment(STARTUP_SPLASH_MESSAGE_GAP_ROWS));
            active_thinking_segment = active_thinking_segment.map(|index| index.saturating_add(1));
        }
        let layout = Arc::new(ChainedTranscriptLayout::new([
            committed.layout,
            Arc::new(TranscriptLayout::from_live_line_segments(
                tail,
                active_thinking_segment,
            )),
        ]));
        self.current_layout = Some(CachedTranscriptLayout {
            key,
            layout: layout.clone(),
        });
        layout
    }

    fn latest_assistant_layout(&mut self, app: &App, width: u16) -> Arc<ChainedTranscriptLayout> {
        let key = layout_key(app, width, TranscriptLayoutView::LatestAssistant);
        if let Some(cached) = &self.current_layout
            && cached.key == key
        {
            return cached.layout.clone();
        }
        let mut prefix = self.transcript_mode_header_segment(
            TranscriptLayoutView::LatestAssistant,
            "Transcript for the latest response",
            "Showing latest response • Ctrl+N show more",
            width,
        );
        prefix.push(self.blank_segment(1));
        let mut tail = Vec::new();
        let active_thinking_segment = if app.state.transcript.has_live_parts() {
            self.append_live_tail_segments(&mut tail, app, width, ToolOutputMode::Full, false)
        } else {
            #[cfg(test)]
            self.note_committed_render_key(app, width, ToolOutputMode::Full);
            tail.extend(
                self.latest_response_segments(app, width)
                    .unwrap_or_else(|| vec![self.no_response_segment(width)]),
            );
            None
        };
        let workflow = crate::ui::status_band::workflow_lines(&app.state.status, width);
        let workflow = if workflow.is_empty() {
            Vec::new()
        } else {
            vec![self.blank_segment(1), workflow.into()]
        };
        let layout = Arc::new(ChainedTranscriptLayout::new([
            Arc::new(TranscriptLayout::from_line_segments(prefix)),
            Arc::new(TranscriptLayout::from_live_line_segments(
                tail,
                active_thinking_segment,
            )),
            Arc::new(TranscriptLayout::from_line_segments(workflow)),
        ]));
        self.current_layout = Some(CachedTranscriptLayout {
            key,
            layout: layout.clone(),
        });
        layout
    }

    fn latest_response_segments(&mut self, app: &App, width: u16) -> Option<Vec<RenderedSegment>> {
        for (index, turn) in app.state.transcript.turns.iter().enumerate().rev() {
            if turn.role == TurnRole::User {
                continue;
            }
            let lines = self.turn_segments(app, index, turn, width, ToolOutputMode::Full);
            if lines.iter().any(|segment| !segment.lines.is_empty()) {
                return Some(lines);
            }
        }
        None
    }

    fn transcript_mode_header_segment(
        &mut self,
        view: TranscriptLayoutView,
        title: &'static str,
        subtitle: &'static str,
        width: u16,
    ) -> Vec<RenderedSegment> {
        vec![self.cached_segment(
            TranscriptSegmentKey::Header {
                view,
                width,
                theme_revision: theme::theme_revision(),
            },
            || transcript_mode_header_lines(title, subtitle, width),
        )]
    }

    fn no_response_segment(&mut self, width: u16) -> RenderedSegment {
        self.cached_segment(
            TranscriptSegmentKey::NoResponse {
                width,
                theme_revision: theme::theme_revision(),
            },
            || {
                vec![Line::from(Span::styled(
                    "No response transcript yet",
                    theme::muted_style(),
                ))]
            },
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "inline surface slicing and layout reuse share one cache pass"
    )]
    fn inline_layout(
        &mut self,
        app: &App,
        width: u16,
        output_mode: ToolOutputMode,
        full_session: bool,
    ) -> Arc<ChainedTranscriptLayout> {
        let mut inline = app
            .tui_broker()
            .prepared_inline_surfaces()
            .into_iter()
            .filter_map(|surface| surface.inline_anchor.map(|anchor| (anchor, surface)))
            .collect::<Vec<_>>();
        inline.sort_by_key(|(anchor, _)| *anchor);
        let history_start = if full_session { 0 } else { self.history_start };
        let mut current_slices = std::collections::HashSet::new();
        for (index, turn) in app
            .state
            .transcript
            .turns
            .iter()
            .enumerate()
            .skip(history_start)
        {
            let mut start = 0;
            for end in inline
                .iter()
                .filter(|(anchor, _)| anchor.turn == index)
                .map(|(anchor, _)| anchor.part.min(turn.parts.len()))
                .chain(std::iter::once(turn.parts.len()))
            {
                if start < end {
                    current_slices.insert((index, start, end));
                }
                start = end;
            }
        }
        self.turns.retain(|key, _| current_slices.contains(key));

        let initial = if full_session {
            let mut header = self.transcript_mode_header_segment(
                TranscriptLayoutView::FullSession,
                "Transcript for the current session",
                "Showing full transcript",
                width,
            );
            header.push(self.blank_segment(1));
            header
        } else if history_start == 0 {
            vec![self.startup_splash_segment(app, width)]
        } else {
            Vec::new()
        };
        let mut assembly = TranscriptAssembly::new(initial, full_session);
        let turns = &app.state.transcript.turns;

        for (turn_index, turn) in turns.iter().enumerate().skip(history_start) {
            let anchored = inline
                .iter()
                .filter(|(anchor, _)| anchor.turn == turn_index)
                .collect::<Vec<_>>();
            if anchored.is_empty() {
                let rendered = self.turn_segments(app, turn_index, turn, width, output_mode);
                assembly.append(rendered, &self.blank_segment(1));
                continue;
            }

            let mut part = 0usize;
            for (anchor, surface) in anchored {
                let split = anchor.part.min(turn.parts.len());
                if split > part {
                    let rendered = self.history_turn_segments(
                        app.state.transcript.turn_render_version(turn_index),
                        (turn_index, part, split),
                        &Turn {
                            role: turn.role,
                            parts: turn.parts[part..split].to_vec(),
                        },
                        width,
                        output_mode,
                        app.state.transcript.details(),
                    );
                    assembly.append(rendered, &self.blank_segment(1));
                }
                assembly.append_surface(surface, &self.blank_segment(1));
                part = split;
            }
            if part < turn.parts.len() {
                let rendered = self.history_turn_segments(
                    app.state.transcript.turn_render_version(turn_index),
                    (turn_index, part, turn.parts.len()),
                    &Turn {
                        role: turn.role,
                        parts: turn.parts[part..].to_vec(),
                    },
                    width,
                    output_mode,
                    app.state.transcript.details(),
                );
                assembly.append(rendered, &self.blank_segment(1));
            }
        }

        let progressing = app.state.transcript.progressing_parts();
        let mut part = 0usize;
        for (anchor, surface) in inline
            .iter()
            .filter(|(anchor, _)| anchor.turn >= turns.len())
        {
            let split = anchor.part.min(progressing.len());
            if split > part {
                assembly.append_separated(
                    render_live_slice(
                        &progressing[part..split],
                        width,
                        output_mode,
                        app.state.transcript.details(),
                    ),
                    &self.blank_segment(1),
                );
            }
            assembly.append_surface(surface, &self.blank_segment(1));
            part = split;
        }
        if part < progressing.len() {
            assembly.append_separated(
                render_live_slice(
                    &progressing[part..],
                    width,
                    output_mode,
                    app.state.transcript.details(),
                ),
                &self.blank_segment(1),
            );
        }

        if !full_session && history_start == 0 && assembly.content_present {
            assembly.insert_after_first(self.blank_segment(STARTUP_SPLASH_MESSAGE_GAP_ROWS));
        }
        assembly.finish()
    }

    fn committed_turn_segments(
        &mut self,
        app: &App,
        width: u16,
        output_mode: ToolOutputMode,
    ) -> Vec<RenderedSegment> {
        let turns = &app.state.transcript.turns;
        let mut segments = Vec::new();
        let start = if output_mode == ToolOutputMode::Preview {
            self.history_start
        } else {
            0
        };
        for (index, turn) in turns.iter().enumerate().skip(start) {
            #[cfg(test)]
            {
                self.committed_segment_visits = self.committed_segment_visits.saturating_add(1);
            }
            let lines = self.turn_segments(app, index, turn, width, output_mode);
            if lines.iter().all(|segment| segment.lines.is_empty()) {
                continue;
            }
            segments.extend(lines);
            if index + 1 < turns.len() {
                segments.push(self.blank_segment(1));
            }
        }
        segments
    }

    fn append_live_tail_segments(
        &mut self,
        segments: &mut Vec<RenderedSegment>,
        app: &App,
        width: u16,
        output_mode: ToolOutputMode,
        committed_has_lines: bool,
    ) -> Option<usize> {
        let progressing = self.progressing_segments(app, width, output_mode);
        if progressing
            .segments
            .iter()
            .all(|segment| segment.lines.is_empty())
        {
            return None;
        }
        if committed_has_lines {
            segments.push(self.blank_segment(1));
        }
        let progressing_start = segments.len();
        segments.extend(progressing.segments);
        progressing
            .active_thinking_segment
            .map(|index| progressing_start.saturating_add(index))
    }

    fn startup_splash_segment(&mut self, app: &App, width: u16) -> RenderedSegment {
        let signature =
            startup_splash_signature(app.startup_splash_info(), app.footer_model_name());
        self.cached_segment(
            TranscriptSegmentKey::StartupSplash {
                width,
                signature,
                theme_revision: theme::theme_revision(),
            },
            || {
                startup_splash_transcript_lines(
                    app.startup_splash_info(),
                    app.footer_model_name(),
                    width,
                )
            },
        )
    }

    fn blank_segment(&mut self, rows: usize) -> RenderedSegment {
        self.cached_segment(TranscriptSegmentKey::Blank { rows }, || {
            (0..rows).map(|_| Line::default()).collect::<Vec<_>>()
        })
    }

    fn turn_segments(
        &mut self,
        app: &App,
        index: usize,
        turn: &Turn,
        width: u16,
        output_mode: ToolOutputMode,
    ) -> Vec<RenderedSegment> {
        self.history_turn_segments(
            app.state.transcript.turn_render_version(index),
            (index, 0, turn.parts.len()),
            turn,
            width,
            output_mode,
            app.state.transcript.details(),
        )
    }

    fn history_turn_segments(
        &mut self,
        version: u64,
        index: (usize, usize, usize),
        turn: &Turn,
        width: u16,
        output_mode: ToolOutputMode,
        details: bool,
    ) -> Vec<RenderedSegment> {
        let cached = self
            .turns
            .entry(index)
            .or_insert_with(|| (version, PartsRenderCache::default()));
        if cached.0 != version {
            *cached = (version, PartsRenderCache::default());
        }
        render_turn_segments(turn, width, output_mode, details, Some(&mut cached.1))
    }

    fn cached_segment<T: Into<RenderedSegment>>(
        &mut self,
        key: TranscriptSegmentKey,
        render: impl FnOnce() -> T,
    ) -> RenderedSegment {
        if let Some(lines) = self.segments.get(&key) {
            return lines.clone();
        }

        let lines = render().into();
        self.segments.insert(key, lines.clone());
        lines
    }

    #[cfg(test)]
    fn note_committed_render_key(&mut self, app: &App, width: u16, output_mode: ToolOutputMode) {
        let key = transcript_render_key(
            transcript_session_scope(app),
            width,
            app.state.transcript_generation(),
            None,
            output_mode,
        );
        let slot = match output_mode {
            ToolOutputMode::Preview => &mut self.committed_preview_render_key,
            ToolOutputMode::Full => &mut self.committed_full_render_key,
        };
        if slot.as_ref().is_some_and(|cached| *cached == key) {
            return;
        }
        *slot = Some(key);
        match output_mode {
            ToolOutputMode::Preview => {
                self.committed_preview_render_count =
                    self.committed_preview_render_count.saturating_add(1);
            }
            ToolOutputMode::Full => {
                self.committed_full_render_count =
                    self.committed_full_render_count.saturating_add(1);
            }
        }
    }

    fn progressing_segments(
        &mut self,
        app: &App,
        width: u16,
        output_mode: ToolOutputMode,
    ) -> CachedTranscriptSegments {
        let key = transcript_render_key(
            transcript_session_scope(app),
            width,
            app.state.progressing_generation(),
            app.state.active_thinking_elapsed_secs(),
            output_mode,
        );
        if let Some(progressing) = &self.progressing
            && progressing.key == key
        {
            return progressing.clone();
        }
        #[cfg(test)]
        {
            self.progressing_segment_render_count =
                self.progressing_segment_render_count.saturating_add(1);
        }

        let parts = app.state.transcript.progressing_parts();
        let (segments, active_thinking_segment) = render_live_parts_segments_with_cache(
            parts,
            width,
            output_mode,
            app.state.transcript.details(),
            ThinkingState::Streaming,
            &mut self.live,
        );
        let cached = CachedTranscriptSegments {
            key,
            segments,
            active_thinking_segment,
        };
        self.progressing = Some(cached.clone());
        cached
    }
    #[cfg(test)]
    pub(super) fn segment_count(&self) -> usize {
        self.segments.len() + self.turns.len()
    }

    #[cfg(test)]
    pub(super) fn mode_block_count(&self, mode: ToolOutputMode) -> usize {
        self.turns
            .values()
            .map(|(_, parts)| parts.mode_block_count(mode))
            .sum::<usize>()
            + self.live.mode_block_count(mode)
    }

    #[cfg(test)]
    pub(super) fn committed_preview_render_count(&self) -> usize {
        self.committed_preview_render_count
    }

    #[cfg(test)]
    pub(super) fn committed_segment_visits(&self) -> usize {
        self.committed_segment_visits
    }

    #[cfg(test)]
    pub(super) fn progressing_segment_render_count(&self) -> usize {
        self.progressing_segment_render_count
    }

    #[cfg(test)]
    pub(super) fn progressing_preview_segment_ptrs(&self) -> Vec<usize> {
        self.progressing
            .as_ref()
            .map(|cached| {
                cached
                    .segments
                    .iter()
                    .map(|segment| Arc::as_ptr(&segment.lines).cast::<Line<'static>>() as usize)
                    .collect()
            })
            .unwrap_or_default()
    }

    #[cfg(test)]
    pub(super) fn committed_full_render_count(&self) -> usize {
        self.committed_full_render_count
    }
}

fn render_live_slice(
    parts: &[crate::state::TurnPart],
    width: u16,
    output_mode: ToolOutputMode,
    details: bool,
) -> Vec<RenderedSegment> {
    let mut cache = PartsRenderCache::default();
    render_live_parts_segments_with_cache(
        parts,
        width,
        output_mode,
        details,
        ThinkingState::Streaming,
        &mut cache,
    )
    .0
}

impl ChainedTranscriptLayout {
    fn new(layouts: impl IntoIterator<Item = Arc<TranscriptLayout>>) -> Self {
        Self::new_with_inline_ranges(layouts, Vec::new())
    }

    fn new_with_inline_ranges(
        layouts: impl IntoIterator<Item = Arc<TranscriptLayout>>,
        inline_ranges: Vec<(mimir_plugin::ContributionGeneration, Range<usize>)>,
    ) -> Self {
        let mut total_height = 0usize;
        let sections = layouts
            .into_iter()
            .filter(|layout| layout.total_height() > 0)
            .map(|layout| {
                let section = TranscriptLayoutSection {
                    start: total_height,
                    layout,
                };
                total_height = total_height.saturating_add(section.layout.total_height());
                section
            })
            .collect::<Vec<_>>();
        let selection_sections = sections
            .iter()
            .map(|section| {
                TranscriptSelectionSection::new(section.start, section.layout.selection_segments())
            })
            .collect::<Vec<_>>();
        Self {
            sections: Arc::from(sections.into_boxed_slice()),
            selection_sections: Arc::from(selection_sections.into_boxed_slice()),
            total_height,

            inline_ranges: Arc::from(inline_ranges.into_boxed_slice()),
        }
    }

    fn visible_links(&self, start: usize, height: u16) -> Vec<LineLinks> {
        let end = start.saturating_add(usize::from(height));
        let mut annotations = Vec::new();
        let first = self
            .sections
            .partition_point(|section| section.start + section.layout.total_height <= start);
        for section in self.sections[first..]
            .iter()
            .take_while(|section| section.start < end)
        {
            let first_segment = section
                .layout
                .segment_index_at(start.saturating_sub(section.start));
            for segment in section.layout.segments[first_segment..]
                .iter()
                .take_while(|segment| section.start + segment.start < end)
            {
                let offset = section.start + segment.start;
                let first_link = segment
                    .annotations
                    .partition_point(|link| offset + link.row < start);
                annotations.extend(
                    segment.annotations[first_link..]
                        .iter()
                        .take_while(|link| offset + link.row < end)
                        .cloned()
                        .map(|mut link| {
                            link.row = offset + link.row - start;
                            link
                        }),
                );
            }
        }
        annotations
    }

    const fn total_height(&self) -> usize {
        self.total_height
    }

    fn visible_lines(
        &self,
        scroll_offset: usize,
        viewport_height: u16,
        active_thinking: Option<&[Line<'static>]>,
    ) -> Vec<Line<'static>> {
        if viewport_height == 0 || self.total_height == 0 {
            return Vec::new();
        }
        let start = scroll_offset.min(self.total_height);
        let end = start
            .saturating_add(usize::from(viewport_height).saturating_add(VISIBLE_OVERSCAN_ROWS))
            .min(self.total_height);
        let mut lines = Vec::with_capacity(end.saturating_sub(start));
        for section in self.sections.iter() {
            let section_end = section.start.saturating_add(section.layout.total_height());
            let local_start = start.saturating_sub(section.start);
            let local_end = end.min(section_end).saturating_sub(section.start);
            if local_start < local_end {
                lines.extend(section.layout.line_range(local_start, local_end));
            }
        }

        if let (Some(active_thinking), Some(range)) =
            (active_thinking, self.active_thinking_range())
            && !active_thinking.is_empty()
        {
            let replace_start = start.max(range.start);
            let replace_end = end.min(range.start.saturating_add(active_thinking.len()));
            for line_index in replace_start..replace_end {
                lines[line_index.saturating_sub(start)] =
                    active_thinking[line_index.saturating_sub(range.start)].clone();
            }
        }
        lines
    }

    fn pending_headers(&self, scroll_offset: usize, viewport_height: u16) -> Vec<usize> {
        let start = scroll_offset.min(self.total_height);
        // Overscan improves scrolling but must not animate work below the viewport.
        let end = start
            .saturating_add(usize::from(viewport_height))
            .min(self.total_height);
        self.sections
            .iter()
            .flat_map(|section| {
                let headers = &section.layout.pending_headers;
                let first = headers.partition_point(|row| section.start + row < start);
                headers[first..]
                    .iter()
                    .copied()
                    .map(move |row| section.start + row)
                    .take_while(move |row| *row < end)
                    .map(move |row| row - start)
            })
            .collect()
    }

    fn active_thinking_range(&self) -> Option<Range<usize>> {
        self.sections.iter().find_map(|section| {
            section.layout.active_thinking_range.as_ref().map(|range| {
                section.start.saturating_add(range.start)..section.start.saturating_add(range.end)
            })
        })
    }

    fn selection_sections(&self) -> Arc<[TranscriptSelectionSection]> {
        self.selection_sections.clone()
    }
}

impl TranscriptLayout {
    fn from_line_segments(segments: Vec<RenderedSegment>) -> Self {
        Self::build(segments, None)
    }

    fn from_live_line_segments(
        segments: Vec<RenderedSegment>,
        active_thinking_segment: Option<usize>,
    ) -> Self {
        Self::build(segments, active_thinking_segment)
    }

    fn build(
        source_segments: Vec<RenderedSegment>,
        active_thinking_segment: Option<usize>,
    ) -> Self {
        let mut total_height = 0usize;
        let mut active_thinking_range = None;
        let mut pending_headers = Vec::new();
        let mut segments = Vec::new();
        for (source_index, rendered) in source_segments.into_iter().enumerate() {
            if rendered.lines.is_empty() {
                continue;
            }
            pending_headers.extend(
                rendered
                    .pending_headers
                    .iter()
                    .map(|row| total_height + row),
            );
            let segment = TranscriptLayoutSegment {
                start: total_height,
                lines: rendered.lines,
                annotations: rendered.annotations,
            };
            total_height = total_height.saturating_add(segment.lines.len());
            if active_thinking_segment == Some(source_index) {
                active_thinking_range = Some(segment.start..total_height);
            }
            segments.push(segment);
        }
        let selection_segments = segments
            .iter()
            .map(|segment| TranscriptSelectionSegment::new(segment.start, segment.lines.clone()))
            .collect::<Vec<_>>();
        Self {
            segments: Arc::from(segments.into_boxed_slice()),
            selection_segments: Arc::from(selection_segments.into_boxed_slice()),
            total_height,
            active_thinking_range,
            pending_headers: pending_headers.into(),
        }
    }

    const fn total_height(&self) -> usize {
        self.total_height
    }

    fn line_range(&self, start: usize, end: usize) -> Vec<Line<'static>> {
        let mut lines = Vec::with_capacity(end.saturating_sub(start));
        let mut cursor = start;
        let mut index = self.segment_index_at(cursor);
        while cursor < end {
            let Some(segment) = self.segments.get(index) else {
                break;
            };
            let local_start = cursor.saturating_sub(segment.start);
            let available = segment.lines.len().saturating_sub(local_start);
            let remaining = end.saturating_sub(cursor);
            let take = available.min(remaining);
            lines.extend(segment.lines.iter().skip(local_start).take(take).cloned());
            cursor = cursor.saturating_add(take);
            index = index.saturating_add(1);
        }
        lines
    }

    fn segment_index_at(&self, line: usize) -> usize {
        self.segments
            .partition_point(|segment| segment.start.saturating_add(segment.lines.len()) <= line)
    }

    fn selection_segments(&self) -> Arc<[TranscriptSelectionSegment]> {
        self.selection_segments.clone()
    }
}

fn transcript_mode_header_lines(title: &str, subtitle: &str, width: u16) -> Vec<Line<'static>> {
    vec![
        Line::from(Span::styled("§", theme::muted_style())).alignment(Alignment::Center),
        Line::from(Span::styled(title.to_string(), theme::heading_style(2)))
            .alignment(Alignment::Center),
        Line::from(Span::styled(subtitle.to_string(), theme::muted_style()))
            .alignment(Alignment::Center),
        Line::from(Span::styled(
            "─".repeat(usize::from(width)),
            theme::block_border_style(),
        )),
    ]
}

fn transcript_render_key(
    session_scope: u64,
    width: u16,
    generation: u64,
    thinking_elapsed_secs: Option<u64>,
    output_mode: ToolOutputMode,
) -> TranscriptRenderKey {
    TranscriptRenderKey {
        session_scope,
        width,
        generation,
        thinking_elapsed_secs,
        output_mode,

        theme_revision: theme::theme_revision(),
    }
}

fn layout_key(app: &App, width: u16, view: TranscriptLayoutView) -> TranscriptLayoutKey {
    TranscriptLayoutKey {
        view,
        session_scope: transcript_session_scope(app),
        width,
        transcript_generation: app.state.transcript_generation(),
        progressing_generation: app.state.progressing_generation(),
        thinking_elapsed_secs: app.state.active_thinking_elapsed_secs(),
        has_live_parts: app.state.transcript.has_live_parts(),
        splash_signature: startup_splash_signature(
            app.startup_splash_info(),
            app.footer_model_name(),
        ),
        workflow_signature: (view == TranscriptLayoutView::LatestAssistant)
            .then(|| workflow_signature(&app.state.status)),

        theme_revision: theme::theme_revision(),
    }
}

fn workflow_signature(state: &crate::state::StatusState) -> u64 {
    let mut hasher = DefaultHasher::new();
    state.items().len().hash(&mut hasher);
    for item in state.items() {
        item.step.hash(&mut hasher);
        item.active_form.hash(&mut hasher);
        std::mem::discriminant(&item.status).hash(&mut hasher);
        item.blocked_by.hash(&mut hasher);
    }
    hasher.finish()
}

fn committed_layout_key(mut key: TranscriptLayoutKey) -> TranscriptLayoutKey {
    key.progressing_generation = 0;
    key.thinking_elapsed_secs = None;
    key.has_live_parts = false;
    key
}

fn transcript_session_scope(app: &App) -> u64 {
    session_scope(app.session_id())
}

fn session_scope(session_id: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    session_id.hash(&mut hasher);
    hasher.finish()
}
fn startup_splash_signature(info: &crate::app::StartupSplashInfo, model: Option<&str>) -> u64 {
    let mut hasher = DefaultHasher::new();
    info.cwd().hash(&mut hasher);
    info.context_labels().hash(&mut hasher);
    info.skill_names().hash(&mut hasher);
    info.mcp_server_names().hash(&mut hasher);
    info.plugin_names().hash(&mut hasher);
    model.hash(&mut hasher);
    hasher.finish()
}

#[cfg(test)]
mod restore_tests {
    #[test]
    fn startup_splash_cache_signature_tracks_both_integration_categories() {
        let info = |mcp: Vec<String>, plugins: Vec<String>| {
            crate::app::StartupSplashInfo::new(
                std::path::PathBuf::from("/workspace"),
                Vec::new(),
                Vec::new(),
                mcp,
                plugins,
            )
        };
        let empty = startup_splash_signature(&info(Vec::new(), Vec::new()), None);
        let mcp = startup_splash_signature(&info(vec!["example".into()], Vec::new()), None);
        let plugin = startup_splash_signature(&info(Vec::new(), vec!["example".into()]), None);
        let both =
            startup_splash_signature(&info(vec!["example".into()], vec!["example".into()]), None);
        let signatures = [empty, mcp, plugin, both];
        for (index, signature) in signatures.iter().enumerate() {
            assert!(!signatures[..index].contains(signature));
        }
    }

    use super::*;

    #[tokio::test]
    async fn restored_history_prepares_a_bounded_exact_tail() {
        let mut app = App::new();
        for index in 0..1_000 {
            app.state.push_system(format!("saved row {index}"));
        }
        let mut cache = TranscriptRenderCache::for_history(app.session_id(), &app.state, 80);
        assert!(
            cache.turns.len() < 100,
            "restoring a viewport must not render every turn"
        );
        let mut eager = TranscriptRenderCache::default();
        let expected_height = eager.total_height(&app, 80);
        let actual_height = cache.total_height(&app, 80);
        assert_eq!(
            cache
                .viewport(&app, 80, actual_height.saturating_sub(24), 24)
                .visible_lines,
            eager
                .viewport(&app, 80, expected_height.saturating_sub(24), 24)
                .visible_lines,
        );
    }

    #[tokio::test]
    async fn restored_history_prepends_older_rows_without_moving_the_visible_anchor() {
        let mut app = App::new();
        for index in 0..500 {
            app.state.push_system(format!("saved row {index}"));
        }
        let mut cache = TranscriptRenderCache::for_history(app.session_id(), &app.state, 80);
        let height = cache.total_height(&app, 80);
        app.state.update_transcript_scroll_dimensions(height, 24);
        app.state.transcript.scroll_up(u16::MAX);
        let before = cache.viewport(&app, 80, 0, 24).visible_lines;
        let previous_start = cache.history_start;
        cache.prepare_history_window(&mut app, 80, 24);
        assert!(cache.history_start < previous_start);
        assert!(
            cache.history_start > 0,
            "one scroll must not prepare all older history"
        );
        assert_eq!(
            cache
                .viewport(
                    &app,
                    80,
                    app.state.transcript.transcript_scroll_offset(),
                    24
                )
                .visible_lines,
            before
        );
        while cache.history_start > 0 {
            app.state.transcript.scroll_to_top();
            cache.prepare_history_window(&mut app, 80, 24);
        }
        let mut eager = TranscriptRenderCache::default();
        let total = eager.total_height(&app, 80);
        assert_eq!(cache.total_height(&app, 80), total);
        for offset in (0..total).step_by(24) {
            assert_eq!(
                cache.viewport(&app, 80, offset, 24).visible_lines,
                eager.viewport(&app, 80, offset, 24).visible_lines
            );
        }
    }

    #[tokio::test]
    async fn restored_history_resize_and_full_expansion_keep_exact_tail_and_all_turns() {
        let mut app = App::new();
        for index in 0..200 {
            app.state.push_system(format!(
                "saved row {index} with **markdown** and content that wraps on narrow terminals"
            ));
        }
        let mut cache = TranscriptRenderCache::for_history(app.session_id(), &app.state, 80);
        for width in [20, 100, 80] {
            let mut eager = TranscriptRenderCache::default();
            let expected = eager.total_height(&app, width);
            let actual = cache.total_height(&app, width);
            assert_eq!(
                cache.viewport(&app, width, actual - 24, 24).visible_lines,
                eager.viewport(&app, width, expected - 24, 24).visible_lines
            );
        }
        app.state.transcript.open_latest_assistant();
        assert!(app.state.transcript.show_full_session());
        let mut eager = TranscriptRenderCache::default();
        assert_eq!(cache.total_height(&app, 80), eager.total_height(&app, 80));
        assert_eq!(
            cache.viewport(&app, 80, 0, 24).visible_lines,
            eager.viewport(&app, 80, 0, 24).visible_lines
        );
        app.state.close_transcript_expansion();
        app.state.push_system("new final history row");
        let actual = cache.total_height(&app, 80);
        let expected = eager.total_height(&app, 80);
        assert_eq!(
            cache.viewport(&app, 80, actual - 24, 24).visible_lines,
            eager.viewport(&app, 80, expected - 24, 24).visible_lines
        );
    }

    #[tokio::test]
    async fn restored_history_home_and_theme_changes_keep_all_rows_reachable() {
        let mut app = App::new();
        for index in 0..300 {
            app.state.push_system(format!("history {index}"));
        }
        let mut cache = TranscriptRenderCache::for_history(app.session_id(), &app.state, 80);
        let previous_theme = theme::active_theme_name();
        theme::set_active_theme("catppuccin-mocha").unwrap();
        let mut eager = TranscriptRenderCache::default();
        let expected = eager.total_height(&app, 80);
        let actual = cache.total_height(&app, 80);
        assert_eq!(
            cache.viewport(&app, 80, actual - 24, 24).visible_lines,
            eager.viewport(&app, 80, expected - 24, 24).visible_lines
        );
        assert!(cache.history_start > 0);
        app.state.transcript.scroll_to_top();
        cache.prepare_history_window(&mut app, 80, 24);
        assert_eq!(cache.history_start, 0);
        assert_eq!(app.state.transcript.transcript_scroll_offset(), 0);
        assert_eq!(
            cache.viewport(&app, 80, 0, 24).visible_lines,
            eager.viewport(&app, 80, 0, 24).visible_lines
        );
        theme::set_active_theme(&previous_theme).unwrap();
    }

    #[tokio::test]
    async fn restored_tail_with_inline_surface_matches_full_history_without_rendering_older_turns()
    {
        let mut app = App::new();
        for index in 0..300 {
            app.state.push_system(format!("history {index}"));
        }
        app.tui_broker()
            .commit(
                mimir_plugin::TuiOwner::guest("test.tail", "activation"),
                vec![mimir_plugin::SurfaceContribution {
                    stable_id: "tail-inline".into(),
                    author_order: 0,
                    kind: mimir_plugin::SurfaceKind::Inline {
                        title: "Tail inline".into(),
                        fallback: "inline marker".into(),
                        saveable: false,
                    },
                    scenes: Some(mimir_plugin::ResponsiveScenes {
                        wide: mimir_plugin::SceneSnapshot {
                            header: Vec::new(),
                            footer: Vec::new(),
                            callbacks: Vec::new(),
                            bounds: mimir_plugin::SceneBounds {
                                min_width: 1,
                                preferred_width: 40,
                                min_height: 1,
                                max_height: 1,
                            },
                            blocks: vec![mimir_plugin::SceneBlock::Line(mimir_plugin::SceneLine {
                                spans: vec![mimir_plugin::SceneSpan::plain("inline marker")],
                                callback: None,
                            })],
                        },
                        narrow: None,
                        tiny: None,
                    }),
                }],
                Arc::new(std::sync::atomic::AtomicBool::new(true)),
            )
            .unwrap();
        app.tui_broker().prepare(
            80,
            24,
            0,
            mimir_plugin::HostFrame {
                transcript_turns: app.state.transcript.turns.len(),
                ..Default::default()
            },
        );
        app.state.push_system("last after inline");
        let mut cache = TranscriptRenderCache::for_history(app.session_id(), &app.state, 80);
        let mut eager = TranscriptRenderCache::default();
        let expected = eager.total_height(&app, 80);
        let actual = cache.total_height(&app, 80);
        let viewport = cache.viewport(&app, 80, actual - 24, 24);
        assert_eq!(
            viewport.visible_lines,
            eager.viewport(&app, 80, expected - 24, 24).visible_lines
        );
        assert_eq!(viewport.inline_placements(Rect::new(0, 0, 80, 24)).len(), 1);
        assert!(cache.turns.len() < 100);
    }

    #[tokio::test]
    async fn prepared_history_reuses_segments_and_invalidates_on_resize() {
        let mut app = App::new();
        app.state
            .push_system("Restored content that wraps across narrow terminal rows");
        let mut cache = TranscriptRenderCache::for_history(app.session_id(), &app.state, 80);
        let original = cache.turn_segments(
            &app,
            0,
            &app.state.transcript.turns[0],
            80,
            ToolOutputMode::Preview,
        );
        cache.total_height(&app, 80);
        let reused = cache.turn_segments(
            &app,
            0,
            &app.state.transcript.turns[0],
            80,
            ToolOutputMode::Preview,
        );
        assert_eq!(original.len(), 1);
        assert_eq!(reused.len(), 1);
        assert!(Arc::ptr_eq(&original[0].lines, &reused[0].lines));
        cache.total_height(&app, 20);
        let resized = cache.turn_segments(
            &app,
            0,
            &app.state.transcript.turns[0],
            20,
            ToolOutputMode::Preview,
        );
        assert_eq!(resized.len(), 1);
        assert!(!Arc::ptr_eq(&original[0].lines, &resized[0].lines));
        assert!(resized[0].lines.len() > original[0].lines.len());
    }
}
