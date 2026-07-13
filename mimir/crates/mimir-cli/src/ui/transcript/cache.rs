use std::{
    collections::HashMap,
    collections::hash_map::DefaultHasher,
    hash::{Hash, Hasher},
    sync::Arc,
};

use ratatui::{
    layout::{Alignment, Rect},
    text::{Line, Span},
};

use crate::{
    app::App,
    state::{SelectionSnapshot, TranscriptExpansion, TranscriptSelectionSegment, Turn, TurnRole},
    ui::{splash::startup_splash_transcript_lines, theme},
};

use super::{
    STARTUP_SPLASH_MESSAGE_GAP_ROWS, VISIBLE_OVERSCAN_ROWS,
    cell::ThinkingState,
    tool::ToolOutputMode,
    turn::{
        LivePartsRenderCache, assistant_turns_connect, rail_gap_line,
        render_live_parts_segments_with_cache, separator_before_live_turn, turn_lines_with_mode,
    },
};

#[derive(Debug, Default)]
pub(crate) struct TranscriptRenderCache {
    epoch: Option<TranscriptCacheEpoch>,
    progressing_preview: Option<CachedTranscriptSegments>,
    progressing_full: Option<CachedTranscriptSegments>,
    normal_layout: Option<CachedTranscriptLayout>,
    latest_assistant_layout: Option<CachedTranscriptLayout>,
    full_session_layout: Option<CachedTranscriptLayout>,
    segments: HashMap<TranscriptSegmentKey, Arc<[Line<'static>]>>,
    live_preview: LivePartsRenderCache,
    live_full: LivePartsRenderCache,
    #[cfg(test)]
    committed_preview_render_key: Option<TranscriptRenderKey>,
    #[cfg(test)]
    committed_full_render_key: Option<TranscriptRenderKey>,
    #[cfg(test)]
    committed_preview_render_count: usize,
    #[cfg(test)]
    committed_full_render_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TranscriptCacheEpoch {
    session_scope: u64,
    width: u16,
    transcript_generation: u64,
    progressing_generation: u64,
    theme_revision: u64,
}

#[derive(Debug, Clone)]
pub(crate) struct PreparedTranscriptViewport {
    pub(crate) total_height: usize,
    pub(crate) first_line: usize,
    pub(crate) visible_lines: Vec<Line<'static>>,
    layout: Arc<TranscriptLayout>,
}

impl PreparedTranscriptViewport {
    pub(crate) fn selection_snapshot(&self, area: Rect) -> SelectionSnapshot {
        SelectionSnapshot::from_transcript(
            area,
            self.first_line,
            self.total_height,
            self.layout.selection_segments(),
        )
    }
}

#[derive(Debug, Clone)]
struct CachedTranscriptSegments {
    key: TranscriptRenderKey,
    segments: Vec<Arc<[Line<'static>]>>,
}

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
struct TranscriptRenderKey {
    session_scope: u64,

    width: u16,
    generation: u64,
    output_mode: ToolOutputMode,

    theme_revision: u64,
}

#[derive(Debug, Clone)]
struct CachedTranscriptLayout {
    key: TranscriptLayoutKey,
    layout: Arc<TranscriptLayout>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TranscriptLayoutKey {
    view: TranscriptLayoutView,
    session_scope: u64,
    width: u16,
    transcript_generation: u64,
    progressing_generation: u64,
    has_live_parts: bool,
    splash_signature: u64,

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
    Turn {
        session_scope: u64,
        index: usize,
        version: u64,
        width: u16,
        output_mode: ToolOutputMode,
        theme_revision: u64,
    },
    Separator {
        session_scope: u64,
        index: usize,
        current_version: u64,
        next_version: u64,
        theme_revision: u64,
    },
    LiveSeparator {
        session_scope: u64,
        transcript_generation: u64,
        theme_revision: u64,
    },
    NoResponse {
        width: u16,
        theme_revision: u64,
    },

    OptimisticTurn {
        session_scope: u64,
        command_id: String,
        width: u16,
        output_mode: ToolOutputMode,
        theme_revision: u64,
    },
}

#[derive(Debug, Clone)]
struct TranscriptLayout {
    segments: Arc<[TranscriptLayoutSegment]>,
    total_height: usize,
}

#[derive(Debug, Clone)]
struct TranscriptLayoutSegment {
    start: usize,
    lines: Arc<[Line<'static>]>,
}

impl TranscriptRenderCache {
    pub(super) fn viewport(
        &mut self,
        app: &App,
        width: u16,
        scroll_offset: usize,
        viewport_height: u16,
    ) -> PreparedTranscriptViewport {
        let layout = self.layout(app, width);
        PreparedTranscriptViewport {
            total_height: layout.total_height(),
            first_line: scroll_offset.min(layout.total_height()),
            visible_lines: layout.visible_lines(scroll_offset, viewport_height),
            layout,
        }
    }

    pub(super) fn total_height(&mut self, app: &App, width: u16) -> usize {
        self.layout(app, width).total_height()
    }

    fn layout(&mut self, app: &App, width: u16) -> Arc<TranscriptLayout> {
        self.sync_epoch(app, width);
        match app.state.transcript_expansion() {
            TranscriptExpansion::None => self.normal_layout(app, width),
            TranscriptExpansion::LatestAssistant => self.latest_assistant_layout(app, width),
            TranscriptExpansion::FullSession => self.full_session_layout(app, width),
        }
    }

    fn sync_epoch(&mut self, app: &App, width: u16) {
        let next = TranscriptCacheEpoch {
            session_scope: transcript_session_scope(app),
            width,
            transcript_generation: app.state.transcript_generation(),
            progressing_generation: app.state.progressing_generation(),
            theme_revision: theme::theme_revision(),
        };
        let Some(current) = self.epoch else {
            self.epoch = Some(next);
            return;
        };

        if current.session_scope != next.session_scope
            || current.width != next.width
            || current.theme_revision != next.theme_revision
        {
            self.clear_rendered_entries();
        } else if current.transcript_generation != next.transcript_generation {
            self.retain_current_transcript_segments(app, next);
        }
        if current.progressing_generation != next.progressing_generation {
            self.progressing_preview = None;
            self.progressing_full = None;
        }
        self.epoch = Some(next);
    }

    fn clear_rendered_entries(&mut self) {
        self.progressing_preview = None;
        self.progressing_full = None;
        self.normal_layout = None;
        self.latest_assistant_layout = None;
        self.full_session_layout = None;
        self.segments.clear();
        self.live_preview = LivePartsRenderCache::default();
        self.live_full = LivePartsRenderCache::default();
    }

    fn retain_current_transcript_segments(&mut self, app: &App, epoch: TranscriptCacheEpoch) {
        let turns = &app.state.transcript.turns;
        let optimistic = app.state.transcript.optimistic_user_turns();
        self.segments.retain(|key, _| match key {
            TranscriptSegmentKey::Turn {
                session_scope,
                index,
                version,
                width,
                theme_revision,
                ..
            } => {
                *session_scope == epoch.session_scope
                    && *width == epoch.width
                    && *theme_revision == epoch.theme_revision
                    && turns.get(*index).is_some()
                    && *version == app.state.transcript.turn_render_version(*index)
            }
            TranscriptSegmentKey::Separator {
                session_scope,
                index,
                current_version,
                next_version,
                theme_revision,
            } => {
                *session_scope == epoch.session_scope
                    && *theme_revision == epoch.theme_revision
                    && turns.get(*index).is_some()
                    && turns.get(index.saturating_add(1)).is_some()
                    && *current_version == app.state.transcript.turn_render_version(*index)
                    && *next_version
                        == app
                            .state
                            .transcript
                            .turn_render_version(index.saturating_add(1))
            }
            TranscriptSegmentKey::LiveSeparator {
                session_scope,
                transcript_generation,
                theme_revision,
            } => {
                *session_scope == epoch.session_scope
                    && *transcript_generation == epoch.transcript_generation
                    && *theme_revision == epoch.theme_revision
            }
            TranscriptSegmentKey::OptimisticTurn {
                session_scope,
                command_id,
                width,
                theme_revision,
                ..
            } => {
                *session_scope == epoch.session_scope
                    && *width == epoch.width
                    && *theme_revision == epoch.theme_revision
                    && optimistic
                        .iter()
                        .any(|turn| turn.command_id() == command_id)
            }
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
        self.normal_layout = None;
        self.latest_assistant_layout = None;
        self.full_session_layout = None;
    }

    fn normal_layout(&mut self, app: &App, width: u16) -> Arc<TranscriptLayout> {
        let key = layout_key(app, width, TranscriptLayoutView::Normal);
        if let Some(cached) = &self.normal_layout
            && cached.key == key
        {
            return cached.layout.clone();
        }

        let layout = Arc::new(self.build_normal_layout(app, width));
        self.normal_layout = Some(CachedTranscriptLayout {
            key,
            layout: layout.clone(),
        });
        layout
    }

    fn latest_assistant_layout(&mut self, app: &App, width: u16) -> Arc<TranscriptLayout> {
        let key = layout_key(app, width, TranscriptLayoutView::LatestAssistant);
        if let Some(cached) = &self.latest_assistant_layout
            && cached.key == key
        {
            return cached.layout.clone();
        }

        let layout = Arc::new(self.build_latest_assistant_layout(app, width));
        self.latest_assistant_layout = Some(CachedTranscriptLayout {
            key,
            layout: layout.clone(),
        });
        layout
    }

    fn full_session_layout(&mut self, app: &App, width: u16) -> Arc<TranscriptLayout> {
        let key = layout_key(app, width, TranscriptLayoutView::FullSession);
        if let Some(cached) = &self.full_session_layout
            && cached.key == key
        {
            return cached.layout.clone();
        }

        let layout = Arc::new(self.build_full_session_layout(app, width));
        self.full_session_layout = Some(CachedTranscriptLayout {
            key,
            layout: layout.clone(),
        });
        layout
    }

    fn build_normal_layout(&mut self, app: &App, width: u16) -> TranscriptLayout {
        #[cfg(test)]
        self.note_committed_render_key(app, width, ToolOutputMode::Preview);

        let mut content_segments =
            self.committed_turn_segments(app, width, ToolOutputMode::Preview);
        let committed_has_lines = !content_segments.is_empty();
        self.append_live_tail_segments(
            &mut content_segments,
            app,
            width,
            ToolOutputMode::Preview,
            committed_has_lines,
        );

        let mut segments = Vec::new();
        segments.push(self.startup_splash_segment(app, width));
        if !content_segments.is_empty() {
            segments.push(self.blank_segment(STARTUP_SPLASH_MESSAGE_GAP_ROWS));
            segments.extend(content_segments);
        }
        TranscriptLayout::from_line_segments(segments)
    }

    fn build_latest_assistant_layout(&mut self, app: &App, width: u16) -> TranscriptLayout {
        let mut segments = self.transcript_mode_header_segment(
            TranscriptLayoutView::LatestAssistant,
            "Transcript for the latest response",
            "Showing latest response • Ctrl+N show more",
            width,
        );
        segments.push(self.blank_segment(1));

        if app.state.transcript.has_live_parts() {
            self.append_live_tail_segments(&mut segments, app, width, ToolOutputMode::Full, false);
        } else {
            #[cfg(test)]
            self.note_committed_render_key(app, width, ToolOutputMode::Full);
            if let Some(response) = self.latest_response_segment(app, width) {
                segments.push(response);
            } else {
                segments.push(self.no_response_segment(width));
            }
        }

        TranscriptLayout::from_line_segments(segments)
    }

    fn build_full_session_layout(&mut self, app: &App, width: u16) -> TranscriptLayout {
        #[cfg(test)]
        self.note_committed_render_key(app, width, ToolOutputMode::Full);
        let mut segments = self.transcript_mode_header_segment(
            TranscriptLayoutView::FullSession,
            "Transcript for the current session",
            "Showing full transcript",
            width,
        );
        segments.push(self.blank_segment(1));
        let committed_segments = self.committed_turn_segments(app, width, ToolOutputMode::Full);
        let committed_has_lines = !committed_segments.is_empty();
        segments.extend(committed_segments);
        self.append_live_tail_segments(
            &mut segments,
            app,
            width,
            ToolOutputMode::Full,
            committed_has_lines,
        );
        TranscriptLayout::from_line_segments(segments)
    }

    fn latest_response_segment(&mut self, app: &App, width: u16) -> Option<Arc<[Line<'static>]>> {
        for (index, turn) in app.state.transcript.turns.iter().enumerate().rev() {
            if turn.role == TurnRole::User {
                continue;
            }
            let lines = self.turn_segment(app, index, turn, width, ToolOutputMode::Full);
            if !lines.is_empty() {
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
    ) -> Vec<Arc<[Line<'static>]>> {
        vec![self.cached_segment(
            TranscriptSegmentKey::Header {
                view,
                width,
                theme_revision: theme::theme_revision(),
            },
            || transcript_mode_header_lines(title, subtitle, width),
        )]
    }

    fn no_response_segment(&mut self, width: u16) -> Arc<[Line<'static>]> {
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

    fn committed_turn_segments(
        &mut self,
        app: &App,
        width: u16,
        output_mode: ToolOutputMode,
    ) -> Vec<Arc<[Line<'static>]>> {
        let turns = &app.state.transcript.turns;
        let mut segments = Vec::new();
        for (index, turn) in turns.iter().enumerate() {
            let lines = self.turn_segment(app, index, turn, width, output_mode);
            if lines.is_empty() {
                continue;
            }
            segments.push(lines);
            if let Some(next_turn) = turns.get(index + 1) {
                segments.push(self.separator_segment(app, index, turn, next_turn));
            }
        }
        segments
    }

    fn append_live_tail_segments(
        &mut self,
        segments: &mut Vec<Arc<[Line<'static>]>>,
        app: &App,
        width: u16,
        output_mode: ToolOutputMode,
        committed_has_lines: bool,
    ) {
        let progressing = self.progressing_segments(app, width, output_mode);
        let optimistic = self.optimistic_segments(app, width, output_mode);

        let has_progressing = progressing.iter().any(|segment| !segment.is_empty());
        if !has_progressing && optimistic.is_empty() {
            return;
        }

        if committed_has_lines {
            segments.push(self.live_separator_segment(app));
        }
        if has_progressing {
            segments.extend(progressing);
        }
        if has_progressing && !optimistic.is_empty() {
            segments.push(self.blank_segment(1));
        }
        segments.extend(optimistic);
    }

    fn optimistic_segments(
        &mut self,
        app: &App,
        width: u16,
        output_mode: ToolOutputMode,
    ) -> Vec<Arc<[Line<'static>]>> {
        let turns = app.state.transcript.optimistic_user_turns();
        let mut segments = Vec::new();
        for (index, optimistic) in turns.iter().enumerate() {
            let key = TranscriptSegmentKey::OptimisticTurn {
                session_scope: transcript_session_scope(app),
                command_id: optimistic.command_id().to_string(),
                width,
                output_mode,

                theme_revision: theme::theme_revision(),
            };
            let lines = self.cached_segment(key, || {
                turn_lines_with_mode(optimistic.turn(), width, output_mode)
            });
            if !lines.is_empty() {
                segments.push(lines);
            }
            if index + 1 < turns.len() {
                segments.push(self.blank_segment(1));
            }
        }
        segments
    }

    fn startup_splash_segment(&mut self, app: &App, width: u16) -> Arc<[Line<'static>]> {
        let signature = startup_splash_signature(app);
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

    fn blank_segment(&mut self, rows: usize) -> Arc<[Line<'static>]> {
        self.cached_segment(TranscriptSegmentKey::Blank { rows }, || {
            (0..rows).map(|_| Line::default()).collect()
        })
    }

    fn turn_segment(
        &mut self,
        app: &App,
        index: usize,
        turn: &Turn,
        width: u16,
        output_mode: ToolOutputMode,
    ) -> Arc<[Line<'static>]> {
        let version = app.state.transcript.turn_render_version(index);
        self.cached_segment(
            TranscriptSegmentKey::Turn {
                session_scope: transcript_session_scope(app),
                index,
                version,
                width,
                output_mode,

                theme_revision: theme::theme_revision(),
            },
            || turn_lines_with_mode(turn, width, output_mode),
        )
    }

    fn separator_segment(
        &mut self,
        app: &App,
        index: usize,
        current: &Turn,
        next: &Turn,
    ) -> Arc<[Line<'static>]> {
        let current_version = app.state.transcript.turn_render_version(index);
        let next_version = app
            .state
            .transcript
            .turn_render_version(index.saturating_add(1));
        self.cached_segment(
            TranscriptSegmentKey::Separator {
                session_scope: transcript_session_scope(app),
                index,
                current_version,
                next_version,

                theme_revision: theme::theme_revision(),
            },
            || {
                if assistant_turns_connect(current, next) {
                    vec![rail_gap_line()]
                } else {
                    vec![Line::default()]
                }
            },
        )
    }

    fn live_separator_segment(&mut self, app: &App) -> Arc<[Line<'static>]> {
        self.cached_segment(
            TranscriptSegmentKey::LiveSeparator {
                session_scope: transcript_session_scope(app),
                transcript_generation: app.state.transcript_generation(),

                theme_revision: theme::theme_revision(),
            },
            || {
                vec![separator_before_live_turn(
                    app.state.transcript.turns.last(),
                )]
            },
        )
    }

    fn cached_segment(
        &mut self,
        key: TranscriptSegmentKey,
        render: impl FnOnce() -> Vec<Line<'static>>,
    ) -> Arc<[Line<'static>]> {
        if let Some(lines) = self.segments.get(&key) {
            return lines.clone();
        }

        let lines = shared_lines(render());
        self.segments.insert(key, lines.clone());
        lines
    }

    #[cfg(test)]
    fn note_committed_render_key(&mut self, app: &App, width: u16, output_mode: ToolOutputMode) {
        let key = transcript_render_key(
            transcript_session_scope(app),
            width,
            app.state.transcript_generation(),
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
    ) -> Vec<Arc<[Line<'static>]>> {
        let key = transcript_render_key(
            transcript_session_scope(app),
            width,
            app.state.progressing_generation(),
            output_mode,
        );
        let cached = match output_mode {
            ToolOutputMode::Preview => &self.progressing_preview,
            ToolOutputMode::Full => &self.progressing_full,
        };
        if let Some(progressing) = cached
            && progressing.key == key
        {
            return progressing.segments.clone();
        }

        let live_cache = match output_mode {
            ToolOutputMode::Preview => &mut self.live_preview,
            ToolOutputMode::Full => &mut self.live_full,
        };
        let segments = render_live_parts_segments_with_cache(
            app.state.transcript.progressing_parts(),
            width,
            output_mode,
            ThinkingState::Streaming,
            live_cache,
        );
        let cached = CachedTranscriptSegments {
            key,
            segments: segments.clone(),
        };
        match output_mode {
            ToolOutputMode::Preview => self.progressing_preview = Some(cached),
            ToolOutputMode::Full => self.progressing_full = Some(cached),
        }
        segments
    }
    #[cfg(test)]
    pub(super) fn segment_count(&self) -> usize {
        self.segments.len()
    }

    #[cfg(test)]
    pub(super) fn committed_preview_render_count(&self) -> usize {
        self.committed_preview_render_count
    }

    #[cfg(test)]
    pub(super) fn committed_full_render_count(&self) -> usize {
        self.committed_full_render_count
    }
}

impl TranscriptLayout {
    fn from_line_segments(segments: Vec<Arc<[Line<'static>]>>) -> Self {
        let mut total_height = 0usize;
        let segments = segments
            .into_iter()
            .filter(|lines| !lines.is_empty())
            .map(|lines| {
                let segment = TranscriptLayoutSegment {
                    start: total_height,
                    lines,
                };
                total_height = total_height.saturating_add(segment.lines.len());
                segment
            })
            .collect::<Vec<_>>();
        Self {
            segments: Arc::from(segments.into_boxed_slice()),
            total_height,
        }
    }

    const fn total_height(&self) -> usize {
        self.total_height
    }

    fn visible_lines(&self, scroll_offset: usize, viewport_height: u16) -> Vec<Line<'static>> {
        if viewport_height == 0 || self.total_height == 0 {
            return Vec::new();
        }

        let start = scroll_offset.min(self.total_height);
        let visible_len = usize::from(viewport_height).saturating_add(VISIBLE_OVERSCAN_ROWS);
        let end = start.saturating_add(visible_len).min(self.total_height);
        self.line_range(start, end)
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
        Arc::from(
            self.segments
                .iter()
                .map(|segment| {
                    TranscriptSelectionSegment::new(segment.start, segment.lines.clone())
                })
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        )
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

pub(super) fn shared_lines(lines: Vec<Line<'static>>) -> Arc<[Line<'static>]> {
    Arc::from(lines.into_boxed_slice())
}

fn transcript_render_key(
    session_scope: u64,
    width: u16,
    generation: u64,
    output_mode: ToolOutputMode,
) -> TranscriptRenderKey {
    TranscriptRenderKey {
        session_scope,
        width,
        generation,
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
        has_live_parts: app.state.transcript.has_live_parts(),
        splash_signature: startup_splash_signature(app),

        theme_revision: theme::theme_revision(),
    }
}

fn transcript_session_scope(app: &App) -> u64 {
    let mut hasher = DefaultHasher::new();
    app.session_id().hash(&mut hasher);
    hasher.finish()
}
fn startup_splash_signature(app: &App) -> u64 {
    let mut hasher = DefaultHasher::new();
    app.startup_splash_info().cwd().hash(&mut hasher);
    app.startup_splash_info().context_labels().hash(&mut hasher);
    app.startup_splash_info().skill_names().hash(&mut hasher);
    app.startup_splash_info()
        .mcp_server_names()
        .hash(&mut hasher);
    app.footer_model_name().hash(&mut hasher);
    hasher.finish()
}
