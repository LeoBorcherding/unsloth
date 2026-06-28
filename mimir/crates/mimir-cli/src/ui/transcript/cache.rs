use std::sync::Arc;

use ratatui::text::Line;

use crate::app::App;

use super::{
    cell::ThinkingState,
    expansion::{
        full_session_transcript_lines, latest_assistant_progressing_lines,
        latest_assistant_transcript_lines,
    },
    tool::ToolOutputMode,
    turn::{committed_turn_lines, render_live_parts},
};

#[derive(Debug, Default)]
pub(crate) struct TranscriptRenderCache {
    committed_preview: Option<CachedTranscriptLines>,
    committed_full: Option<CachedTranscriptLines>,
    latest_assistant: Option<CachedTranscriptLines>,
    full_session: Option<CachedFullSessionLines>,
    progressing_preview: Option<CachedTranscriptLines>,
    progressing_full: Option<CachedTranscriptLines>,
    #[cfg(test)]
    rebuild_count: usize,
    #[cfg(test)]
    expanded_rebuild_count: usize,
}

#[derive(Debug, Clone)]
struct CachedTranscriptLines {
    key: TranscriptLinesKey,
    lines: Arc<[Line<'static>]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TranscriptLinesKey {
    width: u16,
    generation: u64,
    output_mode: ToolOutputMode,
}

#[derive(Debug, Clone)]
struct CachedFullSessionLines {
    key: FullSessionLinesKey,
    lines: Arc<[Line<'static>]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FullSessionLinesKey {
    width: u16,
    transcript_generation: u64,
    progressing_generation: u64,
    has_live_parts: bool,
}

impl TranscriptRenderCache {
    pub(super) fn committed_lines(&mut self, app: &App, width: u16) -> Arc<[Line<'static>]> {
        self.committed_lines_with_mode(app, width, ToolOutputMode::Preview)
    }

    pub(super) fn committed_full_lines(&mut self, app: &App, width: u16) -> Arc<[Line<'static>]> {
        self.committed_lines_with_mode(app, width, ToolOutputMode::Full)
    }

    fn committed_lines_with_mode(
        &mut self,
        app: &App,
        width: u16,
        output_mode: ToolOutputMode,
    ) -> Arc<[Line<'static>]> {
        let key = transcript_lines_key(width, app.state.transcript_generation(), output_mode);
        let slot = match output_mode {
            ToolOutputMode::Preview => &mut self.committed_preview,
            ToolOutputMode::Full => &mut self.committed_full,
        };
        if let Some(committed) = slot
            && committed.key == key
        {
            return committed.lines.clone();
        }

        let lines = shared_lines(committed_turn_lines(app, width, output_mode));
        *slot = Some(CachedTranscriptLines {
            key,
            lines: lines.clone(),
        });
        #[cfg(test)]
        {
            match output_mode {
                ToolOutputMode::Preview => {
                    self.rebuild_count = self.rebuild_count.saturating_add(1);
                }
                ToolOutputMode::Full => {
                    self.expanded_rebuild_count = self.expanded_rebuild_count.saturating_add(1);
                }
            }
        }
        lines
    }

    pub(super) fn latest_assistant_lines(&mut self, app: &App, width: u16) -> Arc<[Line<'static>]> {
        if app.state.transcript.has_live_parts() {
            return shared_lines(latest_assistant_progressing_lines(app, width, self));
        }

        let key = transcript_lines_key(
            width,
            app.state.transcript_generation(),
            ToolOutputMode::Full,
        );
        if let Some(latest) = &self.latest_assistant
            && latest.key == key
        {
            return latest.lines.clone();
        }

        let lines = shared_lines(latest_assistant_transcript_lines(app, width));
        self.latest_assistant = Some(CachedTranscriptLines {
            key,
            lines: lines.clone(),
        });
        #[cfg(test)]
        {
            self.expanded_rebuild_count = self.expanded_rebuild_count.saturating_add(1);
        }
        lines
    }

    pub(super) fn full_session_lines(&mut self, app: &App, width: u16) -> Arc<[Line<'static>]> {
        let key = FullSessionLinesKey {
            width,
            transcript_generation: app.state.transcript_generation(),
            progressing_generation: app.state.progressing_generation(),
            has_live_parts: app.state.transcript.has_live_parts(),
        };
        if let Some(full_session) = &self.full_session
            && full_session.key == key
        {
            return full_session.lines.clone();
        }

        let lines = shared_lines(full_session_transcript_lines(app, width, self));
        self.full_session = Some(CachedFullSessionLines {
            key,
            lines: lines.clone(),
        });
        lines
    }

    pub(super) fn progressing_lines(
        &mut self,
        app: &App,
        width: u16,
        output_mode: ToolOutputMode,
    ) -> Arc<[Line<'static>]> {
        let key = transcript_lines_key(width, app.state.progressing_generation(), output_mode);
        let slot = match output_mode {
            ToolOutputMode::Preview => &mut self.progressing_preview,
            ToolOutputMode::Full => &mut self.progressing_full,
        };
        if let Some(progressing) = slot
            && progressing.key == key
        {
            return progressing.lines.clone();
        }

        let lines = shared_lines(render_live_parts(
            app.state.transcript.progressing_parts(),
            width,
            output_mode,
            ThinkingState::Streaming,
        ));
        *slot = Some(CachedTranscriptLines {
            key,
            lines: lines.clone(),
        });
        lines
    }

    #[cfg(test)]
    pub(super) fn rebuild_count(&self) -> usize {
        self.rebuild_count
    }

    #[cfg(test)]
    pub(super) fn expanded_rebuild_count(&self) -> usize {
        self.expanded_rebuild_count
    }
}

pub(super) fn shared_lines(lines: Vec<Line<'static>>) -> Arc<[Line<'static>]> {
    Arc::from(lines.into_boxed_slice())
}

const fn transcript_lines_key(
    width: u16,
    generation: u64,
    output_mode: ToolOutputMode,
) -> TranscriptLinesKey {
    TranscriptLinesKey {
        width,
        generation,
        output_mode,
    }
}
