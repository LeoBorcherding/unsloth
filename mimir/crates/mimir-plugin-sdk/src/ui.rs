//! Shorthands for the scene values plugins build most often. They construct
//! ordinary `raw::tui_broker` values; the host still owns layout and rendering.

use crate::raw::tui_broker::{
    Block, Callback, Emphasis, InputHandler, LayoutClass, Line, Scene, SizedScene, Span, Tone,
};

/// One plain span of `text` in `tone`.
#[must_use]
pub fn span(text: impl Into<String>, tone: Tone) -> Span {
    Span {
        text: text.into(),
        tone,
        emphasis: Emphasis::Plain,
    }
}

/// `text` as the span list that labels, lines and paragraphs take.
#[must_use]
pub fn text(text: impl Into<String>, tone: Tone) -> Vec<Span> {
    vec![span(text, tone)]
}

/// A line without a callback.
#[must_use]
pub fn line(spans: Vec<Span>) -> Block<'static> {
    Block::Line(Line {
        spans,
        callback: None,
    })
}

/// A wrapped paragraph of `text` in `tone`.
#[must_use]
pub fn paragraph(text: impl Into<String>, tone: Tone) -> Block<'static> {
    Block::Paragraph(self::text(text, tone))
}

/// An enabled callback that can take focus.
#[must_use]
pub fn focusable(handler: &InputHandler) -> Callback<'_> {
    Callback {
        handler,
        enabled: true,
        focusable: true,
    }
}

/// `scene` for every layout class: the host falls back to `wide`.
#[must_use]
pub fn wide(scene: Scene<'_>) -> Vec<SizedScene<'_>> {
    vec![SizedScene {
        layout: LayoutClass::Wide,
        scene,
    }]
}
