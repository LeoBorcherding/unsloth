//! Native tab rows, laid out and styled like plugin tabs.
use mimir_plugin::{SceneSpan, TabStrip, TabStyle};
use ratatui::text::Line;

use super::{scenes::scene_spans, theme::highlight_bg};

/// Filled tabs for plain `labels`, as native views draw them.
pub(super) fn strip<'a>(
    labels: impl IntoIterator<Item = &'a str>,
    selected: usize,
    width: u16,
) -> TabStrip {
    let labels = labels
        .into_iter()
        .map(|label| vec![SceneSpan::plain(label)])
        .collect::<Vec<_>>();
    mimir_plugin::tab_strip(&labels, selected, TabStyle::Filled, width)
}

/// `strip` as one line, the selected filled tab on the highlight background.
pub(super) fn line(strip: &TabStrip) -> Line<'static> {
    let mut spans = scene_spans(&strip.spans);
    if let Some((start, width)) = strip.fill {
        let mut x = 0u16;
        for span in &mut spans {
            let span_width = u16::try_from(span.width()).unwrap_or(u16::MAX);
            if x >= start && x.saturating_add(span_width) <= start.saturating_add(width) {
                span.style = span.style.bg(highlight_bg());
            }
            x = x.saturating_add(span_width);
        }
    }
    Line::from(spans)
}

/// The tab under `column`, relative to the strip's first column.
pub(super) fn tab_at(strip: &TabStrip, column: u16) -> Option<usize> {
    strip
        .tabs
        .iter()
        .find(|tab| column >= tab.start && column < tab.start.saturating_add(tab.width))
        .map(|tab| tab.index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::theme;

    #[test]
    fn filled_tabs_highlight_only_the_selected_tab() {
        let strip = strip(["Plan", "Review", "Notes"], 1, 40);
        let line = line(&strip);
        let text = line.to_string();
        assert_eq!(text.trim_end(), " Plan   Review   Notes");
        let mut x = 0;
        for span in &line.spans {
            let inside = (7..15).contains(&x);
            assert_eq!(
                span.style.bg == Some(theme::highlight_bg()),
                inside,
                "{span:?}"
            );
            x += span.width();
        }
        assert_eq!(tab_at(&strip, 8), Some(1));
        assert_eq!(tab_at(&strip, 6), None);
    }

    #[test]
    fn overflowing_tabs_keep_the_selection_visible_between_cues() {
        let labels = ["Alpha", "Bravo", "Charlie", "Delta", "Echo"];
        for width in 3..40u16 {
            for selected in 0..labels.len() {
                let strip = strip(labels, selected, width);
                let text = line(&strip).to_string();
                assert!(
                    text.chars().count() <= usize::from(width),
                    "{width}: {text}"
                );
                assert!(
                    strip.tabs.iter().any(|tab| tab.index == selected),
                    "{width}"
                );
            }
        }
        let text = line(&strip(labels, 4, 20)).to_string();
        assert!(text.starts_with('‹') && text.contains("Echo"), "{text}");
        let text = line(&strip(labels, 0, 20)).to_string();
        assert!(text.ends_with('›') && text.contains("Alpha"), "{text}");
    }
}
