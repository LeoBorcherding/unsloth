//! Link destinations travel with visible text; OSC 8 is added only to rendered cells.
use std::{env, io::IsTerminal, num::NonZeroU16, ops::Range, sync::LazyLock};

use ratatui::{
    buffer::{Buffer, CellDiffOption, CellWidth},
    layout::{Position, Rect},
    text::{Line, Span},
};
use url::Url;

use super::text::wrap::{self, WrapOptions};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Link {
    /// UTF-8 byte range in the visible line, never in terminal escape sequences.
    pub(crate) range: Range<usize>,
    pub(crate) destination: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct LinkedLine {
    pub(crate) line: Line<'static>,
    pub(crate) annotations: Vec<Link>,
}

impl From<Line<'static>> for LinkedLine {
    fn from(line: Line<'static>) -> Self {
        Self {
            line,
            annotations: Vec::new(),
        }
    }
}

impl LinkedLine {
    pub(crate) fn text(&self) -> String {
        self.line
            .spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect()
    }

    pub(crate) fn prefix(mut self, prefix: Span<'static>) -> Self {
        for link in &mut self.annotations {
            link.range.start += prefix.content.len();
            link.range.end += prefix.content.len();
        }
        self.line.spans.insert(0, prefix);
        self
    }

    pub(crate) fn append(&mut self, mut other: Self) {
        let offset = self
            .line
            .spans
            .iter()
            .map(|span| span.content.len())
            .sum::<usize>();
        self.line.spans.append(&mut other.line.spans);
        self.annotations
            .extend(other.annotations.into_iter().map(|mut link| {
                link.range.start += offset;
                link.range.end += offset;
                link
            }));
    }

    /// Clip a row that cannot fit even one of its wide glyphs after wrapping.
    pub(crate) fn truncate(mut self, width: usize) -> Self {
        if self.line.width() <= width {
            return self;
        }
        let text = super::text::width::truncate_to_width(&self.text(), width);
        let mut remaining = text.len();
        self.line.spans.retain_mut(|span| {
            let keep = remaining.min(span.content.len());
            remaining -= keep;
            if keep < span.content.len() {
                span.content = span.content[..keep].to_string().into();
            }
            keep > 0
        });
        self.annotations.retain_mut(|link| {
            link.range.end = link.range.end.min(text.len());
            link.range.start < link.range.end
        });
        self
    }

    pub(crate) fn wrap(&self, options: &WrapOptions) -> Vec<Self> {
        wrap::adaptive_wrap_line_with_ranges(&self.line, options)
            .into_iter()
            .map(|wrapped| {
                let bytes = wrapped
                    .line
                    .spans
                    .iter()
                    .map(|span| span.content.len())
                    .sum::<usize>();
                let prefix = bytes.saturating_sub(wrapped.source_range.len());
                self.slice(wrapped.line, wrapped.source_range, prefix)
            })
            .collect()
    }

    pub(crate) fn slice(&self, line: Line<'static>, range: Range<usize>, prefix: usize) -> Self {
        let annotations = self
            .annotations
            .iter()
            .filter_map(|link| {
                let start = link.range.start.max(range.start);
                let end = link.range.end.min(range.end);
                (start < end).then(|| Link {
                    range: start - range.start + prefix..end - range.start + prefix,
                    destination: link.destination.clone(),
                })
            })
            .collect();
        Self { line, annotations }
    }

    pub(crate) fn annotate_urls(line: Line<'static>) -> Self {
        let mut result = Self::from(line);
        result.annotations = url_links(&result.text());
        result
    }
}

#[derive(Clone, Debug)]
pub(crate) struct LineLinks {
    pub(crate) row: usize,
    pub(crate) annotations: Vec<Link>,
}

/// The screen cells of one link on one row: drawn with OSC 8 and clicked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LinkArea {
    pub(crate) area: Rect,
    pub(crate) destination: String,
    /// On an interactive plugin surface, where the host owns the whole click.
    pub(crate) in_surface: bool,
}

/// Where each annotated link in `lines`, drawn from the top of `area`, lands.
pub(crate) fn link_areas(
    area: Rect,
    lines: &[Line<'static>],
    annotations: &[LineLinks],
) -> Vec<LinkArea> {
    let mut areas = Vec::new();
    for annotation in annotations {
        if annotation.row >= usize::from(area.height) {
            continue;
        }
        let Some(line) = lines.get(annotation.row) else {
            continue;
        };
        let text = line
            .spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect::<String>();
        let y = area
            .y
            .saturating_add(u16::try_from(annotation.row).unwrap_or(u16::MAX));
        for link in &annotation.annotations {
            let (Some(before), Some(label)) =
                (text.get(..link.range.start), text.get(link.range.clone()))
            else {
                continue;
            };
            let start = area.x.saturating_add(before.cell_width()).min(area.right());
            let end = start.saturating_add(label.cell_width()).min(area.right());
            if start < end {
                areas.push(LinkArea {
                    area: Rect::new(start, y, end - start, 1),
                    destination: link.destination.clone(),
                    in_surface: false,
                });
            }
        }
    }
    areas
}

/// Wrap each linked cell in OSC 8 when the terminal takes hyperlinks.
pub(crate) fn mark_links(buf: &mut Buffer, links: &[LinkArea]) {
    if enabled() {
        mark_cells(buf, links);
    }
}

fn mark_cells(buf: &mut Buffer, links: &[LinkArea]) {
    for link in links {
        let mut x = link.area.x;
        while x < link.area.right() {
            let Some(cell) = buf.cell_mut((x, link.area.y)) else {
                break;
            };
            let width = NonZeroU16::new(cell.cell_width()).unwrap_or(NonZeroU16::MIN);
            if cell.diff_option != CellDiffOption::Skip {
                cell.set_symbol(&format!(
                    "\x1b]8;;{}\x1b\\{}\x1b]8;;\x1b\\",
                    link.destination,
                    cell.symbol()
                ))
                .set_diff_option(CellDiffOption::ForcedWidth(width));
            }
            x = x.saturating_add(width.get());
        }
    }
}

/// The link under `(column, row)`; later areas are drawn above earlier ones.
pub(crate) fn link_at(links: &[LinkArea], column: u16, row: u16) -> Option<&LinkArea> {
    links
        .iter()
        .rev()
        .find(|link| link.area.contains(Position::new(column, row)))
}

pub(crate) fn enabled() -> bool {
    static ENABLED: LazyLock<bool> = LazyLock::new(|| {
        enabled_for(
            std::io::stdout().is_terminal(),
            env::var("TERM").ok().as_deref(),
            env::var("MIMIR_HYPERLINKS").ok().as_deref(),
        )
    });
    *ENABLED
}

fn enabled_for(interactive: bool, term: Option<&str>, setting: Option<&str>) -> bool {
    forced(setting).unwrap_or(interactive && term != Some("dumb"))
}

fn forced(setting: Option<&str>) -> Option<bool> {
    match setting.unwrap_or_default().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" | "always" => Some(true),
        "0" | "false" | "no" | "off" | "never" => Some(false),
        _ => None,
    }
}

/// Whether a Markdown link may show only its label. Unknown terminals and
/// multiplexers keep the destination visible, so a label never hides the only
/// copyable URL where OSC 8 may be stripped.
pub(crate) fn hides_destination() -> bool {
    static HIDES: LazyLock<bool> =
        LazyLock::new(|| enabled() && hides_destination_for(|name| env::var(name).ok()));
    *HIDES
}

fn hides_destination_for(var: impl Fn(&str) -> Option<String>) -> bool {
    if let Some(forced) = forced(var("MIMIR_HYPERLINKS").as_deref()) {
        return forced;
    }
    let term = var("TERM").unwrap_or_default();
    if var("TMUX").is_some()
        || var("STY").is_some()
        || term.starts_with("screen")
        || term.starts_with("tmux")
    {
        return false;
    }
    let program = var("TERM_PROGRAM").unwrap_or_default();
    matches!(
        program.as_str(),
        "ghostty" | "iTerm.app" | "WezTerm" | "vscode"
    ) || matches!(term.as_str(), "xterm-kitty" | "xterm-ghostty" | "alacritty")
        || [
            "KITTY_WINDOW_ID",
            "WT_SESSION",
            "KONSOLE_VERSION",
            "VTE_VERSION",
            "ALACRITTY_WINDOW_ID",
        ]
        .into_iter()
        .any(|name| var(name).is_some())
}

pub(crate) fn normalized_href(token: &str) -> Option<String> {
    if token.chars().any(char::is_control) {
        return None;
    }
    if let Ok(url) = Url::parse(token)
        && matches!(url.scheme(), "http" | "https" | "file" | "mailto")
        && (url.has_host() || matches!(url.scheme(), "mailto" | "file"))
    {
        return Some(token.to_string());
    }
    if token.starts_with("www.") {
        return Some(format!("https://{token}"));
    }
    if token.starts_with("localhost:") {
        return Some(format!("http://{token}"));
    }
    None
}

pub(crate) fn url_links(text: &str) -> Vec<Link> {
    let mut annotations = Vec::new();
    let mut cursor = 0;
    for raw in text.split_whitespace() {
        let Some(relative) = text[cursor..].find(raw) else {
            break;
        };
        let start = cursor + relative;
        cursor = start + raw.len();
        let token = raw.trim_start_matches(['(', '[', '{', '<', '"', '\'']);
        let mut token = token.trim_end_matches(['.', ',', ';', ':', '!', '"', '\'', '>']);
        while let Some(last) = token.chars().last() {
            let open = match last {
                ')' => '(',
                ']' => '[',
                '}' => '{',
                _ => break,
            };
            if token.matches(last).count() <= token.matches(open).count() {
                break;
            }
            token = &token[..token.len() - last.len_utf8()];
        }
        if let Some(destination) = normalized_href(token) {
            let start = start + raw.len()
                - raw
                    .trim_start_matches(['(', '[', '{', '<', '"', '\''])
                    .len();
            annotations.push(Link {
                range: start..start + token.len(),
                destination,
            });
        }
    }
    annotations
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{SelectionPoint, SelectionSnapshot};
    use ratatui::{
        style::{Color, Style},
        widgets::{Clear, Paragraph, Widget},
    };

    #[test]
    fn generic_policy_preserves_explicit_overrides_and_plain_output() {
        for (interactive, term, setting, expected) in [
            (true, Some("any-terminal"), None, true),
            (true, Some("dumb"), None, false),
            (false, None, None, false),
            (true, None, Some("0"), false),
            (false, Some("dumb"), Some("always"), true),
        ] {
            assert_eq!(enabled_for(interactive, term, setting), expected);
        }
    }

    #[test]
    fn only_known_hyperlink_terminals_hide_link_destinations() {
        let hides = |vars: &[(&str, &str)]| {
            hides_destination_for(|name| {
                vars.iter()
                    .find(|(key, _)| *key == name)
                    .map(|(_, value)| (*value).to_string())
            })
        };
        assert!(hides(&[("TERM_PROGRAM", "ghostty")]));
        assert!(hides(&[("TERM", "xterm-kitty")]));
        assert!(hides(&[("WT_SESSION", "1")]));
        assert!(!hides(&[("TERM", "xterm-256color")]), "unknown terminal");
        assert!(!hides(&[
            ("TERM_PROGRAM", "ghostty"),
            ("TMUX", "/tmp/tmux")
        ]));
        assert!(!hides(&[
            ("TERM", "screen-256color"),
            ("VTE_VERSION", "7600")
        ]));
        assert!(hides(&[
            ("TMUX", "/tmp/tmux"),
            ("MIMIR_HYPERLINKS", "always")
        ]));
        assert!(!hides(&[
            ("TERM_PROGRAM", "iTerm.app"),
            ("MIMIR_HYPERLINKS", "0")
        ]));
    }

    #[test]
    fn link_areas_are_cells_of_the_visible_label() {
        let area = Rect::new(2, 3, 20, 2);
        let lines = vec![Line::from("see 模型 docs"), Line::from("next")];
        let annotations = [LineLinks {
            row: 0,
            annotations: vec![Link {
                range: "see ".len().."see 模型 docs".len(),
                destination: "https://example.com".into(),
            }],
        }];
        let areas = link_areas(area, &lines, &annotations);
        assert_eq!(areas[0].area, Rect::new(6, 3, 9, 1));
        assert_eq!(link_at(&areas, 6, 3), Some(&areas[0]));
        assert_eq!(link_at(&areas, 14, 3), Some(&areas[0]));
        assert_eq!(link_at(&areas, 5, 3), None);
        assert_eq!(link_at(&areas, 15, 3), None);
        assert_eq!(link_at(&areas, 6, 4), None);
    }

    #[test]
    fn linked_cells_preserve_partial_selection_and_overlay_boundaries() {
        let area = Rect::new(0, 0, 48, 2);
        let label = "prefix 模型 e\u{301} model repository suffix";
        let lines = vec![Line::from(label)];
        let annotations = vec![LineLinks {
            row: 0,
            annotations: vec![Link {
                range: "prefix ".len()..label.len() - " suffix".len(),
                destination: "https://example.com/models".into(),
            }],
        }];
        let mut buffer = Buffer::empty(area);
        Paragraph::new(lines.clone()).render(area, &mut buffer);
        mark_cells(&mut buffer, &link_areas(area, &lines, &annotations));
        assert_eq!(buffer[(7, 0)].cell_width(), 2);
        let initial = buffer.clone();
        let anchor = SelectionPoint::new(14, 0);
        let focus = SelectionPoint::new(20, 0);
        let snapshot = SelectionSnapshot::from_buffer(&buffer, area);
        assert_eq!(
            snapshot.selected_text(anchor, focus).as_deref(),
            Some("model r")
        );
        let style = Style::default().bg(Color::Blue).fg(Color::White);
        snapshot.highlight(&mut buffer, anchor, focus, style);
        let changed = initial.diff(&buffer);
        assert_eq!(
            changed.iter().map(|(x, _, _)| *x).collect::<Vec<_>>(),
            (14..=20).collect::<Vec<_>>()
        );
        assert!(changed.iter().all(|(_, _, cell)| cell.bg == Color::Blue));
        assert_eq!(
            buffer.diff(&initial).len(),
            7,
            "clearing selection repaints its cells"
        );

        let modal = Rect::new(18, 0, 24, 2);
        Clear.render(modal, &mut buffer);
        Paragraph::new("Model picker").render(modal, &mut buffer);
        for (x, _, cell) in Buffer::empty(area).diff(&buffer) {
            assert!(usize::from(x) + usize::from(cell.cell_width()) <= usize::from(area.right()));
            if x < modal.x {
                assert!(x + cell.cell_width() <= modal.x);
            }
            if x >= modal.x && x < modal.right() {
                assert!(!cell.symbol().contains('\x1b'));
            }
        }
        assert!(
            SelectionSnapshot::from_buffer(&buffer, area)
                .selected_text(SelectionPoint::new(0, 0), SelectionPoint::new(47, 0))
                .is_some_and(|text| !text.contains('\x1b') && !text.contains("https://"))
        );
    }

    #[test]
    fn bare_url_wrapping_keeps_complete_destinations_and_punctuation() {
        let destination = "https://example.com/a_(balanced)/long/path";
        let source = LinkedLine::annotate_urls(Line::from(format!(
            "See ({destination}). www.example.com localhost:9000"
        )));
        assert_eq!(source.annotations.len(), 3);
        assert_eq!(source.annotations[0].destination, destination);
        let wrapped = source.wrap(&WrapOptions::new(17).subsequent_indent("  "));
        let fragments = wrapped
            .iter()
            .flat_map(|line| line.annotations.iter())
            .filter(|link| link.destination == destination)
            .count();
        assert!(fragments > 1);
        for line in wrapped {
            assert!(
                line.annotations
                    .iter()
                    .all(|link| line.text().get(link.range.clone()).is_some())
            );
        }
        assert!(normalized_href("https://example.com/\x1b]8;;oops").is_none());
    }
}
