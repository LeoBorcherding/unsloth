use std::{env, num::NonZeroU16, ops::Range};

use ratatui::{
    buffer::{Buffer, Cell, CellDiffOption},
    layout::Rect,
    style::Modifier,
};
use url::Url;

use super::theme;

#[derive(Clone, Debug, PartialEq, Eq)]
struct UrlRange {
    start: usize,
    end: usize,
    href: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct LinkRun {
    x: u16,
    width: u16,
    text: String,
}

pub(crate) fn linkify_visible_urls(buf: &mut Buffer, area: Rect) {
    if !hyperlinks_supported() {
        return;
    }
    linkify_visible_urls_in_area(buf, area);
}

fn linkify_visible_urls_in_area(buf: &mut Buffer, area: Rect) {
    let area = area.intersection(buf.area);
    if area.is_empty() {
        return;
    }

    for y in area.top()..area.bottom() {
        let (text, offsets) = row_text(buf, area, y);
        let covered = linkify_markdown_link_runs(buf, area, y);
        for range in url_ranges(&text) {
            let Some((x, width)) = range_position(&offsets, range.start, range.end) else {
                continue;
            };
            if covered.iter().any(|covered| covered.contains(&x)) {
                continue;
            }
            let Some(width) = NonZeroU16::new(width) else {
                continue;
            };
            let Some(label) = text.get(range.start..range.end) else {
                continue;
            };
            if let Some(cell) = buf.cell_mut((x, y)) {
                cell.set_symbol(&osc8_hyperlink(label, &range.href))
                    .set_diff_option(CellDiffOption::ForcedWidth(width));
            }
        }
    }
}

fn linkify_markdown_link_runs(buf: &mut Buffer, area: Rect, y: u16) -> Vec<Range<u16>> {
    let mut covered = Vec::new();
    for run in styled_link_runs(buf, area, y) {
        let Some(href) = href_for_link_run(&run.text) else {
            continue;
        };
        let Some(width) = NonZeroU16::new(run.width) else {
            continue;
        };
        if let Some(cell) = buf.cell_mut((run.x, y)) {
            cell.set_symbol(&osc8_hyperlink(&run.text, &href))
                .set_diff_option(CellDiffOption::ForcedWidth(width));
            covered.push(run.x..run.x.saturating_add(run.width));
        }
    }
    covered
}

fn styled_link_runs(buf: &Buffer, area: Rect, y: u16) -> Vec<LinkRun> {
    let mut runs = Vec::new();
    let mut current: Option<LinkRun> = None;

    for x in area.left()..area.right() {
        let Some(cell) = buf.cell((x, y)) else {
            continue;
        };
        if is_markdown_link_cell(cell) {
            let run = current.get_or_insert_with(|| LinkRun {
                x,
                width: 0,
                text: String::new(),
            });
            run.width = run.width.saturating_add(1);
            run.text.push_str(cell.symbol());
        } else if let Some(run) = current.take() {
            runs.push(run);
        }
    }

    if let Some(run) = current {
        runs.push(run);
    }
    runs
}

fn is_markdown_link_cell(cell: &Cell) -> bool {
    cell.fg == theme::link_color() && cell.modifier.contains(Modifier::UNDERLINED)
}

fn row_text(buf: &Buffer, area: Rect, y: u16) -> (String, Vec<(usize, u16)>) {
    let mut text = String::new();
    let mut offsets = Vec::with_capacity(usize::from(area.width));
    for x in area.left()..area.right() {
        offsets.push((text.len(), x));
        let symbol = buf.cell((x, y)).map_or(" ", ratatui::buffer::Cell::symbol);
        text.push_str(symbol);
    }
    (text, offsets)
}

fn range_position(offsets: &[(usize, u16)], start: usize, end: usize) -> Option<(u16, u16)> {
    let x = offsets
        .iter()
        .find_map(|(offset, x)| (*offset == start).then_some(*x))?;
    let width = offsets
        .iter()
        .filter(|(offset, _)| (start..end).contains(offset))
        .count()
        .try_into()
        .ok()?;
    Some((x, width))
}

fn url_ranges(text: &str) -> Vec<UrlRange> {
    let mut ranges = Vec::new();
    let mut cursor = 0usize;
    for raw in text.split_ascii_whitespace() {
        let Some(relative_start) = text[cursor..].find(raw) else {
            break;
        };
        let raw_start = cursor + relative_start;
        cursor = raw_start + raw.len();

        let (trim_start, trim_end) = trim_url_token(raw);
        if trim_start >= trim_end {
            continue;
        }
        let token = &raw[trim_start..trim_end];
        if let Some(href) = normalized_href(token) {
            ranges.push(UrlRange {
                start: raw_start + trim_start,
                end: raw_start + trim_end,
                href,
            });
        }
    }
    ranges
}

fn trim_url_token(token: &str) -> (usize, usize) {
    let start = token
        .char_indices()
        .find_map(|(index, ch)| (!is_url_prefix_punctuation(ch)).then_some(index))
        .unwrap_or(token.len());
    let end = token
        .char_indices()
        .rev()
        .find_map(|(index, ch)| (!is_url_suffix_punctuation(ch)).then_some(index + ch.len_utf8()))
        .unwrap_or(start);
    (start, end.max(start))
}

fn is_url_prefix_punctuation(ch: char) -> bool {
    matches!(ch, '(' | '[' | '{' | '<' | '"' | '\'')
}

fn is_url_suffix_punctuation(ch: char) -> bool {
    matches!(
        ch,
        ')' | ']' | '}' | '>' | '"' | '\'' | ',' | ';' | ':' | '!' | '.'
    )
}

fn normalized_href(token: &str) -> Option<String> {
    if !token.is_ascii() {
        return None;
    }

    if let Ok(url) = Url::parse(token)
        && is_supported_scheme(url.scheme())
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

fn href_for_link_run(text: &str) -> Option<String> {
    if let Some((_, url)) = text.rsplit_once(" (")
        && let Some(url) = url.strip_suffix(')')
    {
        return normalized_href(url);
    }
    normalized_href(text)
}

fn is_supported_scheme(scheme: &str) -> bool {
    matches!(scheme, "http" | "https" | "file" | "mailto")
}

fn osc8_hyperlink(label: &str, href: &str) -> String {
    format!("\x1b]8;;{href}\x1b\\{label}\x1b]8;;\x1b\\")
}

fn hyperlinks_supported() -> bool {
    if let Some(enabled) = env_override("MIMIR_HYPERLINKS") {
        return enabled;
    }

    let term = env::var("TERM").unwrap_or_default().to_ascii_lowercase();
    if term == "dumb" {
        return false;
    }

    if env::var_os("KITTY_WINDOW_ID").is_some()
        || env::var_os("WEZTERM_PANE").is_some()
        || env::var_os("WEZTERM_EXECUTABLE").is_some()
        || env::var_os("WT_SESSION").is_some()
        || env::var_os("KONSOLE_VERSION").is_some()
        || env::var_os("GHOSTTY_RESOURCES_DIR").is_some()
    {
        return true;
    }

    let term_program = env::var("TERM_PROGRAM")
        .unwrap_or_default()
        .to_ascii_lowercase();
    if matches!(
        term_program.as_str(),
        "iterm.app" | "wezterm" | "vscode" | "ghostty"
    ) {
        return true;
    }

    if env::var("VTE_VERSION")
        .ok()
        .and_then(|value| value.parse::<u32>().ok())
        .is_some_and(|version| version >= 5000)
    {
        return true;
    }

    ["kitty", "wezterm", "ghostty", "foot", "rio", "alacritty"]
        .iter()
        .any(|needle| term.contains(needle))
}

fn env_override(name: &str) -> Option<bool> {
    let value = env::var(name).ok()?.to_ascii_lowercase();
    match value.as_str() {
        "1" | "true" | "yes" | "on" | "always" => Some(true),
        "0" | "false" | "no" | "off" | "never" => Some(false),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use ratatui::style::Style;

    use super::*;

    #[test]
    fn finds_url_ranges_inside_markdown_fallback_text() {
        let ranges = url_ranges("Read docs (https://example.com/path).");

        assert_eq!(
            ranges,
            [UrlRange {
                start: 11,
                end: 35,
                href: "https://example.com/path".to_string()
            }]
        );
    }

    #[test]
    fn normalizes_common_bare_urls() {
        assert_eq!(
            normalized_href("www.example.com/path"),
            Some("https://www.example.com/path".to_string())
        );
        assert_eq!(
            normalized_href("localhost:9749"),
            Some("http://localhost:9749".to_string())
        );
    }

    #[test]
    fn linkify_sets_osc8_symbol_with_forced_width() {
        let mut buf = Buffer::empty(Rect::new(0, 0, 32, 1));
        buf.set_string(0, 0, "go https://example.com now", Style::default());

        linkify_visible_urls_in_area(&mut buf, Rect::new(0, 0, 32, 1));

        let cell = buf.cell((3, 0)).expect("link should start at x=3");
        assert_eq!(
            cell.symbol(),
            "\x1b]8;;https://example.com\x1b\\https://example.com\x1b]8;;\x1b\\"
        );
        assert_eq!(
            cell.diff_option,
            CellDiffOption::ForcedWidth(NonZeroU16::new(19).expect("non-zero width"))
        );
    }

    #[test]
    fn linkify_wraps_markdown_link_run_once() {
        let link_text = "the docs (https://example.com/docs)";
        let mut buf = Buffer::empty(Rect::new(0, 0, 48, 1));
        buf.set_string(5, 0, link_text, theme::link_style());

        linkify_visible_urls_in_area(&mut buf, Rect::new(0, 0, 48, 1));

        let first = buf.cell((5, 0)).expect("markdown link should start at x=5");
        assert_eq!(
            first.symbol(),
            "\x1b]8;;https://example.com/docs\x1b\\the docs (https://example.com/docs)\x1b]8;;\x1b\\"
        );
        assert_eq!(
            first.diff_option,
            CellDiffOption::ForcedWidth(
                NonZeroU16::new(link_text.len().try_into().expect("test link text fits u16"))
                    .expect("non-zero width")
            )
        );

        let url_cell = buf.cell((15, 0)).expect("url starts inside the link run");
        assert_eq!(url_cell.diff_option, CellDiffOption::None);
    }
}
