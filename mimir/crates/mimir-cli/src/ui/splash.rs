// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::path::Path;

use ratatui::{
    style::{Modifier, Style},
    text::{Line, Span},
};

use crate::app::StartupSplashInfo;

use super::{
    layout::{PROMPT_HEIGHT, STATUS_HEIGHT},
    path::format_cwd,
    text::wrap::{self, WrapOptions},
    theme,
};

const BANNER: &str = include_str!("../../assets/banner.txt");
/// The sloth Unsloth prints when it patches a model for training.
const SLOTH: [&str; 5] = [
    r"==((====))==",
    r"   \\   /|",
    r"O^O/ \_/ \",
    r"\        /",
    r#" "-____-""#,
];
const SLOTH_EYES: &str = "O^O";
const SLOTH_EYES_CLOSED: &str = "-^-";
const SLOTH_WIDTH: usize = 12;
const SLOTH_GAP_COLUMNS: usize = 3;
const SLOTH_GAP_ROWS: usize = 1;
const PRODUCT_NAME: &str = "unsloth";
const PRODUCT_SUFFIX: &str = " agent";
const VERSION_PREFIX: &str = "version: ";
const DIR_PREFIX: &str = "dir: ";
const MODEL_PREFIX: &str = "model: ";
const LEFT_INSET: &str = " ";
const SECTION_ITEM_PREFIX: &str = "  ";
const SEPARATOR: &str = "  •  ";
const TOP_GAP_ROWS: usize = 1;
const COMMAND_HINTS: [CommandHint; 4] = [
    CommandHint {
        symbol: "/",
        description: "available commands",
    },
    CommandHint {
        symbol: "@",
        description: "search for a file or a folder",
    },
    CommandHint {
        symbol: "!",
        description: "shell command",
    },
    CommandHint {
        symbol: "?",
        description: "keymaps",
    },
];
const BANNER_GAP_ROWS: usize = 1;
const COMMAND_GAP_ROWS: usize = 1;
const FULL_INFO_ROWS: usize = 1;
const COMPACT_INFO_ROWS: usize = 1;
const COMMAND_ROWS: usize = COMMAND_HINTS.len();
const FULL_ROWS_AFTER_BANNER_GAP: usize = FULL_INFO_ROWS + COMMAND_GAP_ROWS + COMMAND_ROWS;
const COMPACT_ROWS_AFTER_BANNER_GAP: usize = COMPACT_INFO_ROWS + COMMAND_GAP_ROWS + COMMAND_ROWS;
const FULL_METADATA_ROWS: usize = TOP_GAP_ROWS + BANNER_GAP_ROWS + FULL_ROWS_AFTER_BANNER_GAP;
const COMPACT_METADATA_ROWS: usize = TOP_GAP_ROWS + BANNER_GAP_ROWS + COMPACT_ROWS_AFTER_BANNER_GAP;
/// Header, transcript gap, composer status, an empty composer and its help row.
const ROWS_AROUND_TRANSCRIPT: u16 = STATUS_HEIGHT + PROMPT_HEIGHT + 3;

#[derive(Debug, Clone, Copy)]
struct CommandHint {
    symbol: &'static str,
    description: &'static str,
}

/// The rows the splash may fill, only at widths where the art depends on them.
/// It ignores how tall the composer is, so typing never swaps the art.
pub(super) fn splash_height_limit(width: u16, terminal_height: Option<u16>) -> Option<u16> {
    let width = usize::from(width);
    (width >= banner_min_width() && width < beside_min_width())
        .then_some(terminal_height?.saturating_sub(ROWS_AROUND_TRANSCRIPT))
}

pub(super) fn startup_splash_transcript_lines(
    info: &StartupSplashInfo,
    model: Option<&str>,
    width: u16,
    height_limit: Option<u16>,
) -> Vec<Line<'static>> {
    let supplemental_lines = supplemental_splash_lines(info, width);
    let other_rows = FULL_METADATA_ROWS.saturating_add(supplemental_lines.len());
    let art = art_lines(
        width,
        height_limit.map_or(0, |limit| usize::from(limit).saturating_sub(other_rows)),
    );
    let height = art.len().saturating_add(other_rows);
    startup_splash_lines(
        u16::try_from(height).unwrap_or(u16::MAX),
        art,
        info.cwd(),
        model,
        supplemental_lines,
    )
}

/// Closes the resting sloth's eyes in the rows about to be drawn.
pub(super) fn close_sloth_eyes(lines: &mut [Line<'static>]) {
    if let Some(eyes) = lines
        .iter_mut()
        .flat_map(|line| &mut line.spans)
        .find(|span| span.content == SLOTH_EYES)
    {
        eyes.content = SLOTH_EYES_CLOSED.into();
    }
}

fn startup_splash_lines(
    viewport_height: u16,
    art: Vec<Line<'static>>,
    cwd: &Path,
    model: Option<&str>,
    supplemental_lines: Vec<Line<'static>>,
) -> Vec<Line<'static>> {
    let height = usize::from(viewport_height);
    let banner_rows = art.len();
    let use_full_info = height >= banner_rows.saturating_add(FULL_METADATA_ROWS);
    let metadata_rows = if use_full_info {
        FULL_METADATA_ROWS
    } else {
        COMPACT_METADATA_ROWS
    };
    let banner_limit = if height > metadata_rows {
        banner_rows.min(height - metadata_rows)
    } else {
        height
    };

    let mut lines = Vec::with_capacity(height);
    push_blank_lines(&mut lines, TOP_GAP_ROWS, height);

    if lines.len() == height {
        return lines;
    }

    lines.extend(art.into_iter().take(banner_limit));

    if lines.len() == height {
        return lines;
    }

    lines.push(blank_line());

    if lines.len() == height {
        return lines;
    }

    if use_full_info {
        lines.push(metadata_line(cwd, model));
    } else if height.saturating_sub(lines.len()) >= COMPACT_ROWS_AFTER_BANNER_GAP {
        lines.extend(compact_info_lines(cwd, model));
    }

    if lines.len() < height {
        lines.push(blank_line());
    }

    for hint in COMMAND_HINTS {
        if lines.len() == height {
            break;
        }
        lines.push(command_hint_line(hint));
    }

    for line in supplemental_lines {
        if lines.len() == height {
            break;
        }
        lines.push(line);
    }

    lines
}

fn banner_rows() -> Vec<&'static str> {
    BANNER.lines().collect()
}

fn banner_min_width() -> usize {
    LEFT_INSET.len() + banner_rows().iter().map(|row| row.len()).max().unwrap_or(0)
}

fn beside_min_width() -> usize {
    banner_min_width() + SLOTH_WIDTH + SLOTH_GAP_COLUMNS
}

/// The widest art that fits uncut: both, the banner, the sloth, or nothing.
fn art_lines(width: u16, max_rows: usize) -> Vec<Line<'static>> {
    let width = usize::from(width);
    let banner = banner_rows();
    if width >= beside_min_width() {
        // Standing on the banner's last row, the sloth is the last to leave a short terminal.
        let above = banner.len().saturating_sub(SLOTH.len());
        return banner
            .into_iter()
            .enumerate()
            .map(|(index, row)| {
                let sloth = index.checked_sub(above).map_or("", |index| SLOTH[index]);
                let mut line = sloth_line(sloth, SLOTH_WIDTH + SLOTH_GAP_COLUMNS);
                line.push_span(Span::styled(row, banner_style()));
                line
            })
            .collect();
    }
    let sloth = SLOTH.iter().map(|row| sloth_line(row, 0));
    if width < banner_min_width() {
        return if width >= LEFT_INSET.len() + SLOTH_WIDTH {
            sloth.collect()
        } else {
            Vec::new()
        };
    }
    let stacked_rows = SLOTH.len() + SLOTH_GAP_ROWS + banner.len();
    let banner = banner.into_iter().map(|row| {
        Line::from(vec![
            Span::styled(LEFT_INSET, banner_style()),
            Span::styled(row, banner_style()),
        ])
    });
    if max_rows >= stacked_rows {
        sloth
            .chain(std::iter::repeat_n(blank_line(), SLOTH_GAP_ROWS))
            .chain(banner)
            .collect()
    } else {
        banner.collect()
    }
}

/// The eyes get a span of their own, which is what `close_sloth_eyes` looks for.
fn sloth_line(row: &str, columns: usize) -> Line<'static> {
    let (eyes, body) = row
        .strip_prefix(SLOTH_EYES)
        .map_or(("", row), |body| (SLOTH_EYES, body));
    let columns = columns.saturating_sub(eyes.len());
    let mut line = Line::from(Span::styled(LEFT_INSET, sloth_style()));
    if !eyes.is_empty() {
        line.push_span(Span::styled(SLOTH_EYES, sloth_style()));
    }
    line.push_span(Span::styled(format!("{body:<columns$}"), sloth_style()));
    line
}

fn push_blank_lines(lines: &mut Vec<Line<'static>>, count: usize, height: usize) {
    for _ in 0..count.min(height.saturating_sub(lines.len())) {
        lines.push(blank_line());
    }
}

fn metadata_line(cwd: &Path, model: Option<&str>) -> Line<'static> {
    let mut spans = vec![
        Span::styled(LEFT_INSET, body_style()),
        Span::styled(PRODUCT_NAME, product_name_style()),
        Span::styled(PRODUCT_SUFFIX, body_style()),
        Span::styled(SEPARATOR, muted_style()),
        Span::styled(VERSION_PREFIX, metadata_label_style()),
        Span::styled(version_value(), body_style()),
        Span::styled(SEPARATOR, muted_style()),
        Span::styled(DIR_PREFIX, metadata_label_style()),
        Span::styled(format_cwd(cwd), body_style()),
    ];
    if let Some(model) = model {
        spans.push(Span::styled(SEPARATOR, muted_style()));
        spans.push(Span::styled(MODEL_PREFIX, metadata_label_style()));
        spans.push(Span::styled(model.to_string(), body_style()));
    }
    Line::from(spans)
}

fn compact_info_lines(cwd: &Path, model: Option<&str>) -> [Line<'static>; COMPACT_INFO_ROWS] {
    [metadata_line(cwd, model)]
}

fn blank_line() -> Line<'static> {
    Line::default()
}

fn supplemental_splash_lines(info: &StartupSplashInfo, width: u16) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    if info.context_labels().is_empty()
        && info.skill_names().is_empty()
        && info.mcp_server_names().is_empty()
        && info.plugin_names().is_empty()
    {
        return lines;
    }
    lines.push(blank_line());
    if !info.context_labels().is_empty() {
        lines.push(section_line("[Context]"));
        for label in info.context_labels() {
            lines.extend(item_lines(label, width));
        }
    }
    if !info.context_labels().is_empty() && !info.skill_names().is_empty() {
        lines.push(blank_line());
    }
    if !info.skill_names().is_empty() {
        lines.push(section_line("[Skills]"));
        lines.extend(item_lines(&info.skill_names().join(", "), width));
    }
    if (!info.context_labels().is_empty() || !info.skill_names().is_empty())
        && !info.mcp_server_names().is_empty()
    {
        lines.push(blank_line());
    }
    if !info.mcp_server_names().is_empty() {
        lines.push(section_line("[MCP]"));
        lines.extend(item_lines(&info.mcp_server_names().join(", "), width));
    }
    if !info.plugin_names().is_empty() {
        if lines.len() > 1 {
            lines.push(blank_line());
        }
        lines.push(section_line("[Plugins]"));
        lines.extend(item_lines(&info.plugin_names().join(", "), width));
    }
    lines
}

fn section_line(label: &'static str) -> Line<'static> {
    Line::from(vec![
        Span::styled(LEFT_INSET, body_style()),
        Span::styled(label, section_label_style()),
    ])
}

fn item_lines(text: &str, width: u16) -> Vec<Line<'static>> {
    let line = Line::from(vec![
        Span::styled(SECTION_ITEM_PREFIX, item_text_style()),
        Span::styled(text.to_string(), item_text_style()),
    ]);
    wrap::adaptive_wrap_line(
        &line,
        &WrapOptions::new(usize::from(width.max(1))).subsequent_indent(SECTION_ITEM_PREFIX),
    )
}

fn command_hint_line(hint: CommandHint) -> Line<'static> {
    Line::from(vec![
        Span::styled(LEFT_INSET, body_style()),
        Span::styled(hint.symbol, command_symbol_style()),
        Span::styled(" ", body_style()),
        Span::styled(hint.description, body_style()),
    ])
}

fn version_value() -> String {
    format!("v{}", env!("CARGO_PKG_VERSION"))
}

fn banner_style() -> Style {
    Style::default()
        .fg(theme::accent_color())
        .bg(theme::app_bg())
        .add_modifier(Modifier::BOLD)
}

fn sloth_style() -> Style {
    body_style().add_modifier(Modifier::BOLD)
}

fn product_name_style() -> Style {
    Style::default()
        .fg(theme::info_highlight_color())
        .bg(theme::app_bg())
        .add_modifier(Modifier::BOLD)
}

fn metadata_label_style() -> Style {
    product_name_style()
}

fn command_symbol_style() -> Style {
    Style::default()
        .fg(theme::link_color())
        .bg(theme::app_bg())
        .add_modifier(Modifier::BOLD)
}
fn section_label_style() -> Style {
    Style::default()
        .fg(theme::accent_color())
        .bg(theme::app_bg())
        .add_modifier(Modifier::BOLD)
}

fn item_text_style() -> Style {
    muted_style()
}

fn body_style() -> Style {
    theme::body_style().bg(theme::app_bg())
}

fn muted_style() -> Style {
    theme::muted_style().bg(theme::app_bg())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn splash(width: u16, height_limit: Option<u16>) -> Vec<String> {
        let info = StartupSplashInfo::new(
            "/project".into(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        startup_splash_transcript_lines(&info, Some("model"), width, height_limit)
            .iter()
            .map(|line| line.to_string().trim_end().to_string())
            .collect()
    }

    fn inset(rows: impl IntoIterator<Item = &'static str>) -> Vec<String> {
        rows.into_iter().map(|row| format!(" {row}")).collect()
    }

    #[test]
    fn the_resting_sloth_is_the_one_unsloth_prints() {
        // The left column of the message in `unsloth/models/llama.py`.
        let printed = concat!(
            "==((====))==\n",
            "   \\\\   /|\n",
            "O^O/ \\_/ \\\n",
            "\\        /\n",
            " \"-____-\"",
        );
        let lines = art_lines(40, 0);
        let drawn = lines.iter().map(ToString::to_string).collect::<Vec<_>>();
        assert_eq!(drawn, inset(printed.lines()));
        assert_eq!(SLOTH.iter().map(|row| row.len()).max(), Some(SLOTH_WIDTH));
        assert!(SLOTH.iter().all(|row| row.is_ascii()));
    }

    #[test]
    fn a_wide_terminal_shows_the_sloth_beside_the_banner() {
        let rows = splash(84, None);
        let banner = banner_rows();
        for (index, banner) in banner.iter().enumerate() {
            let (sloth, letters) = rows[TOP_GAP_ROWS + index].split_at(16);
            assert_eq!(letters, *banner);
            let expected = index.checked_sub(3).map_or("", |index| SLOTH[index]);
            assert_eq!(sloth.trim_end(), format!(" {expected}").trim_end());
        }
        assert!(rows.iter().take(9).all(|row| row.len() <= 84));
        assert_eq!(rows.len(), banner.len() + FULL_METADATA_ROWS);
    }

    #[test]
    fn a_narrower_terminal_stacks_the_sloth_only_when_every_row_fits() {
        let banner = inset(banner_rows());
        let stacked = splash(83, Some(22));
        assert_eq!(stacked.len(), 22);
        assert_eq!(stacked[1..6], inset(SLOTH));
        assert_eq!(stacked[6], "");
        assert_eq!(stacked[7..15], banner);

        for rows in [splash(83, Some(21)), splash(69, Some(5)), splash(69, None)] {
            assert_eq!(rows[1..9], banner);
            assert_eq!(rows.len(), banner.len() + FULL_METADATA_ROWS);
        }
    }

    #[test]
    fn art_too_wide_for_the_terminal_is_left_out_instead_of_cut() {
        assert_eq!(splash(68, Some(60))[1..6], inset(SLOTH));
        assert_eq!(splash(13, Some(60))[1..6], inset(SLOTH));
        assert!(art_lines(12, 60).is_empty());
        for width in 0..100 {
            for line in art_lines(width, 60) {
                assert!(line.width() <= usize::from(width), "{width}: {line}");
            }
        }
    }

    #[test]
    fn height_matters_only_where_the_art_could_stack() {
        assert_eq!(splash_height_limit(68, Some(40)), None);
        assert_eq!(splash_height_limit(69, Some(40)), Some(33));
        assert_eq!(splash_height_limit(83, Some(3)), Some(0));
        assert_eq!(splash_height_limit(84, Some(40)), None);
        assert_eq!(splash_height_limit(80, None), None);
    }
}
