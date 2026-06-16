use std::{env, path::Path};

use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use super::theme;

const BANNER: &str = include_str!("../../assets/mimir-banner.txt");
const PRODUCT_NAME: &str = "mimir";
const PRODUCT_SUFFIX: &str = " coding agent";
const VERSION_PREFIX: &str = "version: ";
const DIR_PREFIX: &str = "dir: ";
const LEFT_INSET: &str = " ";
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
        description: "bash command",
    },
    CommandHint {
        symbol: "?",
        description: "show help",
    },
];
const BANNER_GAP_ROWS: usize = 1;
const COMMAND_GAP_ROWS: usize = 1;
const FULL_INFO_ROWS: usize = 3;
const COMPACT_INFO_ROWS: usize = 2;
const FULL_ROWS_AFTER_BANNER_GAP: usize = FULL_INFO_ROWS + COMMAND_GAP_ROWS + COMMAND_HINTS.len();
const COMPACT_ROWS_AFTER_BANNER_GAP: usize =
    COMPACT_INFO_ROWS + COMMAND_GAP_ROWS + COMMAND_HINTS.len();
const FULL_METADATA_ROWS: usize = TOP_GAP_ROWS + BANNER_GAP_ROWS + FULL_ROWS_AFTER_BANNER_GAP;
const COMPACT_METADATA_ROWS: usize = TOP_GAP_ROWS + BANNER_GAP_ROWS + COMPACT_ROWS_AFTER_BANNER_GAP;

#[derive(Debug, Clone, Copy)]
struct CommandHint {
    symbol: &'static str,
    description: &'static str,
}

pub(super) fn render_startup_splash(area: Rect, cwd: &Path, buf: &mut Buffer) {
    if area.width == 0 || area.height == 0 {
        return;
    }

    Paragraph::new(startup_splash_lines(area.height, cwd))
        .style(Style::default().fg(theme::TEXT).bg(theme::APP_BG))
        .render(area, buf);
}

fn startup_splash_lines(viewport_height: u16, cwd: &Path) -> Vec<Line<'static>> {
    let height = usize::from(viewport_height);
    let banner_rows = banner_row_count();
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

    push_banner_lines(&mut lines, banner_limit);

    if lines.len() == height {
        return lines;
    }

    lines.push(blank_line());

    if lines.len() == height {
        return lines;
    }

    if use_full_info {
        lines.push(product_line());
        lines.push(version_line());
        lines.push(dir_line(cwd));
    } else if height.saturating_sub(lines.len()) >= COMPACT_ROWS_AFTER_BANNER_GAP {
        lines.extend(compact_info_lines(cwd));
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

    lines
}

fn banner_row_count() -> usize {
    BANNER.trim_end_matches('\n').lines().count()
}

fn push_blank_lines(lines: &mut Vec<Line<'static>>, count: usize, height: usize) {
    for _ in 0..count.min(height.saturating_sub(lines.len())) {
        lines.push(blank_line());
    }
}

fn push_banner_lines(lines: &mut Vec<Line<'static>>, limit: usize) {
    for row in BANNER.trim_end_matches('\n').lines().take(limit) {
        lines.push(Line::from(Span::styled(
            format!("{LEFT_INSET}{row}"),
            banner_style(),
        )));
    }
}

fn product_line() -> Line<'static> {
    Line::from(vec![
        Span::styled(LEFT_INSET, body_style()),
        Span::styled(PRODUCT_NAME, product_name_style()),
        Span::styled(PRODUCT_SUFFIX, body_style()),
    ])
}

fn version_line() -> Line<'static> {
    Line::from(vec![
        Span::styled(LEFT_INSET, body_style()),
        Span::styled(VERSION_PREFIX, muted_style()),
        Span::styled(version_value(), body_style()),
    ])
}

fn dir_line(cwd: &Path) -> Line<'static> {
    Line::from(vec![
        Span::styled(LEFT_INSET, body_style()),
        Span::styled(DIR_PREFIX, muted_style()),
        Span::styled(shorten_cwd(cwd), body_style()),
    ])
}

fn compact_info_lines(cwd: &Path) -> [Line<'static>; COMPACT_INFO_ROWS] {
    [
        Line::from(vec![
            Span::styled(LEFT_INSET, body_style()),
            Span::styled(PRODUCT_NAME, product_name_style()),
            Span::styled(PRODUCT_SUFFIX, body_style()),
            Span::styled(" · ", muted_style()),
            Span::styled(VERSION_PREFIX, muted_style()),
            Span::styled(version_value(), body_style()),
        ]),
        dir_line(cwd),
    ]
}

fn blank_line() -> Line<'static> {
    Line::default()
}

fn command_hint_line(hint: CommandHint) -> Line<'static> {
    Line::from(vec![
        Span::styled(LEFT_INSET, body_style()),
        Span::styled(hint.symbol, command_symbol_style()),
        Span::styled(format!(" {}", hint.description), body_style()),
    ])
}

fn version_value() -> String {
    format!("v{}", env!("CARGO_PKG_VERSION"))
}

fn shorten_cwd(path: &Path) -> String {
    let Some(home) = env::var_os("HOME").map(std::path::PathBuf::from) else {
        return path.display().to_string();
    };
    if path == home {
        return "~".to_string();
    }
    path.strip_prefix(&home).map_or_else(
        |_| path.display().to_string(),
        |relative| format!("~/{}", relative.display()),
    )
}

fn banner_style() -> Style {
    Style::default()
        .fg(theme::PURPLE)
        .bg(theme::APP_BG)
        .add_modifier(Modifier::BOLD)
}

fn product_name_style() -> Style {
    Style::default()
        .fg(theme::PURPLE)
        .bg(theme::APP_BG)
        .add_modifier(Modifier::BOLD)
}

fn command_symbol_style() -> Style {
    Style::default()
        .fg(theme::CYAN)
        .bg(theme::APP_BG)
        .add_modifier(Modifier::BOLD)
}

fn body_style() -> Style {
    theme::body_style().bg(theme::APP_BG)
}

fn muted_style() -> Style {
    theme::muted_style().bg(theme::APP_BG)
}
