use std::path::Path;

use ratatui::{
    style::{Modifier, Style},
    text::{Line, Span},
};

use crate::app::StartupSplashInfo;

use super::{
    path::format_cwd,
    text::wrap::{self, WrapOptions},
    theme,
};

const BANNER: &str = include_str!("../../assets/mimir-banner.txt");
const PRODUCT_NAME: &str = "mimir";
const PRODUCT_SUFFIX: &str = " agent";
const VERSION_PREFIX: &str = "version: ";
const DIR_PREFIX: &str = "dir: ";
const MODEL_PREFIX: &str = "model: ";
const LEFT_INSET: &str = " ";
const SECTION_ITEM_PREFIX: &str = "  ";
const SEPARATOR: &str = "  •  ";
const LOGO_COLUMNS: usize = 21;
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

#[derive(Debug, Clone, Copy)]
struct CommandHint {
    symbol: &'static str,
    description: &'static str,
}

pub(super) fn startup_splash_transcript_lines(
    info: &StartupSplashInfo,
    model: Option<&str>,
    width: u16,
) -> Vec<Line<'static>> {
    let supplemental_lines = supplemental_splash_lines(info, width);
    let height = TOP_GAP_ROWS
        .saturating_add(banner_row_count())
        .saturating_add(BANNER_GAP_ROWS)
        .saturating_add(FULL_ROWS_AFTER_BANNER_GAP)
        .saturating_add(supplemental_lines.len());
    startup_splash_lines(
        u16::try_from(height).unwrap_or(u16::MAX),
        info.cwd(),
        model,
        supplemental_lines,
    )
}

fn startup_splash_lines(
    viewport_height: u16,
    cwd: &Path,
    model: Option<&str>,
    supplemental_lines: Vec<Line<'static>>,
) -> Vec<Line<'static>> {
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
        let logo_columns = LOGO_COLUMNS.min(row.len());
        let (logo, wordmark) = row.split_at(logo_columns);
        lines.push(Line::from(vec![
            Span::styled(LEFT_INSET, banner_style()),
            Span::styled(logo, logo_style()),
            Span::styled(wordmark, banner_style()),
        ]));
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
        let labels = crate::skills::display::labels(info.skill_names().iter().map(String::as_str));
        let names = info
            .skill_names()
            .iter()
            .map(|name| labels[name].name.as_str())
            .collect::<Vec<_>>();
        lines.extend(item_lines(&names.join(", "), width));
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
        .fg(theme::info_highlight_color())
        .bg(theme::app_bg())
        .add_modifier(Modifier::BOLD)
}

fn logo_style() -> Style {
    Style::default()
        .fg(theme::accent_color())
        .bg(theme::app_bg())
        .add_modifier(Modifier::BOLD)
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
    use std::path::Path;

    use super::*;

    fn splash_info(context_labels: Vec<&str>, skill_names: Vec<&str>) -> StartupSplashInfo {
        StartupSplashInfo::new(
            Path::new("/workspace/project").to_path_buf(),
            context_labels
                .into_iter()
                .map(str::to_string)
                .collect::<Vec<_>>(),
            skill_names
                .into_iter()
                .map(str::to_string)
                .collect::<Vec<_>>(),
            Vec::new(),
            Vec::new(),
        )
    }

    fn splash_info_with_mcp(mcp_server_names: Vec<&str>) -> StartupSplashInfo {
        StartupSplashInfo::new(
            Path::new("/workspace/project").to_path_buf(),
            Vec::new(),
            Vec::new(),
            mcp_server_names
                .into_iter()
                .map(str::to_string)
                .collect::<Vec<_>>(),
            Vec::new(),
        )
    }

    fn line_text(line: &Line<'_>) -> String {
        line.spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect()
    }

    fn line_index(lines: &[Line<'_>], needle: &str) -> usize {
        lines
            .iter()
            .position(|line| line_text(line).contains(needle))
            .unwrap_or_else(|| panic!("expected line containing {needle:?}"))
    }

    #[test]
    fn startup_splash_semantic_role_matrix() {
        let metadata = metadata_line(Path::new("/workspace/project"), Some("glm-5.2-urg"));
        for label in [VERSION_PREFIX, DIR_PREFIX, MODEL_PREFIX] {
            let span = metadata
                .spans
                .iter()
                .find(|span| span.content.as_ref() == label)
                .unwrap_or_else(|| panic!("metadata label {label:?}"));
            assert_eq!(span.style, metadata_label_style(), "metadata label {label}");
        }

        let info = splash_info(vec!["AGENTS.md"], vec!["ms-rust"]);
        let lines = startup_splash_transcript_lines(&info, None, 120);
        let cases = [
            ("context section label", "[Context]", section_label_style()),
            ("context item", "AGENTS.md", item_text_style()),
            ("skills section label", "[Skills]", section_label_style()),
            ("skill item", "ms-rust", item_text_style()),
        ];
        for (case, content, expected_style) in cases {
            let span = lines
                .iter()
                .flat_map(|line| &line.spans)
                .find(|span| span.content.as_ref() == content)
                .unwrap_or_else(|| panic!("{case}: missing {content:?}"));
            assert_eq!(span.style, expected_style, "{case}");
        }
    }

    #[test]
    fn startup_splash_lists_context_and_skills_after_commands() {
        let info = splash_info(vec!["AGENTS.md"], vec!["find-docs", "ms-rust"]);

        let lines = startup_splash_transcript_lines(&info, None, 120);

        let shell_index = line_index(&lines, "! shell command");
        let commands_index = line_index(&lines, "? keymaps");
        assert_eq!(commands_index, shell_index + 1);
        assert!(
            !lines
                .iter()
                .any(|line| line_text(line).contains("show help"))
        );
        let context_index = line_index(&lines, "[Context]");
        let agents_index = line_index(&lines, "AGENTS.md");
        let skills_index = line_index(&lines, "[Skills]");
        let skill_names_index = line_index(&lines, "find-docs, ms-rust");
        assert_eq!(context_index, commands_index + 2);
        assert_eq!(agents_index, context_index + 1);
        assert_eq!(skills_index, agents_index + 2);
        assert_eq!(skill_names_index, skills_index + 1);
    }

    #[test]
    fn startup_splash_plugin_skills_use_the_same_collision_labels() {
        let info = splash_info(Vec::new(), vec!["org.example.research:review", "deploy"]);
        let text = startup_splash_transcript_lines(&info, None, 100)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains("review, deploy"), "{text}");
        assert!(!text.contains("org.example"), "{text}");
        let info = splash_info(Vec::new(), vec!["review", "org.example.research:review"]);
        let text = startup_splash_transcript_lines(&info, None, 100)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains("review, research:review"), "{text}");
    }

    #[test]
    fn startup_splash_wraps_long_skill_lists() {
        let info = splash_info(
            vec!["AGENTS.md"],
            vec![
                "annotate-guidance",
                "architecture-review",
                "firecrawl-deep-research",
            ],
        );

        let lines = startup_splash_transcript_lines(&info, None, 34);
        let skills_index = line_index(&lines, "[Skills]");
        let rendered = lines
            .iter()
            .skip(skills_index + 1)
            .map(line_text)
            .collect::<Vec<_>>();

        assert!(rendered.len() > 1);
        assert!(rendered[0].contains("annotate-guidance"));
        let rendered_text = rendered.join("\n");
        assert!(rendered_text.contains("architecture"));
        assert!(rendered_text.contains("review"));
        assert!(rendered_text.contains("firecrawl-deep"));
        assert!(rendered_text.contains("research"));
    }

    #[test]
    fn startup_splash_omits_empty_context_and_skills() {
        let info = splash_info(Vec::new(), Vec::new());

        let text = startup_splash_transcript_lines(&info, None, 120)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>()
            .join("\n");

        assert!(!text.contains("[Context]"));
        assert!(!text.contains("[Skills]"));
        assert!(!text.contains("[MCP]"));
        assert!(!text.contains("[Plugins]"));
        assert!(!text.contains("[Extensions]"));
    }

    #[test]
    fn startup_splash_lists_plugins_without_mcp() {
        let info = StartupSplashInfo::new(
            Path::new("/workspace/project").to_path_buf(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            vec!["z.tools".into(), "a.commands".into(), "z.tools".into()],
        );
        let lines = supplemental_splash_lines(&info, 120);
        assert_eq!(lines.len(), 3);
        assert_eq!(line_text(&lines[1]).trim(), "[Plugins]");
        assert_eq!(line_text(&lines[2]).trim(), "a.commands, z.tools");
    }

    #[test]
    fn startup_splash_keeps_mcp_and_plugins_separate_and_spaced() {
        let info = StartupSplashInfo::new(
            Path::new("/workspace/project").to_path_buf(),
            vec!["AGENTS.md".into()],
            vec!["review".into()],
            vec!["same.name".into()],
            vec!["same.name".into()],
        );
        let lines = supplemental_splash_lines(&info, 120);
        let labels = ["[Context]", "[Skills]", "[MCP]", "[Plugins]"];
        for (index, label) in labels.into_iter().enumerate() {
            let section = line_index(&lines, label);
            assert_eq!(section, index * 3 + 1);
            assert!(line_text(&lines[section - 1]).trim().is_empty());
        }
        // Equal names are not ownership evidence: both standalone and plugin remain.
        assert_eq!(line_text(&lines[8]).trim(), "same.name");
        assert_eq!(line_text(&lines[11]).trim(), "same.name");
        assert!(
            !lines
                .iter()
                .any(|line| line_text(line).contains("[Extensions]"))
        );
    }

    #[test]
    fn startup_splash_wraps_plugin_names_at_narrow_widths() {
        let info = StartupSplashInfo::new(
            Path::new("/workspace/project").to_path_buf(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            vec!["example.commands".into(), "example.tools".into()],
        );
        let lines = supplemental_splash_lines(&info, 24);
        assert!(lines.len() > 3);
        assert!(lines.iter().all(|line| line.width() <= 24));
        let text = lines.iter().map(line_text).collect::<Vec<_>>().join("\n");
        assert!(text.contains("example.commands"));
        assert!(text.contains("example.tools"));
    }

    #[test]
    fn startup_splash_lists_standalone_servers_under_mcp() {
        let info = splash_info_with_mcp(vec!["github", "filesystem", "github"]);

        let lines = startup_splash_transcript_lines(&info, None, 120);
        let mcp_index = line_index(&lines, "[MCP]");
        assert!(
            lines
                .iter()
                .all(|line| !line_text(line).contains("[Extensions]"))
        );

        assert_eq!(
            line_text(&lines[mcp_index + 1]).trim(),
            "filesystem, github"
        );
    }
}
