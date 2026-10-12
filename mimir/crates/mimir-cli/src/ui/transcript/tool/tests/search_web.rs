use super::support::*;

#[test]
fn no_match_search_heading_uses_authored_title_not_tool_name_or_input_shape() {
    for (name, input) in [
        (
            "search_contents_by_grep",
            json!({ "pattern": "auto dream" }),
        ),
        ("SearchInternal", json!({ "pattern": "auto dream" })),
        (
            "search_contents_by_grep",
            json!({ "command": "auto dream" }),
        ),
    ] {
        let tool = no_match_tool(
            tool_with_input_presentation(
                name,
                RuntimeToolPresentation::new(ToolDisplayKind::FileContentSearch, "Search text"),
                input,
                Some("No matches found."),
            ),
            "No text matches: \"auto dream\"",
        );
        let rendered = rendered_rows(&tool, 80, ToolOutputMode::Preview);
        assert_eq!(rendered[0], "◆︎ No text matches: \"auto dream\"");
        assert_eq!(rendered[1], "  └ No matches found.");
    }
}

#[test]
fn grep_search_lead_shows_path_and_glob_metadata() {
    let tool = tool_with_input_kind(
        "search_contents_by_grep",
        ToolDisplayKind::FileContentSearch,
        json!({
            "pattern": "SearchIndex",
            "path": "crates",
            "glob": "*.rs"
        }),
        Some("crates/x.rs:10:SearchIndex"),
    );

    let rendered = rendered_rows(&tool, 80, ToolOutputMode::Preview);

    assert_eq!(rendered[0], "◆︎ Search file contents: crates: SearchIndex");
    assert_eq!(tool.presentation.locations[0].path, "crates");
    assert_eq!(tool.input.glob.as_deref(), Some("*.rs"));
}

#[test]
fn grep_search_preview_groups_files_and_shows_more_count() {
    let mut tool = tool_with_input_kind(
        "search_contents_by_grep",
        ToolDisplayKind::FileContentSearch,
        json!({ "pattern": "def main" }),
        Some("raw output is not parsed for preview rows"),
    );
    tool.output_profile = Some(ToolOutputProfile::Retrieval(RetrievalProfile {
        subject: "pattern=\"def main\"; path=\".\"".to_string(),
        total: Some(7),
        shown: Some(7),
        anchors: (0..7)
            .map(|index| RetrievalAnchor {
                label: None,
                read_path: Some(format!("scripts/file_{index}.py")),
                start_line: Some(10 + index),
                end_line: Some(10 + index),
            })
            .collect(),
    }));

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview).lines;
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered[0], "◆︎ Search file contents: def main");
    assert_eq!(rendered[1], "  scripts/file_0.py [10]");
    assert_eq!(lines[0].spans[0].style.fg, theme::tool_name_style().fg);
    assert_eq!(lines[0].spans[1].style.fg, theme::body_style().fg);
    assert_eq!(lines[1].spans[0].style.fg, theme::block_border_style().fg);
    assert_eq!(lines[1].spans[1].style.fg, theme::tool_lead_style().fg);
    assert!(rendered.iter().any(|line| line == "  ..."));
    assert!(rendered.iter().any(|line| line == "  2 files more"));
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("Ctrl+T to expand"))
    );
}

#[test]
fn glob_header_describes_pattern_matching() {
    let tool = no_match_tool(
        tool_with_input_presentation(
            "search_paths_by_glob",
            RuntimeToolPresentation::new(ToolDisplayKind::FilePathSearch, "Find files"),
            json!({ "pattern": "**/*.rs" }),
            Some("No files matched."),
        ),
        "No files matched: \"**/*.rs\"",
    );

    let rendered = rendered_rows(&tool, 80, ToolOutputMode::Preview);

    assert_eq!(rendered[0], "◆︎ No files matched: \"**/*.rs\"");
    assert_eq!(rendered[1], "  └ No files matched.");
}

#[test]
fn glob_search_preview_shows_ellipsis_and_more_files() {
    let mut tool = tool_with_input_kind(
        "search_paths_by_glob",
        ToolDisplayKind::FilePathSearch,
        json!({ "pattern": "**/*.md" }),
        Some("raw output is not parsed for preview rows"),
    );
    tool.output_profile = Some(ToolOutputProfile::Retrieval(RetrievalProfile {
        subject: "pattern=\"**/*.md\"; path=\".\"".to_string(),
        total: Some(9),
        shown: Some(9),
        anchors: (0..9)
            .map(|index| RetrievalAnchor {
                label: Some(format!("docs/page_{index}.md")),
                read_path: Some(format!("docs/page_{index}.md")),
                start_line: None,
                end_line: None,
            })
            .collect(),
    }));

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview).lines;
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered[0], "◆︎ Find files: **/*.md");
    assert_eq!(rendered[1], "  docs/page_0.md");
    assert_eq!(lines[1].spans[0].style.fg, theme::block_border_style().fg);
    assert_eq!(lines[1].spans[1].style.fg, theme::tool_lead_style().fg);
    assert!(rendered.iter().any(|line| line == "  ..."));
    assert!(rendered.iter().any(|line| line == "  4 files more"));
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("Ctrl+T to expand"))
    );
}

#[test]
fn web_tools_get_specific_titles() {
    let search_output = "\
1. **Ratatui**
   https://ratatui.rs
   Terminal UI library

2. **Termina backend**
   https://ratatui.rs/backend/termina
   Ratatui Termina backend
";
    let fetch = tool_with_input_presentation(
        mimir_tools::tool_names::WEB_FETCH,
        RuntimeToolPresentation::new(ToolDisplayKind::Web, "Fetched URL")
            .with_summary("https://example.com"),
        json!({ "url": "https://example.com" }),
        Some("Example"),
    );
    let web_search = mimir_tools::web_search::WebSearchTool::default();
    let search = tool_with_input_presentation(
        web_search.name(),
        web_search.presentation(&json!({ "queries": ["rust tui"] })),
        json!({ "queries": ["rust tui"] }),
        Some(search_output),
    );

    let fetch_rendered = rendered_rows(&fetch, 80, ToolOutputMode::Preview);
    let search_rendered = rendered_rows(&search, 80, ToolOutputMode::Preview);
    let search_full = rendered_rows(&search, 80, ToolOutputMode::Full);

    assert_eq!(fetch_rendered[0], "◆︎ Fetched URL: https://example.com");
    assert_eq!(fetch_rendered.len(), 1);
    let fetch_header = tool_lines(&fetch, 80, ToolOutputMode::Preview)
        .lines
        .first()
        .cloned()
        .expect("fetch header should render");
    assert_eq!(
        fetch_header.spans[3].style.fg,
        theme::tool_activity_detail_style().fg
    );
    assert!(!fetch_rendered.iter().any(|line| line.contains("Example")));
    assert_eq!(
        search_rendered,
        vec![
            "◆︎ Search web: rust tui".to_string(),
            "  Found 2 results".to_string()
        ]
    );
    let search_header = tool_lines(&search, 80, ToolOutputMode::Preview)
        .lines
        .first()
        .cloned()
        .expect("search header should render");
    assert_eq!(
        search_header.spans[1].content.as_ref(),
        "Search web: rust tui"
    );
    assert_eq!(search_header.spans[1].style.fg, theme::body_style().fg);
    assert_eq!(
        search_header.spans.len(),
        2,
        "authored subject appears exactly once"
    );
    assert!(
        search_full
            .iter()
            .any(|line| line.contains("2. **Termina backend**"))
    );
}

#[test]
fn grouped_skill_reads_preserve_the_authored_subject_and_resource() {
    let skill_tool = mimir_tools::skill_tool::SkillTool::new();
    let input = json!({ "name": "how", "path": "references/explorer-prompt.md" });
    let tool = tool_with_input_presentation(
        skill_tool.name(),
        skill_tool.presentation(&input),
        input,
        Some("# Explorer instructions"),
    );
    for width in [60, 100] {
        let rows = part_rows(
            &[crate::state::TurnPart::Tool(tool.clone())],
            width,
            ToolOutputMode::Preview,
            false,
        );
        let text = rows.join("\n");
        assert!(text.contains("Read skill: how"), "{text}");
        assert!(text.contains("references/explorer-prompt.md"), "{text}");
        assert!(!text.contains("Explorer instructions"), "{text}");
    }
}

#[test]
fn grouped_native_search_no_matches_is_an_outcome_not_a_failure() {
    let tool = no_match_tool(
        tool_with_input_kind(
            "search_contents_by_grep",
            ToolDisplayKind::FileContentSearch,
            json!({ "pattern": "absent", "path": "src" }),
            Some("No matches found."),
        ),
        "Search file contents: src",
    );
    let rows = part_rows(
        &[crate::state::TurnPart::Tool(tool)],
        100,
        ToolOutputMode::Preview,
        false,
    );
    assert_eq!(
        rows,
        ["◆︎ Explored", "  └ Search absent in src (no matches)"]
    );
}

#[test]
fn read_skill_uses_semantic_label_and_compact_preview() {
    let skill_tool = mimir_tools::skill_tool::SkillTool::new();
    let tool = tool_with_input_presentation(
        skill_tool.name(),
        skill_tool.presentation(&json!({ "name": "find-docs" })),
        json!({ "name": "find-docs" }),
        Some("# Documentation Lookup\n\nLong skill body"),
    );

    let preview = rendered_rows(&tool, 80, ToolOutputMode::Preview);
    let full = rendered_rows(&tool, 80, ToolOutputMode::Full);

    assert_eq!(preview, vec!["◆︎ Read skill: find-docs"]);
    assert!(
        full.iter()
            .any(|line| line.contains("# Documentation Lookup"))
    );
}
#[test]
fn adjacent_web_searches_and_fetches_share_an_exploration_group() {
    let web_search = mimir_tools::web_search::WebSearchTool::default();
    let search = tool_with_input_presentation(
        web_search.name(),
        web_search.presentation(&json!({ "queries": ["rust tui"] })),
        json!({ "queries": ["rust tui"] }),
        None,
    );
    let fetch = tool_with_input_presentation(
        mimir_tools::tool_names::WEB_FETCH,
        RuntimeToolPresentation::new(ToolDisplayKind::Web, "Fetched URL")
            .with_summary("https://example.com/docs"),
        json!({ "url": "https://example.com/docs" }),
        None,
    );

    let lines = grouped_exploration_lines(&[&search, &fetch], 80, ToolOutputMode::Preview).lines;
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(
        rendered,
        [
            "◆︎ Explored",
            "  └ Search web rust tui",
            "    Fetch https://example.com/docs",
        ]
    );
    assert_eq!(lines[1].spans[1].content.as_ref(), "Search web");
    assert_eq!(lines[1].spans[1].style.fg, theme::tool_name_style().fg);
    assert_eq!(lines[1].spans[3].content.as_ref(), "rust tui");
    assert_eq!(
        lines[1].spans[3].style.fg,
        theme::tool_activity_detail_style().fg
    );
}

#[test]
fn web_search_no_results_preview_keeps_semantic_lead() {
    let web_search = mimir_tools::web_search::WebSearchTool::default();
    let search = tool_with_input_presentation(
        web_search.name(),
        web_search.presentation(&json!({ "queries": ["unlikely query"] })),
        json!({ "queries": ["unlikely query"] }),
        Some("No results found"),
    );

    let rendered = rendered_rows(&search, 80, ToolOutputMode::Preview);

    assert_eq!(
        rendered,
        vec![
            "◆︎ Search web: unlikely query".to_string(),
            "  No results found".to_string()
        ]
    );
}

#[test]
fn fetch_url_full_output_keeps_body() {
    let fetch = tool_with_input_presentation(
        mimir_tools::tool_names::WEB_FETCH,
        RuntimeToolPresentation::new(ToolDisplayKind::Web, "Fetched URL")
            .with_summary("https://example.com"),
        json!({ "url": "https://example.com" }),
        Some("Example body"),
    );

    let rendered = rendered_rows(&fetch, 80, ToolOutputMode::Full);

    assert_eq!(rendered[0], "◆︎ Fetched URL: https://example.com");
    assert!(rendered.iter().any(|line| line.contains("Example body")));
}

#[test]
fn truncated_tool_preview_gets_footer_line() {
    let tool = tool_with_kind(
        "shell",
        ToolDisplayKind::Shell,
        "",
        Some(&"x".repeat(PREVIEW_MAX_CHARS + 1)),
    );

    let rendered = rendered_rows(&tool, 80, ToolOutputMode::Preview);

    assert!(
        rendered
            .iter()
            .any(|line| line.contains("Ctrl+T to expand"))
    );
}
