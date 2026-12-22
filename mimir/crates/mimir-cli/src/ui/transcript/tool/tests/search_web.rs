use super::support::*;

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
