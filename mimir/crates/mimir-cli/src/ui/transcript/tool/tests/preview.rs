use super::support::*;

#[test]
fn compact_policy_never_hides_errors_and_interruptions_stay_muted() {
    for kind in [
        ToolDisplayKind::FileRead,
        ToolDisplayKind::FileContentSearch,
        ToolDisplayKind::FilePathSearch,
        ToolDisplayKind::Web,
        ToolDisplayKind::ImageView,
        ToolDisplayKind::Plan,
        ToolDisplayKind::Generic,
        ToolDisplayKind::Mcp,
    ] {
        let mut tool = tool_with_input_presentation(
            "external",
            RuntimeToolPresentation::new(kind, "Owner action")
                .with_preview(ToolPreviewPolicy::Compact),
            json!({"paths": ["src/missing.rs"], "url": "https://example.com"}),
            Some("Permission denied\none\ntwo\nthree\nfour\nfinal diagnostic"),
        );
        tool.status = ToolStatus::Error;
        let text = rendered(&tool, 100, ToolOutputMode::Preview);
        assert!(text.contains("Permission denied"), "{kind:?}: {text}");
        assert!(text.contains("final diagnostic"), "{kind:?}: {text}");
        assert!(text.contains("… +2 output lines"), "{kind:?}: {text}");
        assert!(!super::super::tool_is_groupable_exploration(&tool));

        tool.status = ToolStatus::Interrupted;
        let preview = tool_lines(&tool, 100, ToolOutputMode::Preview);
        let rows = preview.lines.iter().map(line_text).collect::<Vec<_>>();
        assert_eq!(rows[0], "◆︎ Owner action · interrupted", "{kind:?}");
        assert!(
            !rows.iter().any(|row| row.contains("Permission denied")),
            "{kind:?}: {rows:?}"
        );
        assert_eq!(preview.lines[0].spans[0].style, theme::muted_style());
        assert!(
            preview.lines[0]
                .spans
                .iter()
                .all(|span| span.style.fg != theme::error_style().fg)
        );
        let full = rendered(&tool, 100, ToolOutputMode::Full);
        assert!(full.contains("final diagnostic"), "{kind:?}: {full}");
        assert!(!super::super::tool_is_groupable_exploration(&tool));
    }
}
