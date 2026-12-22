use super::support::*;

#[test]
fn full_output_gets_clipped_footer_at_guardrail() {
    let tool = tool_with_kind(
        "shell",
        ToolDisplayKind::Shell,
        "",
        Some(&"x".repeat(FULL_MAX_CHARS + 1)),
    );

    let rendered = rendered_rows(&tool, 80, ToolOutputMode::Full);

    assert!(
        rendered
            .iter()
            .any(|line| line.contains("output clipped for terminal"))
    );
}
