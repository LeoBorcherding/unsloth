use super::support::*;

#[test]
fn file_change_diff_semantic_style_width_matrix() {
    assert_edit_profile_semantic_styles();
    assert_context_syntax_role_transition();
    assert_wrapped_continuation_background();
    assert_wide_sign_line_gutters();
}

fn assert_edit_profile_semantic_styles() {
    let tool = edit_tool_with_file_change_profile("src/main.rs", "removed\n", "added\n", 1);
    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview).lines;
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();
    let removed = lines
        .iter()
        .find(|line| line_text(line).contains("-1  removed"))
        .expect("edit profile: deletion line");
    let added = lines
        .iter()
        .find(|line| line_text(line).contains("+1  added"))
        .expect("edit profile: addition line");
    assert_eq!(
        rendered[1], "  src/main.rs · +1 -1 · 1 replacement",
        "edit profile summary"
    );
    assert_eq!(
        span_fg(&lines[1], "+1"),
        Some(theme::success_color()),
        "edit profile addition count"
    );
    assert_eq!(
        span_fg(&lines[1], "-1"),
        Some(theme::error_color()),
        "edit profile deletion count"
    );
    assert_eq!(
        removed
            .spans
            .iter()
            .find(|span| span.content.as_ref().starts_with('-'))
            .expect("deletion gutter")
            .style
            .bg,
        Some(theme::diff_deletion_bg()),
        "edit profile deletion role"
    );
    assert_eq!(
        added
            .spans
            .iter()
            .find(|span| span.content.as_ref().starts_with('+'))
            .expect("addition gutter")
            .style
            .bg,
        Some(theme::diff_addition_bg()),
        "edit profile addition role"
    );
    assert_eq!(
        removed.spans.last().expect("deletion padding").style.bg,
        Some(theme::diff_deletion_bg()),
        "edit profile padded deletion background"
    );
    assert_eq!(
        added.spans.last().expect("addition padding").style.bg,
        Some(theme::diff_addition_bg()),
        "edit profile padded addition background"
    );
    for forbidden in ["--- old", "+++ new", "@@", "old -", "new +"] {
        assert!(
            !rendered.iter().any(|line| line.contains(forbidden)),
            "edit profile omits raw diff artifact {forbidden:?}"
        );
    }
}

fn assert_context_syntax_role_transition() {
    let tool = edit_tool_with_file_change_profile(
        "src/main.rs",
        "fn main() {\n    let value = 1;\n    removed();\n}\n",
        "fn main() {\n    let value = 1;\n    added();\n}\n",
        1,
    );
    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview).lines;
    let context = lines
        .iter()
        .find(|line| line_text(line).contains("let value = 1;"))
        .expect("syntax context case");
    assert!(
        context
            .spans
            .iter()
            .skip(2)
            .any(|span| !span.content.trim().is_empty() && span.style.fg != theme::body_style().fg),
        "syntax context role transition"
    );
}

fn assert_wrapped_continuation_background() {
    let long_line = "Mimir is a Cargo workspace of Rust runtime crates that back Mimir sessions, permissions, tools, and transcript rendering.\n";
    let tool = edit_tool_with_file_change_profile("src/main.rs", "", long_line, 1);
    let lines = tool_lines(&tool, 72, ToolOutputMode::Preview).lines;
    let continuation = lines
        .iter()
        .find(|line| line_text(line).contains("transcript rendering"))
        .expect("wrapped continuation case");
    assert!(
        continuation
            .spans
            .iter()
            .skip(1)
            .all(|span| span.style.bg == Some(theme::diff_addition_bg())),
        "wrapped continuation background"
    );
}

fn assert_wide_sign_line_gutters() {
    let diff = "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -9,2 +9,3 @@\n context\n-old\n+new\n+more";
    let tool = tool_with_input_kind(
        "edit_file",
        ToolDisplayKind::FileChange,
        json!({ "file_path": "src/lib.rs" }),
        Some(diff),
    );
    let rendered = rendered_rows(&tool, 80, ToolOutputMode::Preview);
    for expected in [
        "      9  context",
        "    -10  old",
        "    +10  new",
        "    +11  more",
    ] {
        assert!(
            rendered.iter().any(|line| line.trim_end() == expected),
            "wide sign/line gutter case {expected:?}"
        );
    }
    assert!(
        !rendered
            .iter()
            .any(|line| line.contains("old -") || line.contains("new +")),
        "wide gutters preserve sign-before-line ordering"
    );
}

#[test]
fn multi_file_change_rows_keep_paths_readable() {
    let mut tool = tool_with_input_kind(
        "plugin_edit",
        ToolDisplayKind::FileChange,
        json!({ "paths": ["src/main.rs", "src/lib.rs"] }),
        Some("Edited files."),
    );
    tool.output_profile = Some(ToolOutputProfile::FileChange(FileChangeProfile {
        files: vec![
            FileChangeFile::from_text_diff(
                "src/main.rs",
                FileChangeStatus::Updated,
                "old\n",
                "new\n",
                Some(1),
                3,
            ),
            FileChangeFile::from_text_diff(
                "src/lib.rs",
                FileChangeStatus::Updated,
                "old\n",
                "new\n",
                Some(1),
                3,
            ),
        ],
    }));

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview).lines;
    let summary = lines
        .iter()
        .find(|line| line_text(line).contains("src/main.rs · updated"))
        .expect("multi-file summary row should render");

    assert_eq!(span_fg(summary, "src/main.rs"), theme::body_style().fg);
    assert_eq!(span_fg(summary, "updated"), theme::muted_style().fg);
}

#[test]
fn unavailable_counts_never_render_as_zero_and_binary_is_metadata() {
    let mut tool = tool_with_input_kind(
        "plugin_edit",
        ToolDisplayKind::FileChange,
        json!({}),
        Some("Public report."),
    );
    let mut binary = FileChangeFile::from_text_diff(
        "asset.bin",
        FileChangeStatus::Updated,
        "binary before",
        "binary after",
        None,
        1,
    );
    binary.additions = None;
    binary.deletions = None;
    binary.binary = true;
    let mut known =
        FileChangeFile::from_text_diff("file.rs", FileChangeStatus::Updated, "old", "new", None, 1);
    known.partial = true;
    known.truncated = true;
    tool.output_profile = Some(ToolOutputProfile::FileChange(FileChangeProfile {
        files: vec![binary, known],
    }));
    let rows = rendered_rows(&tool, 180, ToolOutputMode::Full).join("\n");
    assert!(rows.contains("added count unavailable") && rows.contains("removed count unavailable"));
    assert!(
        rows.contains("Binary change")
            && rows.contains("Partial diff")
            && rows.contains("Truncated diff")
    );
    assert!(!rows.contains("binary before") && !rows.contains("binary after"));
    assert!(!rows.contains("+0") && !rows.contains("-0"));
}

#[test]
fn narrow_diff_output_keeps_plain_unified_lines() {
    let diff = "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1 +1 @@\n-old\n+new";
    let tool = tool_with_input_kind(
        "edit_file",
        ToolDisplayKind::FileChange,
        json!({ "file_path": "src/lib.rs" }),
        Some(diff),
    );

    let rendered = rendered_rows(&tool, 40, ToolOutputMode::Preview);

    assert!(rendered.iter().any(|line| line.trim_end() == "    - old"));
    assert!(rendered.iter().any(|line| line.trim_end() == "    + new"));
    assert!(!rendered.iter().any(|line| line.contains("old -")));
    assert!(!rendered.iter().any(|line| line.contains("new +")));
}

#[test]
fn wide_replacement_diff_stays_unified() {
    let diff = "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -9,2 +9,3 @@\n context\n-old\n+new\n+more";
    let tool = tool_with_input_kind(
        "edit_file",
        ToolDisplayKind::FileChange,
        json!({ "file_path": "src/lib.rs" }),
        Some(diff),
    );

    let rendered = rendered_rows(&tool, 140, ToolOutputMode::Preview);

    assert!(!rendered.iter().any(|line| line.contains("before")));
    assert!(!rendered.iter().any(|line| line.contains("after")));
    let context_line = rendered
        .iter()
        .find(|line| line.contains("context"))
        .expect("split diff should include context");
    assert!(context_line.contains(" 9  context"));
    assert!(!context_line.contains("-9  context"));
    assert!(!context_line.contains("+9  context"));
    assert!(
        rendered
            .iter()
            .any(|line| line.trim_end() == "    -10  old")
    );
    assert!(
        rendered
            .iter()
            .any(|line| line.trim_end() == "    +10  new")
    );
    assert!(
        rendered
            .iter()
            .any(|line| line.trim_end() == "    +11  more")
    );
    assert!(!rendered.iter().any(|line| line.contains("10 old │")));
    assert!(!rendered.iter().any(|line| line.contains("10 new │")));
}

#[test]
fn wide_insert_only_diff_stays_unified() {
    let diff = "--- old\n+++ new\n@@ -11,2 +11,6 @@\n ## Section 2\n text\n+\n+## Section 3\n+new content\n+more";
    let tool = tool_with_input_kind(
        "edit_file",
        ToolDisplayKind::FileChange,
        json!({ "file_path": "sample.txt" }),
        Some(diff),
    );

    let rendered = rendered_rows(&tool, 140, ToolOutputMode::Preview);

    assert!(
        rendered
            .iter()
            .any(|line| line.trim_end() == "    +14  ## Section 3")
    );
    assert!(!rendered.iter().any(|line| line.contains("old │")));
    assert!(!rendered.iter().any(|line| line.contains("new │")));
}

#[test]
fn compact_file_write_preview_renders_created_file_diff() {
    let mut tool = tool_with_input_presentation(
        "write_file",
        RuntimeToolPresentation::new(ToolDisplayKind::FileChange, "Created file")
            .with_preview(ToolPreviewPolicy::Compact),
        json!({ "file_path": "sample.txt" }),
        Some("File created successfully at: /home/alice/code/mimir/sample.txt"),
    );
    tool.output_profile = Some(ToolOutputProfile::FileChange(FileChangeProfile::single(
        FileChangeFile::from_text_diff(
            "sample.txt",
            FileChangeStatus::Created,
            "",
            "hello\nworld\n",
            None,
            3,
        ),
    )));

    let preview = rendered_rows(&tool, 80, ToolOutputMode::Preview);
    let full = rendered_rows(&tool, 80, ToolOutputMode::Full);

    assert_eq!(preview[0], "◆︎ Created file");
    assert!(
        preview
            .iter()
            .any(|line| line.contains("sample.txt · created") && line.contains("+2 -0"))
    );
    assert!(preview.iter().any(|line| line.contains("+1  hello")));
    assert!(preview.iter().any(|line| line.contains("+2  world")));
    assert!(full.iter().any(|line| line.contains("+1  hello")));
}

#[test]
fn compact_file_write_preview_caps_large_created_file_diff() {
    use std::fmt::Write as _;

    let mut content = String::new();
    for line in 1..=120 {
        writeln!(&mut content, "line-{line}").expect("writing test content should succeed");
    }
    let mut tool = tool_with_input_presentation(
        "write_file",
        RuntimeToolPresentation::new(ToolDisplayKind::FileChange, "Created file")
            .with_preview(ToolPreviewPolicy::Compact),
        json!({ "file_path": "generated.txt" }),
        Some("File created successfully at: /home/alice/code/mimir/generated.txt"),
    );
    tool.output_profile = Some(ToolOutputProfile::FileChange(FileChangeProfile::single(
        FileChangeFile::from_text_diff(
            "generated.txt",
            FileChangeStatus::Created,
            "",
            &content,
            None,
            3,
        ),
    )));

    let preview = rendered_rows(&tool, 80, ToolOutputMode::Preview);
    let full = rendered_rows(&tool, 80, ToolOutputMode::Full);

    assert!(
        preview
            .iter()
            .any(|line| line.contains("generated.txt · created") && line.contains("+120 -0"))
    );
    assert!(preview.iter().any(|line| line.contains("line-1")));
    assert!(!preview.iter().any(|line| line.contains("line-120")));
    assert!(preview.iter().any(|line| line.contains("Ctrl+T to expand")));
    assert!(full.iter().any(|line| line.contains("line-120")));
}

#[test]
fn failed_file_change_uses_error_lifecycle_label() {
    let mut tool = tool_with_input_presentation(
        "edit_file",
        RuntimeToolPresentation::new(ToolDisplayKind::FileChange, "Editing failed"),
        json!({ "file_path": "sample.txt" }),
        Some("You must Read 'sample.txt' before editing it."),
    );
    tool.status = ToolStatus::Error;

    let rendered = rendered_rows(&tool, 80, ToolOutputMode::Preview);

    assert_eq!(rendered[0], "◆︎ Editing failed");
    assert_eq!(rendered[1], "  sample.txt");
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("You must Read 'sample.txt'"))
    );
}

#[test]
fn created_and_deleted_file_change_profiles_keep_status_labels() {
    let mut created = tool_with_input_kind(
        "write_file",
        ToolDisplayKind::FileChange,
        json!({ "file_path": "new.txt" }),
        Some("created"),
    );
    created.output_profile = Some(ToolOutputProfile::FileChange(FileChangeProfile::single(
        FileChangeFile::from_text_diff(
            "new.txt",
            FileChangeStatus::Created,
            "",
            "hello\n",
            None,
            1,
        ),
    )));

    let mut deleted = tool_with_input_kind(
        "edit_file",
        ToolDisplayKind::FileChange,
        json!({ "file_path": "old.txt" }),
        Some("deleted"),
    );
    deleted.output_profile = Some(ToolOutputProfile::FileChange(FileChangeProfile::single(
        FileChangeFile::from_text_diff("old.txt", FileChangeStatus::Deleted, "bye\n", "", None, 1),
    )));

    let created_rendered = rendered_rows(&created, 80, ToolOutputMode::Preview);
    let deleted_rendered = rendered_rows(&deleted, 80, ToolOutputMode::Preview);

    assert!(
        created_rendered
            .iter()
            .any(|line| { line.contains("new.txt · created") && line.contains("+1 -0") })
    );
    assert!(
        deleted_rendered
            .iter()
            .any(|line| { line.contains("old.txt · deleted") && line.contains("+0 -1") })
    );
}

#[test]
fn edit_file_profile_renders_file_change() {
    let mut tool = tool_with_input_kind(
        "edit_file",
        ToolDisplayKind::FileChange,
        json!({"path": "README.md", "old_string": "old", "new_string": "new"}),
        Some(
            "Edited README.md: replaced 1 occurrence at line 1 (+1, -1 lines).\n\n```text\n1\tnew\n```",
        ),
    );
    tool.output_profile = Some(ToolOutputProfile::FileChange(FileChangeProfile::single(
        FileChangeFile::from_text_diff(
            "README.md",
            FileChangeStatus::Updated,
            "old\n",
            "new\n",
            None,
            3,
        ),
    )));

    let rendered = rendered_rows(&tool, 80, ToolOutputMode::Preview);

    assert_eq!(rendered[1], "  README.md · +1 -1");
    assert!(rendered.iter().any(|line| line.contains("-1  old")));
    assert!(rendered.iter().any(|line| line.contains("+1  new")));
    assert!(!rendered.iter().any(|line| line.contains("old_string")));
    assert!(
        !rendered
            .iter()
            .any(|line| line.contains("Edited README.md: replaced"))
    );
}

#[test]
fn file_change_lead_is_plural_for_multi_file_change() {
    let mut tool = tool_with_input_kind(
        "plugin_edit",
        ToolDisplayKind::FileChange,
        json!({ "paths": ["README.md", "Cargo.toml"] }),
        Some("Edited 2 files."),
    );
    tool.output_profile = Some(ToolOutputProfile::FileChange(FileChangeProfile {
        files: vec![
            FileChangeFile::from_text_diff(
                "README.md",
                FileChangeStatus::Updated,
                "old\n",
                "new\n",
                Some(1),
                3,
            ),
            FileChangeFile::from_text_diff(
                "Cargo.toml",
                FileChangeStatus::Updated,
                "old\n",
                "new\n",
                Some(1),
                3,
            ),
        ],
    }));

    let rendered = rendered_rows(&tool, 80, ToolOutputMode::Preview);

    assert_eq!(rendered[1], "  2 files · +2 -2");
}
