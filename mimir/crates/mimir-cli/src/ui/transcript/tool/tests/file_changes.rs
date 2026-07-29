use super::support::*;

#[test]
fn edit_profile_uses_semantic_diff_styles() {
    let tool = edit_tool_with_file_change_profile("src/main.rs", "removed\n", "added\n", 1);

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();
    let removed = lines
        .iter()
        .find(|line| line_text(line).contains("-1  removed"))
        .expect("deletion line should render");
    let added = lines
        .iter()
        .find(|line| line_text(line).contains("+1  added"))
        .expect("addition line should render");

    assert_eq!(rendered[1], "│ src/main.rs · +1 -1 · 1 replacement");
    assert_eq!(
        lines[1]
            .spans
            .iter()
            .find(|span| span.content.as_ref() == "+1")
            .expect("addition count should render")
            .style
            .fg,
        Some(theme::success_color())
    );
    assert_eq!(
        lines[1]
            .spans
            .iter()
            .find(|span| span.content.as_ref() == "-1")
            .expect("deletion count should render")
            .style
            .fg,
        Some(theme::error_color())
    );
    assert!(!rendered.iter().any(|line| line.contains("--- old")));
    assert!(!rendered.iter().any(|line| line.contains("+++ new")));
    assert!(!rendered.iter().any(|line| line.contains("@@")));
    assert!(!rendered.iter().any(|line| line.contains("old -")));
    assert!(!rendered.iter().any(|line| line.contains("new +")));
    assert_eq!(
        removed
            .spans
            .iter()
            .find(|span| span.content.as_ref().starts_with('-'))
            .expect("deletion gutter should render")
            .style
            .bg,
        Some(theme::diff_deletion_bg())
    );
    assert_eq!(
        added
            .spans
            .iter()
            .find(|span| span.content.as_ref().starts_with('+'))
            .expect("addition gutter should render")
            .style
            .bg,
        Some(theme::diff_addition_bg())
    );
    assert_eq!(
        removed
            .spans
            .last()
            .expect("deletion line should have padded background")
            .style
            .bg,
        Some(theme::diff_deletion_bg())
    );
    assert_eq!(
        added
            .spans
            .last()
            .expect("addition line should have padded background")
            .style
            .bg,
        Some(theme::diff_addition_bg())
    );
}

#[test]
fn multi_file_change_rows_keep_paths_readable() {
    let mut tool = tool_with_input_kind(
        "edit_file",
        ToolDisplayKind::FileChange,
        json!({ "files": ["src/main.rs", "src/lib.rs"] }),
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

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview);
    let summary = lines
        .iter()
        .find(|line| line_text(line).contains("src/main.rs · updated"))
        .expect("multi-file summary row should render");

    assert_eq!(span_fg(summary, "src/main.rs"), theme::body_style().fg);
    assert_eq!(span_fg(summary, "updated"), theme::muted_style().fg);
}

#[test]
fn file_change_context_lines_use_syntax_highlighting() {
    let tool = edit_tool_with_file_change_profile(
        "src/main.rs",
        "fn main() {\n    let value = 1;\n    removed();\n}\n",
        "fn main() {\n    let value = 1;\n    added();\n}\n",
        1,
    );

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview);
    let context = lines
        .iter()
        .find(|line| line_text(line).contains("let value = 1;"))
        .expect("unchanged context line should render");

    assert!(context.spans.iter().skip(2).any(|span| {
        !span.content.trim().is_empty() && span.style.fg != theme::body_style().fg
    }));
}

#[test]
fn wrapped_diff_rows_paint_continuation_indent_background() {
    let long_line = "Cersei is a Cargo workspace of Rust runtime crates that back Mimir sessions, permissions, tools, and transcript rendering.\n";
    let tool = edit_tool_with_file_change_profile("src/main.rs", "", long_line, 1);

    let lines = tool_lines(&tool, 72, ToolOutputMode::Preview);
    let continuation = lines
        .iter()
        .find(|line| line_text(line).contains("transcript rendering"))
        .expect("wrapped addition continuation should render");

    for span in continuation.spans.iter().skip(1) {
        assert_eq!(span.style.bg, Some(theme::diff_addition_bg()));
    }
}

#[test]
fn wide_diff_output_uses_sign_line_gutters() {
    let diff = "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -9,2 +9,3 @@\n context\n-old\n+new\n+more";
    let tool = tool_with_input_kind(
        "edit_file",
        ToolDisplayKind::FileChange,
        json!({ "file_path": "src/lib.rs" }),
        Some(diff),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered.iter().any(|line| line == "│     9  context"));
    assert!(
        rendered
            .iter()
            .any(|line| line.trim_end() == "│   -10  old")
    );
    assert!(
        rendered
            .iter()
            .any(|line| line.trim_end() == "│   +10  new")
    );
    assert!(
        rendered
            .iter()
            .any(|line| line.trim_end() == "│   +11  more")
    );
    assert!(!rendered.iter().any(|line| line.contains("old -")));
    assert!(!rendered.iter().any(|line| line.contains("new +")));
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

    let rendered = tool_lines(&tool, 40, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered.iter().any(|line| line.trim_end() == "│   - old"));
    assert!(rendered.iter().any(|line| line.trim_end() == "│   + new"));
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

    let rendered = tool_lines(&tool, 140, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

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
            .any(|line| line.trim_end() == "│   -10  old")
    );
    assert!(
        rendered
            .iter()
            .any(|line| line.trim_end() == "│   +10  new")
    );
    assert!(
        rendered
            .iter()
            .any(|line| line.trim_end() == "│   +11  more")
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

    let rendered = tool_lines(&tool, 140, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(
        rendered
            .iter()
            .any(|line| line.trim_end() == "│   +14  ## Section 3")
    );
    assert!(!rendered.iter().any(|line| line.contains("old │")));
    assert!(!rendered.iter().any(|line| line.contains("new │")));
}

#[test]
fn compact_file_create_preview_renders_created_file_diff() {
    let mut tool = tool_with_input_presentation(
        "create",
        RuntimeToolPresentation::new(ToolDisplayKind::FileChange)
            .with_labels(ToolDisplayLabels::new().success("Created file"))
            .with_preview(ToolPreviewPolicy::Compact),
        json!({ "file_path": "sample.txt" }),
        Some("File created successfully at: /home/alice/code/cersei/sample.txt"),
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

    let preview = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let full = tool_lines(&tool, 80, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(preview[0], "● Created file");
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
fn compact_file_create_preview_caps_large_created_file_diff() {
    use std::fmt::Write as _;

    let mut content = String::new();
    for line in 1..=120 {
        writeln!(&mut content, "line-{line}").expect("writing test content should succeed");
    }
    let mut tool = tool_with_input_presentation(
        "create",
        RuntimeToolPresentation::new(ToolDisplayKind::FileChange)
            .with_labels(ToolDisplayLabels::new().success("Created file"))
            .with_preview(ToolPreviewPolicy::Compact),
        json!({ "file_path": "generated.txt" }),
        Some("File created successfully at: /home/alice/code/cersei/generated.txt"),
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

    let preview = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let full = tool_lines(&tool, 80, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(
        preview
            .iter()
            .any(|line| line.contains("generated.txt · created") && line.contains("+120 -0"))
    );
    assert!(preview.iter().any(|line| line.contains("line-1")));
    assert!(!preview.iter().any(|line| line.contains("line-120")));
    assert!(
        preview
            .iter()
            .any(|line| line.contains("ctrl+t to see the full output"))
    );
    assert!(full.iter().any(|line| line.contains("line-120")));
}

#[test]
fn failed_file_change_uses_error_lifecycle_label() {
    let mut tool = tool_with_input_presentation(
        "edit_file",
        RuntimeToolPresentation::new(ToolDisplayKind::FileChange).with_labels(
            ToolDisplayLabels::new()
                .success("Edited files")
                .error("Editing failed"),
        ),
        json!({ "file_path": "sample.txt" }),
        Some("You must Read 'sample.txt' before editing it."),
    );
    tool.status = ToolStatus::Error;

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Editing failed");
    assert_eq!(rendered[1], "│ sample.txt");
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("You must Read 'sample.txt'"))
    );
}

#[test]
fn created_and_deleted_file_change_profiles_keep_status_labels() {
    let mut created = tool_with_input_kind(
        "create",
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

    let created_rendered = tool_lines(&created, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let deleted_rendered = tool_lines(&deleted, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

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
        json!({
            "files": [{"path": "README.md", "edits": [{"anchor": "old", "text": "new\\n"}]}]
        }),
        Some("Applied 1/1 edit(s) successfully (+1, -1 lines)."),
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

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[1], "│ README.md · +1 -1");
    assert!(rendered.iter().any(|line| line.contains("-1  old")));
    assert!(rendered.iter().any(|line| line.contains("+1  new")));
    assert!(!rendered.iter().any(|line| line.contains("edits")));
    assert!(
        !rendered
            .iter()
            .any(|line| line.contains("Applied 1/1 edit"))
    );
}

#[test]
fn edit_file_lead_is_plural_for_multi_file_change() {
    let mut tool = tool_with_input_kind(
        "edit_file",
        ToolDisplayKind::FileChange,
        json!({
            "files": [
                {"path": "README.md", "edits": [{"anchor": "old", "text": "new\\n"}]},
                {"path": "Cargo.toml", "edits": [{"anchor": "old", "text": "new\\n"}]}
            ]
        }),
        Some("Applied 2/2 edit(s) successfully (+2, -2 lines)."),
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

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[1], "│ 2 files · +2 -2");
}
