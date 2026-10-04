//! String-replacement coverage: placement, content, I/O, stale views,
//! concurrency, and the call shapes models send.

use super::*;
use crate::file_access::{CallOrder, CallTurn};
use crate::file_read::ReadFileTool;
use serde_json::json;
use std::path::PathBuf;
use std::time::{Duration, Instant};

struct Fixture {
    temp: tempfile::TempDir,
    ctx: ToolContext,
}

impl Fixture {
    /// `sample.txt` holding `text`, as this agent last read it.
    fn new(text: &str) -> Self {
        let fixture = Self::unread(text);
        fixture.ctx.tool_runtime.record_file_context(
            &fixture.path(),
            text,
            crate::FileContextSource::ReadTool,
        );
        fixture
    }

    /// `sample.txt` holding `text`, never read by this agent.
    fn unread(text: &str) -> Self {
        let temp = tempfile::tempdir().unwrap();
        std::fs::write(temp.path().join("sample.txt"), text).unwrap();
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        Self { temp, ctx }
    }

    fn path(&self) -> PathBuf {
        self.temp.path().join("sample.txt")
    }

    async fn edit(&self, old: &str, new: &str) -> ToolResult {
        self.call(json!({"path": "sample.txt", "old_string": old, "new_string": new}))
            .await
    }

    async fn call(&self, input: Value) -> ToolResult {
        EditFileTool.execute(input, &self.ctx).await
    }

    fn text(&self) -> String {
        std::fs::read_to_string(self.path()).unwrap()
    }
}

/// Asserts a failed edit left the file as it was.
fn assert_refused(result: &ToolResult, fixture: &Fixture, before: &str, expected: &str) {
    assert!(result.is_error, "{}", result.content);
    assert!(result.content.contains(expected), "{}", result.content);
    assert_eq!(fixture.text(), before);
}

// ─── Placement ───────────────────────────────────────────────────────────────

#[tokio::test]
async fn an_exact_unique_match_is_replaced_and_shown_with_line_numbers() {
    let fixture = Fixture::new("fn main() {\n    let x = 1;\n}\n");
    let result = fixture.edit("let x = 1;", "let x = 2;").await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "fn main() {\n    let x = 2;\n}\n");
    assert!(
        result
            .content
            .starts_with("Edited sample.txt: replaced 1 occurrence at line 2 (+1, -1 lines)."),
        "{}",
        result.content
    );
    assert!(result.content.contains("2\t    let x = 2;"));
    assert!(!result.content.contains("Corrections:"));
    let ToolOutputProfile::FileChange(profile) = result.output_profile else {
        panic!("file change profile");
    };
    assert_eq!(profile.files[0].path, "sample.txt");
    assert_eq!(profile.files[0].replacements, Some(1));
}

#[tokio::test]
async fn an_absolute_path_is_named_as_read_and_grep_name_it() {
    let fixture = Fixture::new("let x = 1;\n");
    let result = fixture
        .call(json!({"path": fixture.path(), "old_string": "x = 1", "new_string": "x = 2"}))
        .await;
    assert!(
        result.content.starts_with("Edited sample.txt: "),
        "{}",
        result.content
    );
    let ToolOutputProfile::FileChange(profile) = result.output_profile else {
        panic!("file change profile");
    };
    assert_eq!(profile.files[0].path, "sample.txt");
}

#[tokio::test]
async fn several_matches_are_rejected_with_every_place_unless_replace_all() {
    let before = "a = 1\nb = 2\na = 1\n";
    let fixture = Fixture::new(before);
    let result = fixture.edit("a = 1", "a = 3").await;
    assert_refused(&result, &fixture, before, "matches 2 places (lines 1, 3)");
    assert_eq!(result.retry_policy, ToolRetryPolicy::Retryable);
    assert!(result.content.contains("or set replace_all"));
    assert!(result.content.contains("3\ta = 1"));

    let result = fixture
        .call(json!({"path": "sample.txt", "old_string": "a = 1", "new_string": "a = 3", "replace_all": true}))
        .await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "a = 3\nb = 2\na = 3\n");
    assert!(
        result
            .content
            .contains("replaced 2 occurrences at lines 1, 3")
    );
}

#[tokio::test]
async fn overlapping_exact_matches_are_ambiguous_and_never_replaced_all() {
    let fixture = Fixture::new("aaa\n");
    let result = fixture.edit("aa", "b").await;
    assert_refused(&result, &fixture, "aaa\n", "matches 2 places (line 1)");
    let result = fixture
        .call(json!({"path": "sample.txt", "old_string": "aa", "new_string": "b", "replace_all": true}))
        .await;
    assert_refused(
        &result,
        &fixture,
        "aaa\n",
        "occurrences of old_string overlap",
    );
}

#[tokio::test]
async fn ambiguity_never_falls_through_to_a_looser_level() {
    let before = "    x = 1\n\n  x = 1\n";
    let fixture = Fixture::new(before);
    let result = fixture.edit("x = 1 ", "x = 2").await;
    assert_refused(
        &result,
        &fixture,
        before,
        "matches 2 places ignoring whitespace at the start and end of lines (lines 1, 3)",
    );
}

#[tokio::test]
async fn replace_all_applies_only_to_exact_and_trimmed_matches() {
    let fixture = Fixture::new("  a\n  b\nx\n    a\n    b\n");
    let result = fixture
        .call(json!({"path": "sample.txt", "old_string": "a\nb", "new_string": "a\nc", "replace_all": true}))
        .await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "  a\n  c\nx\n    a\n    c\n");

    let before = "title = “A”\nx = 1\n";
    let fixture = Fixture::new(before);
    let result = fixture
        .call(json!({"path": "sample.txt", "old_string": "title = \"A\"\nx = 1", "new_string": "title = \"A\"\nx = 2", "replace_all": true}))
        .await;
    assert_refused(
        &result,
        &fixture,
        before,
        "replace_all needs it to match exactly",
    );
}

#[tokio::test]
async fn a_block_of_another_length_is_not_matched() {
    let before = "start();\n    one();\n    two();\n    three();\nfinish();\n";
    let fixture = Fixture::new(before);
    let result = fixture
        .edit(
            "start();\n    one();\n    three();\nfinish();",
            "start();\n    one();\n    four();\nfinish();",
        )
        .await;
    assert_refused(&result, &fixture, before, "old_string was not found");
}

#[tokio::test]
async fn generic_lines_never_place_a_similar_block() {
    // Generic first and last lines do not anchor drifted lines between.
    let before = "{\n    let value = compute(1);\n    finish(value);\n}\n";
    let fixture = Fixture::new(before);
    let result = fixture
        .edit(
            "{\n    let value = compute(2);\n    finish(value, 0);\n}",
            "{\n    let value = compute(2);\n    finish(value, 1);\n}",
        )
        .await;
    assert_refused(&result, &fixture, before, "old_string was not found");

    // Nor do generic lines alone around one differing line.
    let before = "{\n    compute(1);\n}\n";
    let fixture = Fixture::new(before);
    let result = fixture
        .edit("{\n    compute(2);\n}", "{\n    compute(3);\n}")
        .await;
    assert_refused(&result, &fixture, before, "old_string was not found");
}

#[tokio::test]
async fn a_block_misquoted_in_one_line_keeps_the_files_line_unless_it_changes() {
    let before = "    elif flag and secondary:\n        text = split(opts)\n    else:\n        text = str(value)\n";
    let fixture = Fixture::new(before);
    let misquoted = "    if flag and secondary:\n        text = split(opts)\n    else:\n        text = str(value)";
    let result = fixture
        .edit(misquoted, &misquoted.replace("if flag", "if not flag"))
        .await;
    assert_refused(
        &result,
        &fixture,
        before,
        "line 1 of old_string differs from the file there",
    );

    let result = fixture
        .edit(misquoted, &misquoted.replace("str(value)", "value.name"))
        .await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), before.replace("str(value)", "value.name"));
    assert!(
        result.content.contains(
            "old_string matched lines 1-4 in every line but its line 1 (the file has `elif flag and secondary:` there)"
        ),
        "{}",
        result.content
    );
    assert!(result.content.contains("the file's text was kept"));
}

#[tokio::test]
async fn a_block_ending_on_a_blank_line_shows_that_line() {
    let before = "def f():\n    return 1\n\n\nclass Fish:\n    pass\n";
    let fixture = Fixture::new(before);
    let result = fixture
        .edit(
            "def f():\n    return 1\n\nclass Fish:",
            "def f():\n    return 2\n\n    class Fish:",
        )
        .await;
    assert_refused(
        &result,
        &fixture,
        before,
        "line 4 of old_string differs from the file there",
    );
    assert!(
        result.content.contains("old_string matched lines 1-4 in every line but its line 4 (the file has a blank line there)"),
        "{}",
        result.content
    );
    assert!(result.content.contains("\n4\t\n```"), "{}", result.content);
}

#[tokio::test]
async fn blocks_misquoted_in_one_line_each_are_ambiguous() {
    let before = "open(a)\nwork()\nclose()\nopen(b)\nwork()\nclose()\n";
    let fixture = Fixture::new(before);
    let result = fixture
        .edit("open(c)\nwork()\nclose()", "open(c)\nwork(1)\nclose()")
        .await;
    assert_refused(
        &result,
        &fixture,
        before,
        "matches 2 places as similar blocks (lines 1, 4)",
    );
}

#[tokio::test]
async fn two_similar_blocks_are_ambiguous() {
    let before =
        "fn a() {\n    let x = 1;\n    done(x)\n}\nfn a() {\n    let x = 2;\n    done(x)\n}\n";
    let fixture = Fixture::new(before);
    let result = fixture
        .edit(
            "fn a() {\n    let x = 3;\n    done(x)",
            "fn a() {\n    let x = 3;\n    done(x + 1)",
        )
        .await;
    assert_refused(
        &result,
        &fixture,
        before,
        "matches 2 places by its first and last lines",
    );
}

#[tokio::test]
async fn a_block_with_drifted_context_keeps_the_files_lines() {
    let before = "fn total(items: &[u32]) -> u32 {\n    let mut sum = 0;\n    for item in items {\n        sum += item;\n    }\n    sum\n}\n";
    let fixture = Fixture::new(before);
    let drifted = "fn total(items: &[u32]) -> u32 {\n    let mut sum = 0u32;\n    for item in items {\n        sum += *item;\n    }\n    sum";
    // Changing a line the model misremembered is refused.
    let result = fixture
        .edit(drifted, &drifted.replace("*item;", "*item * 2;"))
        .await;
    assert_refused(
        &result,
        &fixture,
        before,
        "line 4 of old_string differs from the file there",
    );

    let changed = format!(
        "{}\n    sum * 2",
        drifted.strip_suffix("\n    sum").unwrap()
    );
    let result = fixture.edit(drifted, &changed).await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(
        fixture.text(),
        before.replace("    sum\n}", "    sum * 2\n}")
    );
    assert!(
        result.content.contains("by its first and last lines"),
        "{}",
        result.content
    );
}

#[tokio::test]
async fn a_grep_gutter_on_one_line_counts_only_on_its_line() {
    let lines = (1..=13)
        .map(|number| {
            if number == 3 {
                "30".to_string()
            } else {
                format!("line {number}")
            }
        })
        .collect::<Vec<_>>();
    let before = lines.join("\n") + "\n";
    let fixture = Fixture::new(&before);
    let result = fixture.edit("12:30", "13:45").await;
    assert_refused(&result, &fixture, &before, "old_string was not found");
}

#[tokio::test]
async fn tab_separated_and_fenced_text_is_matched_as_written_first() {
    let fixture = Fixture::new("id\tname\n1\tfoo\n2\tbar\n");
    let result = fixture.edit("1\tfoo\n2\tbar", "1\tFOO\n2\tbar").await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "id\tname\n1\tFOO\n2\tbar\n");
    assert!(!result.content.contains("removed"));

    let fixture = Fixture::new("Intro\n```sh\nmake\n```\n");
    let result = fixture
        .edit("```sh\nmake\n```", "```sh\nmake all\n```")
        .await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "Intro\n```sh\nmake all\n```\n");
}

#[tokio::test]
async fn copied_read_and_grep_gutters_are_stripped() {
    let fixture = Fixture::new("alpha\nbeta\ngamma\n");
    let result = fixture.edit("2\tbeta\n3\tgamma", "2\tBETA\n3\tGAMMA").await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "alpha\nBETA\nGAMMA\n");
    assert!(
        result
            .content
            .contains("removed line numbers (N<TAB>) copied from tool output before matching"),
        "{}",
        result.content
    );

    let result = fixture.edit("1:alpha\n2-BETA", "alpha\nbeta").await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "alpha\nbeta\nGAMMA\n");

    let before = fixture.text();
    let result = fixture.edit("2\tbeta", "2\tbeta\nnew line").await;
    assert_refused(&result, &fixture, &before, "on some lines only");
}

#[tokio::test]
async fn new_string_numbers_from_elsewhere_are_kept_as_text() {
    // A tab-separated file: old_string was copied with its read gutter,
    // new_string without one, so its leading `1\t` is a column.
    let before = "id\tname\n1\tfoo\n";
    let fixture = Fixture::new(before);
    let result = fixture.edit("2\t1\tfoo", "1\tFOO").await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "id\tname\n1\tFOO\n");

    // Rows copied into both strings lose their gutters in both.
    let fixture = Fixture::new("one\ntwo\nthree\n");
    let result = fixture.edit("2\ttwo\n3\tthree", "2\tTWO\n3\tthree").await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "one\nTWO\nthree\n");
}

#[tokio::test]
async fn places_of_text_end_at_its_last_line() {
    // Unescaped `foo\n` ends at line 1 even though a blank line follows.
    let fixture = Fixture::new("foo\n\nbar\n");
    let result = fixture.edit("foo\\n", "baz\\n").await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "baz\n\nbar\n");
    assert!(
        result
            .content
            .contains("old_string matched line 1 after unescaping \\n"),
        "{}",
        result.content
    );
}

#[tokio::test]
async fn a_code_fence_around_old_string_is_removed() {
    let fixture = Fixture::new("x = 1\ny = 2\n");
    let result = fixture.edit("```python\nx = 1\n```", "x = 10").await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "x = 10\ny = 2\n");
    assert!(result.content.contains("removed a code fence"));
}

#[tokio::test]
async fn updated_rows_drive_a_follow_up_edit_without_rereading() {
    let fixture = Fixture::new("one\ntwo\nthree\n");
    let result = fixture.edit("two", "TWO").await;
    let row = result
        .content
        .lines()
        .find(|line| line.ends_with("\tTWO"))
        .expect("updated row")
        .to_string();
    let follow_up = fixture.edit(&row, "2\t2").await;
    assert!(!follow_up.is_error, "{}", follow_up.content);
    assert_eq!(fixture.text(), "one\n2\nthree\n");
}

// ─── Content ─────────────────────────────────────────────────────────────────

#[tokio::test]
async fn unchanged_lines_keep_typographic_characters_byte_exact() {
    let before = "title = “Report”\nrange = 1\u{2011}5\nnote =\u{a0}draft\u{200b}\ncount = 1\n";
    let fixture = Fixture::new(before);
    let result = fixture
        .edit(
            "title = \"Report\"\nrange = 1-5\nnote = draft\ncount = 1",
            "title = \"Report\"\nrange = 1-5\nnote = draft\ncount = 2",
        )
        .await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), before.replace("count = 1", "count = 2"));
    assert!(
        result.content.contains("typographic quotes"),
        "{}",
        result.content
    );
}

#[tokio::test]
async fn trailing_whitespace_survives_tolerant_edits() {
    let fixture = Fixture::new("a = 1   \nb = 2\n");
    let result = fixture.edit("a = 1\nb = 2", "a = 1\nb = 3").await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "a = 1   \nb = 3\n");

    // A rewritten line keeps the hard line break the model did not copy.
    let fixture = Fixture::new("Hello world  \nnext\n");
    let result = fixture.edit("Hello world\nnext", "Hello there\nnext").await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "Hello there  \nnext\n");
}

#[tokio::test]
async fn an_indentation_only_change_needs_an_exact_copy() {
    let before = "if a:\n    x = 1\n";
    let fixture = Fixture::new(before);
    let result = fixture.edit("if a:\n\tx = 1", "if a:\n        x = 1").await;
    assert_refused(
        &result,
        &fixture,
        before,
        "differ only in whitespace at the start and end of lines",
    );
}

#[tokio::test]
async fn a_uniformly_misindented_block_is_reindented_to_the_file() {
    let fixture = Fixture::new("class A:\n    def f(self):\n        return 1\n");
    let result = fixture
        .edit(
            "def f(self):\n    return 1",
            "def f(self):\n    value = 1\n    return value",
        )
        .await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(
        fixture.text(),
        "class A:\n    def f(self):\n        value = 1\n        return value\n"
    );
    assert!(result.content.contains("re-indented"), "{}", result.content);
}

#[tokio::test]
async fn space_indentation_maps_onto_tabs_and_an_unmappable_indent_is_kept_as_given() {
    let before = "fn a() {\n\tif x {\n\t\tone();\n\t}\n}\n";
    let old = "fn a() {\n    if x {\n        one();\n    }\n}";
    let fixture = Fixture::new(before);
    let result = fixture
        .edit(
            old,
            "fn a() {\n    if x {\n        one();\n        if y {\n            deep();\n        }\n    }\n}",
        )
        .await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(
        fixture.text(),
        "fn a() {\n\tif x {\n\t\tone();\n\t\tif y {\n\t\t\tdeep();\n\t\t}\n\t}\n}\n"
    );

    let fixture = Fixture::new(before);
    let result = fixture
        .edit(
            old,
            "fn a() {\n    if x {\n        one();\n      odd();\n    }\n}",
        )
        .await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(
        fixture.text(),
        "fn a() {\n\tif x {\n\t\tone();\n      odd();\n\t}\n}\n"
    );
    assert!(
        !result.content.contains("re-indented"),
        "{}",
        result.content
    );
}

#[tokio::test]
async fn a_misindented_context_line_does_not_reindent_new_lines() {
    // The model indented the line it copied wrongly but its new lines
    // rightly; mapping them by that one line would shift them all.
    let before = "test(() => {\n  expect(a).toEqual(b);\n});\n";
    let fixture = Fixture::new(before);
    let result = fixture
        .edit(
            "    expect(a).toEqual(b);\n});",
            "    expect(a).toEqual(b);\n});\ntest(() => {\n  const samples = [\n    1,\n  ];\n});",
        )
        .await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(
        fixture.text(),
        "test(() => {\n  expect(a).toEqual(b);\n});\ntest(() => {\n  const samples = [\n    1,\n  ];\n});\n"
    );
}

#[tokio::test]
async fn misquoted_changed_lines_are_refused_and_misquoted_context_is_kept() {
    let before = "say(“hi”)\nsay(“bye”)\n";
    let fixture = Fixture::new(before);
    let result = fixture
        .edit("say(\"hi\")\nsay(\"bye\")", "say(\"hi\")\nsay(\"ciao\")")
        .await;
    assert_refused(
        &result,
        &fixture,
        before,
        "line 2 of old_string differs from the file there",
    );
    assert!(result.content.contains("2\tsay(“bye”)"));

    let fixture = Fixture::new("say(“hi”)\nlog(1)\n");
    let result = fixture
        .edit("say(\"hi\")\nlog(1)", "say(\"hi\")\nlog(2)")
        .await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "say(“hi”)\nlog(2)\n");
}

#[tokio::test]
async fn a_deletion_needs_its_lines_only_up_to_typography() {
    let fixture = Fixture::new("keep\nsay(“hi”)\nsay(“bye”)\nend\n");
    let result = fixture.edit("say(\"hi\")\nsay(\"bye\")\nend", "end").await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "keep\nend\n");
}

#[tokio::test]
async fn exact_whole_line_edits_keep_line_breaks_like_line_matches() {
    // Deleting whole lines takes their line break along.
    let fixture = Fixture::new("a\nb\nc\nd\n");
    let result = fixture.edit("b\nc", "").await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "a\nd\n");
    assert!(result.content.contains("line break was removed with them"));
    let fixture = Fixture::new("a\nb");
    assert!(!fixture.edit("b", "").await.is_error);
    assert_eq!(fixture.text(), "a");

    // A final break only one string has follows old_string.
    let fixture = Fixture::new("x\nEND\ny\n");
    let result = fixture.edit("END", "END\nblock\n").await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "x\nEND\nblock\ny\n");
    assert!(result.content.contains("final line break was matched"));
    let fixture = Fixture::new("a\nb\nc\n");
    assert!(!fixture.edit("b\n", "B").await.is_error);
    assert_eq!(fixture.text(), "a\nB\nc\n");

    // Adding a blank line, and text within a line, stay literal.
    let fixture = Fixture::new("a\n}\nb\n");
    assert!(!fixture.edit("}", "}\n").await.is_error);
    assert_eq!(fixture.text(), "a\n}\n\nb\n");
    let fixture = Fixture::new("foo bar\nbaz\n");
    let result = fixture.edit("bar", "").await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "foo \nbaz\n");
    assert!(!result.content.contains("Corrections:"));
}

#[tokio::test]
async fn a_tolerant_deletion_removes_whole_lines() {
    let fixture = Fixture::new("one\n    two\nthree\n");
    let result = fixture.edit("one\n  two", "").await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "three\n");
}

#[tokio::test]
async fn deleting_every_block_down_to_the_end_of_the_file() {
    let fixture = Fixture::new("keep\n  a\n  b\n  a\n  b");
    let result = fixture
        .call(json!({"path": "sample.txt", "old_string": "a\nb", "new_string": "", "replace_all": true}))
        .await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "keep\n");
}

#[tokio::test]
async fn edits_that_change_nothing_keep_the_file_and_its_timestamp() {
    let before = "alpha\nbeta\n";
    let fixture = Fixture::new(before);
    let old = std::time::UNIX_EPOCH + Duration::from_secs(1_000_000);
    std::fs::File::options()
        .write(true)
        .open(fixture.path())
        .unwrap()
        .set_modified(old)
        .unwrap();
    for (old_string, new_string, expected) in [
        ("beta", "beta", "identical"),
        ("2\tbeta", "beta", "old_string and new_string are identical"),
        ("alpha\n beta", "alpha\nbeta", "differ only in whitespace"),
    ] {
        let result = fixture.edit(old_string, new_string).await;
        assert_refused(&result, &fixture, before, expected);
    }
    assert_eq!(
        std::fs::metadata(fixture.path())
            .unwrap()
            .modified()
            .unwrap(),
        old
    );
}

#[tokio::test]
async fn an_already_applied_edit_is_named_only_for_distinctive_text() {
    let before =
        "fn main() {\n    let total = compute(1);\n    x = 1;\n    }\n    }\n    }\n    }\n";
    let fixture = Fixture::new(before);
    let result = fixture
        .edit("let total = compute(0);", "let total = compute(1);")
        .await;
    assert_refused(
        &result,
        &fixture,
        before,
        "new_string is already present at line 2; nothing was changed",
    );
    let result = fixture.edit("x = 0;", "x = 1;").await;
    assert_refused(&result, &fixture, before, "old_string was not found");
    assert!(!result.content.contains("already present"));
    let result = fixture
        .edit("    ]\n    ]\n    ]\n    ]", "    }\n    }\n    }\n    }")
        .await;
    assert!(!result.content.contains("already present"));
}

#[tokio::test]
async fn the_escape_level_unescapes_only_the_kinds_old_string_has() {
    let fixture = Fixture::new("print(\"hi\")\nprint(\"bye\")\n");
    let result = fixture
        .edit(r#"print(\"hi\")\nprint(\"bye\")"#, "print(\"hello\")")
        .await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "print(\"hello\")\n");
    assert!(
        result.content.contains(r#"after unescaping \", \n"#),
        "{}",
        result.content
    );

    let fixture = Fixture::new("say(\"hi\")\n");
    let result = fixture.edit(r#"say(\"hi\")"#, r#"say(\"hi\n\")"#).await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "say(\"hi\\n\")\n");
}

#[tokio::test]
async fn a_dict_body_is_never_read_as_a_gutter() {
    let fixture = Fixture::new("x = {\n    1: 'a',\n    2: 'b',\n}\n");
    let result = fixture.edit("1: 'a',\n2: 'b',", "1: 'A',\n2: 'b',").await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "x = {\n    1: 'A',\n    2: 'b',\n}\n");
    assert!(!result.content.contains("removed line numbers"));
}

#[tokio::test]
async fn a_miss_shows_the_closest_rows_and_changes_nothing() {
    let before = "one\nfn compute(value: u32) -> u32 {\n    value * 2\n}\nthree\n";
    let fixture = Fixture::new(before);
    let result = fixture
        .edit(
            "fn compute(value: u64) -> u64 {\n    value * 3\n}",
            "fn compute() {}",
        )
        .await;
    assert_refused(&result, &fixture, before, "old_string was not found");
    assert!(
        result.content.contains("similar) at lines 2-4:"),
        "{}",
        result.content
    );
    assert!(result.content.contains("3\t    value * 2"));
}

#[tokio::test]
async fn only_equal_text_is_called_100_percent_similar() {
    let lines = (1..=200)
        .map(|n| format!("entry number {n}"))
        .collect::<Vec<_>>();
    let before = format!("{}\n", lines.join("\n"));
    let fixture = Fixture::new(&before);
    let mut misquoted = lines.clone();
    misquoted[0].push('!');
    misquoted[199].push('!');
    let result = fixture.edit(&misquoted.join("\n"), "gone").await;
    assert_refused(
        &result,
        &fixture,
        &before,
        "Closest text (99% similar) at lines 1-200",
    );
}

// ─── I/O ─────────────────────────────────────────────────────────────────────

#[tokio::test]
async fn mixed_line_endings_are_kept_and_crlf_in_new_string_does_not_double() {
    let fixture = Fixture::new("a\r\nb\nc\r\n");
    let result = fixture.edit("b", "B1\r\nB2").await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "a\r\nB1\nB2\nc\r\n");
    let result = fixture.edit("c", "C1\nC2").await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "a\r\nB1\nB2\nC1\r\nC2\r\n");
}

#[tokio::test]
async fn a_bom_crlf_and_a_missing_final_newline_are_kept() {
    let fixture = Fixture::new("\u{feff}a\r\nb\r\nc\r\n");
    let result = fixture.edit("b\nc", "B\nC").await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "\u{feff}a\r\nB\r\nC\r\n");

    let fixture = Fixture::new("\u{feff}x\r\ny");
    let result = fixture.edit("y", "Y1\nY2").await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "\u{feff}x\r\nY1\r\nY2");
}

#[tokio::test]
async fn deleting_a_whole_line_with_its_break() {
    let fixture = Fixture::new("keep\ndrop\nkeep too\n");
    let result = fixture.edit("drop\n", "").await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "keep\nkeep too\n");
}

#[cfg(unix)]
#[tokio::test]
async fn edits_write_through_symlinks_and_keep_the_mode() {
    use std::os::unix::fs::PermissionsExt;

    let fixture = Fixture::new("#!/bin/sh\necho old\n");
    std::fs::set_permissions(fixture.path(), std::fs::Permissions::from_mode(0o755)).unwrap();
    let link = fixture.temp.path().join("link.sh");
    std::os::unix::fs::symlink(fixture.path(), &link).unwrap();
    let result = fixture
        .call(json!({"path": "link.sh", "old_string": "echo old", "new_string": "echo new"}))
        .await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "#!/bin/sh\necho new\n");
    assert!(
        std::fs::symlink_metadata(&link)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    let mode = std::fs::metadata(fixture.path())
        .unwrap()
        .permissions()
        .mode();
    assert_eq!(mode & 0o777, 0o755);
}

#[tokio::test]
async fn a_file_changed_after_reading_is_not_overwritten() {
    let temp = tempfile::tempdir().unwrap();
    let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
    let path = temp.path().join("sample.txt");
    std::fs::write(&path, "changed\n").unwrap();
    let access = file_access::write_files(&ctx).await;
    let write = |expected: &'static str| {
        let guard = ctx.tool_runtime.begin_mimir_file_write(&path);
        write_unchanged_since_read(&access, &path, expected, "edited\n", guard)
    };
    let error = write("original\n").await.unwrap_err();
    assert!(error.contains("changed on disk"));
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "changed\n");
    write("changed\n").await.unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "edited\n");
}

#[tokio::test]
async fn only_similar_blocks_need_a_current_view_and_stale_views_are_noted() {
    let fixture = Fixture::new("alpha\n  beta\ngamma\n");
    std::fs::write(fixture.path(), "alpha\n  beta\ngamma\ndelta\n").unwrap();
    let result = fixture.edit("gamma", "GAMMA").await;
    assert!(!result.is_error, "{}", result.content);
    assert!(result.content.contains(STALE_NOTE), "{}", result.content);

    // Changed again outside this agent, and the change noticed: text that
    // differs is not placed, the same text indented differently is.
    let before = "alpha one\n  beta two\ngamma three\n";
    std::fs::write(fixture.path(), before).unwrap();
    fixture.ctx.tool_runtime.refresh_file_context_staleness();
    let similar = "alpha one\nbeta 2\ngamma three";
    let result = fixture
        .edit(similar, &similar.replace("gamma three", "gamma 3"))
        .await;
    assert_refused(
        &result,
        &fixture,
        before,
        "and the file changed since your last read; nothing was changed",
    );
    assert!(result.content.contains("2\t  beta two"));
    let result = fixture
        .edit("alpha one\nbeta two", "alpha one\nbeta 2")
        .await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "alpha one\n  beta 2\ngamma three\n");
    assert!(result.content.contains(STALE_NOTE), "{}", result.content);

    let fixture = Fixture::unread(before);
    let result = fixture
        .edit(similar, &similar.replace("gamma three", "gamma 3"))
        .await;
    assert_refused(
        &result,
        &fixture,
        before,
        "this file has not been read in this session",
    );
    let result = fixture
        .edit("alpha one\nbeta two", "alpha one\nbeta 2")
        .await;
    assert!(!result.is_error, "{}", result.content);
    assert!(!result.content.contains("Note:"));
}

#[tokio::test]
async fn contract_rejections_change_nothing() {
    let fixture = Fixture::new("text\n");
    for (input, expected) in [
        (
            json!({"path": "sample.txt", "old_string": "", "new_string": "x"}),
            "old_string is empty",
        ),
        (
            json!({"path": "sample.txt", "old_string": "text", "new_string": "text"}),
            "identical",
        ),
        (
            json!({"path": "sample.txt", "old_string": "a\r\nb", "new_string": "a\nb"}),
            "identical",
        ),
        (
            json!({"path": "sample.txt", "old_string": "text"}),
            "Invalid edit input",
        ),
    ] {
        let result = fixture.call(input).await;
        assert_eq!(result.retry_policy, ToolRetryPolicy::ContractRejected);
        assert_refused(&result, &fixture, "text\n", expected);
    }
    let result = fixture
        .call(json!({"path": "missing.txt", "old_string": "a", "new_string": "b"}))
        .await;
    assert!(result.is_error);
    assert_eq!(fixture.text(), "text\n");
}

#[test]
fn contract_examples_are_valid_inputs() {
    let contract = EditFileTool.contract();
    let validator = jsonschema::validator_for(&contract.schema).unwrap();
    for example in &contract.examples {
        let example = serde_json::from_str::<Value>(example).unwrap();
        assert!(validator.is_valid(&example), "{example}");
        assert!(serde_json::from_value::<EditInput>(example).is_ok());
    }
}

// ─── Concurrency ─────────────────────────────────────────────────────────────

/// `ctx` as the call at `turn`'s position in a parallel batch.
fn in_batch(ctx: &ToolContext, turn: &CallTurn) -> ToolContext {
    let mut call = ctx.clone();
    call.extensions = ctx.extensions.fork();
    call.extensions.insert(turn.waiter());
    call
}

#[tokio::test]
async fn edits_in_one_batch_apply_in_call_order() {
    let fixture = Fixture::new("first\nsecond\n");
    let order = CallOrder::new(2);
    let (turn0, turn1) = (order.turn(0), order.turn(1));
    let (ctx0, ctx1) = (
        in_batch(&fixture.ctx, &turn0),
        in_batch(&fixture.ctx, &turn1),
    );
    // The later call starts first and still applies second.
    let second = async {
        let result = EditFileTool
            .execute(
                json!({"path": "sample.txt", "old_string": "1st\nsecond", "new_string": "1st\n2nd"}),
                &ctx1,
            )
            .await;
        drop(turn1);
        result
    };
    let first = async {
        let result = EditFileTool
            .execute(
                json!({"path": "sample.txt", "old_string": "first", "new_string": "1st"}),
                &ctx0,
            )
            .await;
        drop(turn0);
        result
    };
    let (second, first) = tokio::join!(second, first);
    assert!(!first.is_error, "{}", first.content);
    assert!(!second.is_error, "{}", second.content);
    assert_eq!(fixture.text(), "1st\n2nd\n");
}

#[tokio::test]
async fn a_read_in_the_same_batch_sees_the_edit() {
    let fixture = Fixture::new("first\n");
    let order = CallOrder::new(2);
    let (turn0, turn1) = (order.turn(0), order.turn(1));
    let (ctx0, ctx1) = (
        in_batch(&fixture.ctx, &turn0),
        in_batch(&fixture.ctx, &turn1),
    );
    let read = async {
        let result = ReadFileTool
            .execute(json!({"paths": ["sample.txt"]}), &ctx1)
            .await;
        drop(turn1);
        result
    };
    let edit = async {
        let result = EditFileTool
            .execute(
                json!({"path": "sample.txt", "old_string": "first", "new_string": "edited"}),
                &ctx0,
            )
            .await;
        drop(turn0);
        result
    };
    let (read, edit) = tokio::join!(read, edit);
    assert!(!edit.is_error, "{}", edit.content);
    assert!(read.content.ends_with("1\tedited"), "{}", read.content);
}

// ─── Performance ─────────────────────────────────────────────────────────────

#[tokio::test]
async fn a_miss_in_a_large_file_stays_within_its_budget() {
    let text = (0..50_000)
        .map(|index| format!("    let value_{index} = compute({index});"))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    let fixture = Fixture::new(&text);
    let started = Instant::now();
    let result = fixture
        .edit(
            "fn missing() {\n    let value_x = compute(-1);\n    other();\n}",
            "fn missing() {}",
        )
        .await;
    let elapsed = started.elapsed();
    assert!(result.is_error, "{}", result.content);
    assert!(result.content.contains("old_string was not found"));
    assert!(elapsed < Duration::from_secs(20), "{elapsed:?}");
}
