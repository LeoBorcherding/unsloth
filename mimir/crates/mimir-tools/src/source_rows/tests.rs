//! Regression coverage for bounded source previews.

use super::*;

#[test]
fn pagination_does_not_skip_a_row_that_fits_on_the_next_page() {
    let lines = vec!["x".repeat(400); 4];
    let preview = bounded_source_preview(&lines, 0, 4, 240, 1000);
    assert_eq!(preview.end_index, 2);
    assert_eq!(preview.lines_returned, 2);
    assert!(preview.truncated);
    let next = bounded_source_preview(&lines, preview.end_index, 4, 240, 1000);
    assert_eq!(next.end_index, 4);
    assert!(!next.truncated);
}

#[test]
fn rows_are_numbered_from_one_with_a_tab() {
    let lines = vec!["fn main() {".to_string(), "}".to_string()];
    let preview = bounded_source_preview(&lines, 0, 2, 240, 1000);
    assert_eq!(preview.text, "1\tfn main() {\n2\t}");
    assert_eq!(split_numbered_row("12\t  x\ty"), Some((12, "  x\ty")));
    assert_eq!(split_numbered_row("   7\tz"), None);
    assert_eq!(split_numbered_row("7:z"), None);
    assert_eq!(split_numbered_row("x\ty"), None);
    assert_eq!(split_numbered_row("\ty"), None);
    assert_eq!(split_row("7:z"), Some((7, RowMark::Match, "z")));
    assert_eq!(split_row("8-z"), Some((8, RowMark::Context, "z")));
}

#[test]
fn long_rows_count_characters_not_bytes() {
    let wide = "界".repeat(MAX_ROW_CHARS);
    assert_eq!(row(3, RowMark::Match, &wide), format!("3:{wide}"));
    let long = format!("\t\"{}", "x".repeat(MAX_ROW_CHARS - 1));
    let marker = row(3, RowMark::Read, &long);
    assert_eq!(
        marker,
        "3\t[line of 2001 chars not shown; it starts \"\\t\\\"xxxxxxxxxxxxxxxxxxxxxxxxxxxx\"]"
    );
    assert!(is_hidden_line(split_numbered_row(&marker).unwrap().1));
    assert!(!is_hidden_line("[line of 2001 chars not shown]"));
    assert!(!is_hidden_line(
        "[line of many chars not shown; it starts \"x\"]"
    ));
    assert!(!is_hidden_line("[line of 9 chars not shown; it starts x]"));
}

#[test]
fn a_row_too_long_for_the_page_becomes_a_marker() {
    let lines = vec!["y".repeat(5_000)];
    let preview = bounded_source_preview(&lines, 0, 1, 240, 1000);
    assert_eq!(
        preview.text,
        format!(
            "1\t[line of 5000 chars not shown; it starts \"{}\"]",
            "y".repeat(30)
        )
    );
    assert!(preview.truncated);
}
