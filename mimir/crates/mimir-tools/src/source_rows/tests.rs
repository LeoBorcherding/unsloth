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
