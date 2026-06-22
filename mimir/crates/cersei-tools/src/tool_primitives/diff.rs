//! Text diffing primitives using the `similar` crate.
//!
//! Pure functions: no I/O and no async.

use similar::{ChangeTag as SimilarTag, TextDiff};

/// Type of change for a diff line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChangeTag {
    Added,
    Removed,
    Unchanged,
}

/// A single line in a structured diff.
#[derive(Debug, Clone)]
pub struct DiffLine {
    pub tag: ChangeTag,
    pub line_number_old: Option<usize>,
    pub line_number_new: Option<usize>,
    pub content: String,
}

impl DiffLine {
    /// Returns the old-side line number as `u64`.
    #[must_use]
    pub fn old_line_u64(&self) -> Option<u64> {
        self.line_number_old
            .map(|line| u64::try_from(line).unwrap_or(u64::MAX))
    }

    /// Returns the new-side line number as `u64`.
    #[must_use]
    pub fn new_line_u64(&self) -> Option<u64> {
        self.line_number_new
            .map(|line| u64::try_from(line).unwrap_or(u64::MAX))
    }
}

/// Produce a unified diff string (standard format with @@ hunk headers).
///
/// ```rust,ignore
/// let diff = unified_diff("hello\nworld\n", "hello\nearth\n", 3);
/// assert!(diff.contains("-world"));
/// assert!(diff.contains("+earth"));
/// ```
#[must_use]
pub fn unified_diff(old: &str, new: &str, context_lines: usize) -> String {
    let diff = TextDiff::from_lines(old, new);
    diff.unified_diff()
        .context_radius(context_lines)
        .header("old", "new")
        .to_string()
}

/// Return a structured per-line diff.
///
/// Each line includes the change tag, old/new line numbers, and content.
#[must_use]
pub fn line_diff(old: &str, new: &str) -> Vec<DiffLine> {
    let diff = TextDiff::from_lines(old, new);
    let mut result = Vec::new();

    for change in diff.iter_all_changes() {
        result.push(diff_line_from_change(change));
    }

    result
}

/// Return a structured per-line diff grouped into hunks.
///
/// The `context_lines` value controls unchanged context around each change.
#[must_use]
pub fn hunked_line_diff(old: &str, new: &str, context_lines: usize) -> Vec<Vec<DiffLine>> {
    let diff = TextDiff::from_lines(old, new);
    diff.grouped_ops(context_lines)
        .iter()
        .map(|group| {
            group
                .iter()
                .flat_map(|op| diff.iter_changes(op))
                .map(diff_line_from_change)
                .collect()
        })
        .collect()
}

fn diff_line_from_change(change: similar::Change<&str>) -> DiffLine {
    let tag = match change.tag() {
        SimilarTag::Equal => ChangeTag::Unchanged,
        SimilarTag::Insert => ChangeTag::Added,
        SimilarTag::Delete => ChangeTag::Removed,
    };

    DiffLine {
        tag,
        line_number_old: change.old_index().map(|line| line.saturating_add(1)),
        line_number_new: change.new_index().map(|line| line.saturating_add(1)),
        content: change.to_string_lossy().to_string(),
    }
}

// ─── Tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unified_diff_basic() {
        let old = "hello\nworld\n";
        let new = "hello\nearth\n";
        let diff = unified_diff(old, new, 3);
        assert!(diff.contains("-world"));
        assert!(diff.contains("+earth"));
        assert!(diff.contains("@@"));
    }

    #[test]
    fn test_unified_diff_identical() {
        let text = "same\ncontent\n";
        let diff = unified_diff(text, text, 3);
        assert!(diff.is_empty() || !diff.contains("@@"));
    }

    #[test]
    fn test_line_diff_basic() {
        let old = "a\nb\nc\n";
        let new = "a\nB\nc\n";
        let lines = line_diff(old, new);

        let removed: Vec<_> = lines
            .iter()
            .filter(|l| l.tag == ChangeTag::Removed)
            .collect();
        let added: Vec<_> = lines.iter().filter(|l| l.tag == ChangeTag::Added).collect();

        assert_eq!(removed.len(), 1);
        assert_eq!(added.len(), 1);
        assert!(removed[0].content.contains('b'));
        assert!(added[0].content.contains('B'));
    }

    #[test]
    fn test_line_diff_empty() {
        let lines = line_diff("", "");
        assert!(lines.is_empty());
    }

    #[test]
    fn test_line_numbers() {
        let old = "a\nb\nc\n";
        let new = "a\nc\n";
        let lines = line_diff(old, new);

        let removed = lines.iter().find(|l| l.tag == ChangeTag::Removed).unwrap();
        assert_eq!(removed.line_number_old, Some(2));
        assert_eq!(removed.line_number_new, None);
    }
}
