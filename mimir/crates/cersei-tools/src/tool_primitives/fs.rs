//! Async file operation primitives.
//!
//! Read, create, and diff files. All async via `tokio::fs`.

use std::fmt::Write as _;
use std::path::{Component, Path, PathBuf};

use tokio::io::AsyncWriteExt;

/// Resolves a path against a working directory without filesystem I/O.
#[must_use]
pub fn resolve_path(path: impl AsRef<Path>, working_dir: impl AsRef<Path>) -> PathBuf {
    let path = path.as_ref();
    let mut resolved = if path.is_absolute() {
        PathBuf::new()
    } else {
        working_dir.as_ref().to_path_buf()
    };

    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                resolved.pop();
            }
            Component::RootDir | Component::Prefix(_) => resolved.push(component.as_os_str()),
            Component::Normal(part) => resolved.push(part),
        }
    }
    resolved
}

/// File content with metadata.
#[derive(Debug, Clone)]
pub struct FileContent {
    pub path: String,
    pub content: String,
    pub total_lines: usize,
    pub offset: usize,
    pub lines_returned: usize,
}

/// Read a file with optional line offset and limit.
///
/// Returns content formatted with 1-based line numbers.
///
/// `offset` is 0-based. `limit` of 0 means read all lines.
///
/// # Errors
///
/// Returns any error produced while reading the file.
pub async fn read_file(
    path: &Path,
    offset: usize,
    limit: usize,
) -> Result<FileContent, std::io::Error> {
    let raw = tokio::fs::read_to_string(path).await?;
    let all_lines: Vec<&str> = raw.lines().collect();
    let total_lines = all_lines.len();

    let end = if limit == 0 {
        total_lines
    } else {
        offset.saturating_add(limit).min(total_lines)
    };

    let selected = &all_lines[offset.min(total_lines)..end];
    let mut content = String::new();
    for (i, line) in selected.iter().enumerate() {
        let line_num = offset + i + 1;
        writeln!(&mut content, "{line_num}  {line}").expect("formatting into a String cannot fail");
    }

    Ok(FileContent {
        path: path.display().to_string(),
        content,
        total_lines,
        offset,
        lines_returned: selected.len(),
    })
}

/// Create a new file, creating parent directories automatically.
///
/// # Errors
///
/// Returns an error if the file already exists, or if parent creation or writing fails.
pub async fn create_file(path: &Path, content: &str) -> Result<(), std::io::Error> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        tokio::fs::create_dir_all(parent).await?;
    }

    let mut file = tokio::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .await?;
    file.write_all(content.as_bytes()).await
}

// ─── Tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn read_file_returns_exact_ranges_matrix() {
        struct Case {
            label: &'static str,
            source: String,
            offset: usize,
            limit: usize,
            expected_total_lines: usize,
            expected_lines_returned: usize,
            expected_content: &'static str,
        }

        let cases = [
            Case {
                label: "test_read_file",
                source: "line1\nline2\nline3\n".to_string(),
                offset: 0,
                limit: 0,
                expected_total_lines: 3,
                expected_lines_returned: 3,
                expected_content: "1  line1\n2  line2\n3  line3\n",
            },
            Case {
                label: "test_read_with_offset",
                source: "a\nb\nc\nd\ne\n".to_string(),
                offset: 2,
                limit: 2,
                expected_total_lines: 5,
                expected_lines_returned: 2,
                expected_content: "3  c\n4  d\n",
            },
            Case {
                label: "test_read_keeps_line_numbers_close_to_content",
                source: (1..=12)
                    .map(|line| format!("line{line}"))
                    .collect::<Vec<_>>()
                    .join("\n"),
                offset: 8,
                limit: 3,
                expected_total_lines: 12,
                expected_lines_returned: 3,
                expected_content: "9  line9\n10  line10\n11  line11\n",
            },
        ];

        for case in cases {
            let temp = tempfile::tempdir().expect("tempdir should be created");
            let path = temp.path().join("test.txt");
            tokio::fs::write(&path, case.source)
                .await
                .expect("fixture should be written");
            let content = read_file(&path, case.offset, case.limit)
                .await
                .unwrap_or_else(|error| panic!("{}: {error}", case.label));

            assert_eq!(
                content.total_lines, case.expected_total_lines,
                "{}",
                case.label
            );
            assert_eq!(content.offset, case.offset, "{}", case.label);
            assert_eq!(
                content.lines_returned, case.expected_lines_returned,
                "{}",
                case.label
            );
            assert_eq!(content.content, case.expected_content, "{}", case.label);
            assert_eq!(content.path, path.display().to_string(), "{}", case.label);
        }
    }
}
