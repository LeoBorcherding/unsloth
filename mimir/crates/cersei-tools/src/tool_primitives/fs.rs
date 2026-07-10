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
    async fn test_read_file() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("test.txt");

        tokio::fs::write(&path, "line1\nline2\nline3\n")
            .await
            .unwrap();
        let fc = read_file(&path, 0, 0).await.unwrap();
        assert_eq!(fc.total_lines, 3);
        assert_eq!(fc.lines_returned, 3);
        assert!(fc.content.contains("line2"));
        assert_eq!(fc.content, "1  line1\n2  line2\n3  line3\n");
    }

    #[tokio::test]
    async fn test_read_with_offset() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("test.txt");
        tokio::fs::write(&path, "a\nb\nc\nd\ne\n").await.unwrap();

        let fc = read_file(&path, 2, 2).await.unwrap();
        assert_eq!(fc.lines_returned, 2);
        assert_eq!(fc.content, "3  c\n4  d\n");
        assert!(fc.content.contains('c'));
        assert!(fc.content.contains('d'));
        assert!(!fc.content.contains('a'));
    }

    #[tokio::test]
    async fn test_read_keeps_line_numbers_close_to_content() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("test.txt");
        let content = (1..=12)
            .map(|line| format!("line{line}"))
            .collect::<Vec<_>>()
            .join("\n");
        tokio::fs::write(&path, &content).await.unwrap();

        let fc = read_file(&path, 8, 3).await.unwrap();

        assert_eq!(fc.content, "9  line9\n10  line10\n11  line11\n");
    }
}
