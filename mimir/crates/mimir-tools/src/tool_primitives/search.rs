//! File search primitives — structured grep and glob.

use std::path::{Path, PathBuf};

/// A single search match with context.
#[derive(Debug, Clone)]
pub struct SearchMatch {
    pub file: PathBuf,
    pub line_number: usize,
    pub line_content: String,
}

/// Options for grep.
#[derive(Debug, Clone, Default)]
pub struct GrepOptions {
    pub glob_filter: Option<String>,
    pub max_results: Option<usize>,
    pub case_insensitive: bool,

    pub skip: usize,
}
/// Options for path globbing.
#[derive(Debug, Clone, Copy, Default)]
pub struct GlobOptions {
    pub case_sensitive: bool,
}

/// Search errors.
#[derive(Debug)]
pub enum SearchError {
    InvalidPattern(String),
    IoError(std::io::Error),
    Traversal(walkdir::Error),
    CommandFailed(String),
}

impl std::fmt::Display for SearchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidPattern(p) => write!(f, "invalid pattern: {p}"),
            Self::IoError(e) => write!(f, "I/O error: {e}"),
            Self::Traversal(e) => write!(f, "traversal error: {e}"),
            Self::CommandFailed(msg) => write!(f, "command failed: {msg}"),
        }
    }
}

impl std::error::Error for SearchError {}

impl From<std::io::Error> for SearchError {
    fn from(e: std::io::Error) -> Self {
        Self::IoError(e)
    }
}

/// Search file contents using a regex pattern.
///
/// Uses ripgrep (`rg`) if available, falls back to system `grep`.
/// Returns structured matches with file path, line number, and content.
pub async fn grep(
    pattern: &str,
    path: &Path,
    opts: GrepOptions,
) -> Result<Vec<SearchMatch>, SearchError> {
    let (cmd, use_rg) = if which::which("rg").is_ok() {
        ("rg".to_string(), true)
    } else {
        ("grep".to_string(), false)
    };

    let mut args = Vec::new();
    args.push("-n".to_string()); // line numbers
    if use_rg {
        args.push("--with-filename".to_string());
    } else {
        args.push("-H".to_string());
    }

    if opts.case_insensitive {
        args.push("-i".to_string());
    }

    if let Some(ref glob_filter) = opts.glob_filter {
        if use_rg {
            args.push(format!("--glob={glob_filter}"));
        } else {
            args.push(format!("--include={glob_filter}"));
        }
    }

    if use_rg {
        args.push("--no-heading".to_string());
    } else {
        args.push("-r".to_string());
    }

    args.push("-e".to_string());
    args.push(pattern.to_string());
    args.push(path.display().to_string());

    let output = tokio::process::Command::new(&cmd)
        .args(&args)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .output()
        .await?;

    // grep exits 1 when no matches — not an error
    if !output.status.success() && output.status.code() != Some(1) {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(SearchError::CommandFailed(stderr.to_string()));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut matches = Vec::new();

    for line in stdout.lines() {
        if line.is_empty() {
            continue;
        }
        // Parse: file:line_number:content
        if let Some(m) = parse_grep_line(line) {
            matches.push(m);
        }
    }

    // Both search backends may traverse files concurrently; paginate a stable order.
    matches.sort_by(|left, right| {
        (&left.file, left.line_number).cmp(&(&right.file, right.line_number))
    });

    let matches = matches
        .into_iter()
        .skip(opts.skip)
        .take(opts.max_results.unwrap_or(usize::MAX))
        .collect();

    Ok(matches)
}

fn parse_grep_line(line: &str) -> Option<SearchMatch> {
    // Format: file:line_number:content
    let mut parts = line.splitn(3, ':');
    let file = parts.next()?;
    let line_num_str = parts.next()?;
    let content = parts.next().unwrap_or("");

    let line_number: usize = line_num_str.parse().ok()?;

    Some(SearchMatch {
        file: PathBuf::from(file),
        line_number,
        line_content: content.to_string(),
    })
}

/// Find files matching a glob pattern.
pub async fn glob(pattern: &str, base_dir: &Path) -> Result<Vec<PathBuf>, SearchError> {
    glob_with_options(pattern, base_dir, GlobOptions::default()).await
}

/// Find files matching a glob pattern with explicit matching options.
pub async fn glob_with_options(
    pattern: &str,
    base_dir: &Path,
    opts: GlobOptions,
) -> Result<Vec<PathBuf>, SearchError> {
    let pattern = pattern.to_string();
    let base_dir = base_dir.to_path_buf();

    tokio::task::spawn_blocking(move || -> Result<Vec<PathBuf>, SearchError> {
        let compiled = ::glob::Pattern::new(&pattern)
            .map_err(|e| SearchError::InvalidPattern(e.to_string()))?;
        let match_options = ::glob::MatchOptions {
            case_sensitive: opts.case_sensitive,
            require_literal_separator: false,
            require_literal_leading_dot: false,
        };
        let mut results = Vec::new();
        for entry in walkdir::WalkDir::new(&base_dir).follow_links(false) {
            let entry = entry.map_err(SearchError::Traversal)?;
            if !entry.file_type().is_file() {
                continue;
            }
            let path = entry.path();
            let rel = path.strip_prefix(&base_dir).unwrap_or(path);
            let name_matches = path
                .file_name()
                .is_some_and(|name| compiled.matches_path_with(Path::new(name), match_options));
            if compiled.matches_path_with(rel, match_options) || name_matches {
                results.push(path.to_path_buf());
            }
        }
        results.sort();
        Ok(results)
    })
    .await
    .map_err(|e| SearchError::CommandFailed(e.to_string()))?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn path_regression_glob_preserves_traversal_errors() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing");
        let error = glob("*", &missing)
            .await
            .expect_err("missing traversal root must not become no matches");
        let SearchError::Traversal(error) = error else {
            panic!("must retain traversal error");
        };
        assert_eq!(error.path(), Some(missing.as_path()));
        assert_eq!(
            error.io_error().unwrap().kind(),
            std::io::ErrorKind::NotFound
        );
    }

    #[tokio::test]
    async fn test_glob_basic() {
        let dir = tempfile::tempdir().unwrap();
        let manifest = dir.path().join("Cargo.toml");
        std::fs::write(&manifest, "[package]\nname = \"fixture\"\n").unwrap();
        std::fs::write(dir.path().join("README.md"), "# fixture\n").unwrap();

        let results = glob("*.toml", dir.path()).await.unwrap();
        assert_eq!(results, vec![manifest]);
    }
    #[test]
    fn parse_grep_line_preserves_path_line_and_content_matrix() {
        let cases = [
            (
                "test_parse_grep_line",
                "src/main.rs:42:fn main() {",
                PathBuf::from("src/main.rs"),
                42,
                "fn main() {",
            ),
            (
                "test_parse_grep_line_with_colons",
                "file.rs:10:let x = \"a:b:c\";",
                PathBuf::from("file.rs"),
                10,
                "let x = \"a:b:c\";",
            ),
        ];

        for (label, wire_line, expected_file, expected_line, expected_content) in cases {
            let parsed =
                parse_grep_line(wire_line).unwrap_or_else(|| panic!("{label}: line parses"));
            assert_eq!(parsed.file, expected_file, "{label}: file");
            assert_eq!(parsed.line_number, expected_line, "{label}: line number");
            assert_eq!(parsed.line_content, expected_content, "{label}: content");
        }
    }

    #[tokio::test]
    async fn grep_single_file_returns_filename_matches() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("lib.rs");
        std::fs::write(&file, "pub struct Usage;\nfn internal() {}\n").unwrap();

        let matches = grep("^pub", &file, GrepOptions::default()).await.unwrap();

        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].file, file);
        assert_eq!(matches[0].line_number, 1);
        assert_eq!(matches[0].line_content, "pub struct Usage;");
    }
}
