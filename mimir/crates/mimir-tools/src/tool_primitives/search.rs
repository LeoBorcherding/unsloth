//! In-process file search shared by grep and glob.
//!
//! Both walk with one policy: `.gitignore`, `.ignore`, and git excludes are
//! respected unless `include_ignored` is set, hidden files are included,
//! `.git` is always skipped, and directory symlinks are not followed.
//! Walks are sorted, bounded, and stop at the next file once
//! the caller's cancellation token fires. Grep numbers lines exactly as
//! `read_file` does.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use tokio_util::sync::CancellationToken;

use crate::text::split_file_text;

/// Largest file content search reads.
const MAX_SEARCH_FILE_BYTES: u64 = 16 * 1024 * 1024;

/// Matches counted before a search stops early and reports a lower bound.
const MAX_COUNTED_MATCHES: usize = 100_000;

/// Paths a glob collects before it stops early and reports a lower bound.
const MAX_GLOB_PATHS: usize = 100_000;

/// One matching line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchMatch {
    pub file: PathBuf,
    pub line_number: usize,
    pub line_content: String,
}

/// A content search request.
#[derive(Debug, Clone)]
pub struct GrepRequest {
    pub pattern: String,
    /// `None` selects smart case: insensitive unless the pattern has an uppercase letter.
    pub case_sensitive: Option<bool>,
    /// Empty or whitespace-only filters mean no file filter.
    pub glob: Option<String>,
    /// Include files excluded by ignore files and git excludes.
    pub include_ignored: bool,
    /// Matches kept with their line content; the rest are only counted.
    pub keep: usize,
}

/// Result of a content search.
#[derive(Debug, Clone, Default)]
pub struct GrepMatches {
    /// First `keep` matches in path and line order.
    pub matches: Vec<SearchMatch>,
    /// Match count per file, in path order.
    pub per_file: Vec<(PathBuf, usize)>,
    pub total: usize,
    pub files_searched: usize,
    pub skipped: Skipped,
    /// The search stopped at its match cap, so counts are lower bounds.
    pub capped: bool,
    /// The pattern was not a valid regex and was searched as literal text.
    pub literal_fallback: Option<String>,
    pub case_sensitive: bool,
}

/// Candidate paths a search could not read as text.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Skipped {
    pub binary: usize,
    pub oversized: usize,
    pub unreadable: usize,
}

impl Skipped {
    #[must_use]
    pub fn total(&self) -> usize {
        self.binary + self.oversized + self.unreadable
    }
}

impl std::fmt::Display for Skipped {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let oversized = format!("over {} MiB", MAX_SEARCH_FILE_BYTES >> 20);
        let parts = [
            (self.binary, "binary"),
            (self.oversized, oversized.as_str()),
            (self.unreadable, "unreadable"),
        ]
        .into_iter()
        .filter(|(count, _)| *count > 0)
        .map(|(count, kind)| format!("{count} {kind}"))
        .collect::<Vec<_>>();
        write!(f, "{}", parts.join(", "))
    }
}

/// Result of a path search.
#[derive(Debug, Clone, Default)]
pub struct GlobMatches {
    pub paths: Vec<PathBuf>,
    /// Directories and files the walk could not read.
    pub unreadable: usize,
    /// The search stopped at its path cap, so the count is a lower bound.
    pub capped: bool,
}

/// Search errors.
#[derive(Debug)]
pub enum SearchError {
    InvalidPattern(String),
    Traversal(String),
    Cancelled,
}

impl std::fmt::Display for SearchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidPattern(p) => write!(f, "invalid pattern: {p}"),
            Self::Traversal(e) => write!(f, "traversal error: {e}"),
            Self::Cancelled => write!(f, "search cancelled"),
        }
    }
}

impl std::error::Error for SearchError {}

/// Path filter matched against a path relative to the search root or the workspace.
struct PathFilter {
    matcher: globset::GlobMatcher,
    root: PathBuf,
    workspace: PathBuf,
}

impl PathFilter {
    fn new(
        pattern: &str,
        case_insensitive: bool,
        root: &Path,
        workspace: &Path,
    ) -> Result<Self, SearchError> {
        let pattern = pattern.trim();
        let pattern = pattern.strip_prefix("./").unwrap_or(pattern);
        let matcher = globset::GlobBuilder::new(pattern)
            .case_insensitive(case_insensitive)
            .literal_separator(false)
            .build()
            .map_err(|error| SearchError::InvalidPattern(error.to_string()))?
            .compile_matcher();
        Ok(Self {
            matcher,
            root: root.to_path_buf(),
            workspace: workspace.to_path_buf(),
        })
    }

    /// Matches the path relative to the search root or the workspace, its
    /// file name, or the whole path for an absolute pattern.
    fn matches(&self, path: &Path) -> bool {
        let relative = |base: &Path| path.strip_prefix(base).ok().map(Path::to_path_buf);
        self.matcher.is_match(path)
            || relative(&self.root).is_some_and(|rel| self.matcher.is_match(rel))
            || relative(&self.workspace).is_some_and(|rel| self.matcher.is_match(rel))
            || path
                .file_name()
                .is_some_and(|name| self.matcher.is_match(Path::new(name)))
    }
}

/// Normalizes an optional content-search file filter for matching and display.
pub(crate) fn nonblank_glob(pattern: Option<&str>) -> Option<&str> {
    pattern.map(str::trim).filter(|pattern| !pattern.is_empty())
}

/// Walks the regular files under `root` (or `root` itself) in path order and
/// returns how many entries could not be read.
fn walk_files(
    root: &Path,
    include_ignored: bool,
    cancel: &CancellationToken,
    mut visit: impl FnMut(&Path) -> bool,
) -> Result<usize, SearchError> {
    std::fs::metadata(root)
        .map_err(|error| SearchError::Traversal(format!("{}: {error}", root.display())))?;
    let walker = ignore::WalkBuilder::new(root)
        .hidden(false)
        .ignore(!include_ignored)
        .git_ignore(!include_ignored)
        .git_global(!include_ignored)
        .git_exclude(!include_ignored)
        .require_git(false)
        .parents(!include_ignored)
        .follow_links(false)
        .sort_by_file_path(Path::cmp)
        .filter_entry(|entry| entry.file_name() != ".git")
        .build();
    let mut unreadable = 0;
    for entry in walker {
        if cancel.is_cancelled() {
            return Err(SearchError::Cancelled);
        }
        // The root was checked above; an unreadable child is counted and skipped.
        let Ok(entry) = entry else {
            unreadable += 1;
            continue;
        };
        let is_file = entry.file_type().is_some_and(|kind| kind.is_file())
            || (entry.path_is_symlink() && entry.path().is_file());
        if is_file && !visit(entry.path()) {
            break;
        }
    }
    Ok(unreadable)
}

/// Finds files named `name` under `root`, examining at most `max_files` files so
/// the cost and the answer stay bounded and deterministic.
pub(crate) async fn find_by_name(
    root: &Path,
    name: std::ffi::OsString,
    max_files: usize,
    cancel: &CancellationToken,
) -> Vec<PathBuf> {
    let root = root.to_path_buf();
    run_blocking(cancel, move |cancel| {
        let mut found = Vec::new();
        let mut examined = 0;
        walk_files(&root, false, &cancel, |path| {
            examined += 1;
            if path.file_name() == Some(name.as_os_str()) {
                found.push(path.to_path_buf());
            }
            examined < max_files
        })?;
        Ok(found)
    })
    .await
    .unwrap_or_default()
}

/// Runs blocking search work, stopping it when the caller is cancelled or dropped.
async fn run_blocking<T: Send + 'static>(
    cancel: &CancellationToken,
    work: impl FnOnce(CancellationToken) -> Result<T, SearchError> + Send + 'static,
) -> Result<T, SearchError> {
    let token = cancel.child_token();
    let _stop_on_drop = token.clone().drop_guard();
    tokio::task::spawn_blocking(move || work(token))
        .await
        .map_err(|error| SearchError::Traversal(error.to_string()))?
}

/// Returns true when a pattern should match case-sensitively under smart case:
/// it has an uppercase letter outside escapes such as `\W` and `\p{Lu}`, and
/// no inline `(?i)` flag already chose.
fn smart_case_sensitive(pattern: &str) -> bool {
    if pattern.contains("(?i") {
        return false;
    }
    let mut chars = pattern.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            if let Some('p' | 'P') = chars.next() {
                if chars.clone().next() == Some('{') {
                    chars.by_ref().find(|ch| *ch == '}');
                } else {
                    chars.next();
                }
            }
        } else if ch.is_uppercase() {
            return true;
        }
    }
    false
}

/// Whether every line match is also a whole-file match. Text anchors (`\A`,
/// `\z`) and an inline flag group turning multi-line mode off are not.
fn prefilter_safe(pattern: &str) -> bool {
    let disables_multi_line = pattern.match_indices("(?").any(|(start, _)| {
        let flags = &pattern[start + 2..];
        let flags = &flags[..flags.find([')', ':']).unwrap_or(flags.len())];
        flags
            .split_once('-')
            .is_some_and(|(_, off)| off.contains('m'))
    });
    !(disables_multi_line || pattern.contains("\\A") || pattern.contains("\\z"))
}

/// Searches file contents line by line.
///
/// # Errors
///
/// Returns an error for an invalid glob, an unreadable root, or cancellation.
pub async fn grep(
    request: GrepRequest,
    root: &Path,
    workspace: &Path,
    cancel: &CancellationToken,
) -> Result<GrepMatches, SearchError> {
    let root = root.to_path_buf();
    let workspace = workspace.to_path_buf();
    run_blocking(cancel, move |cancel| {
        let case_sensitive = request
            .case_sensitive
            .unwrap_or_else(|| smart_case_sensitive(&request.pattern));
        let build = |source: &str, whole_file: bool| {
            regex::RegexBuilder::new(source)
                .case_insensitive(!case_sensitive)
                .multi_line(whole_file)
                .crlf(whole_file)
                .build()
        };
        let (source, regex, literal_fallback) = match build(&request.pattern, false) {
            Ok(regex) => (request.pattern.clone(), regex, None),
            Err(error) => {
                let source = regex::escape(&request.pattern);
                let regex = build(&source, false)
                    .map_err(|error| SearchError::InvalidPattern(error.to_string()))?;
                (source, regex, Some(error.to_string()))
            }
        };
        // Any line match is also a match in the whole file, so a file without
        // one is skipped before it is split into lines.
        let prefilter = prefilter_safe(&source)
            .then(|| build(&source, true).ok())
            .flatten();
        // File names are matched without regard to case, whatever the pattern's case.
        let filter = nonblank_glob(request.glob.as_deref())
            .map(|glob| PathFilter::new(glob, true, &root, &workspace))
            .transpose()?;
        let mut result = GrepMatches {
            literal_fallback,
            case_sensitive,
            ..GrepMatches::default()
        };
        let mut per_file = BTreeMap::new();
        let mut skipped = Skipped::default();
        let unreadable = walk_files(&root, request.include_ignored, &cancel, |path| {
            if filter.as_ref().is_some_and(|filter| !filter.matches(path)) {
                return true;
            }
            let text = match read_text(path) {
                Ok(text) => text,
                Err(Skip::Binary) => {
                    skipped.binary += 1;
                    return true;
                }
                Err(Skip::Oversized) => {
                    skipped.oversized += 1;
                    return true;
                }
                Err(Skip::Unreadable) => {
                    skipped.unreadable += 1;
                    return true;
                }
            };
            result.files_searched += 1;
            if prefilter
                .as_ref()
                .is_some_and(|prefilter| !prefilter.is_match(&text))
            {
                return true;
            }
            let mut count = 0;
            for (index, line) in split_file_text(&text).lines.into_iter().enumerate() {
                if !regex.is_match(&line) {
                    continue;
                }
                count += 1;
                result.total += 1;
                if result.matches.len() < request.keep {
                    result.matches.push(SearchMatch {
                        file: path.to_path_buf(),
                        line_number: index + 1,
                        line_content: line,
                    });
                }
                if result.total >= MAX_COUNTED_MATCHES {
                    result.capped = true;
                    break;
                }
            }
            if count > 0 {
                per_file.insert(path.to_path_buf(), count);
            }
            !result.capped
        })?;
        skipped.unreadable += unreadable;
        result.skipped = skipped;
        result.per_file = per_file.into_iter().collect();
        Ok(result)
    })
    .await
}

enum Skip {
    Binary,
    Oversized,
    Unreadable,
}

/// Reads a searchable text file; binary and oversized files are skipped.
fn read_text(path: &Path) -> Result<String, Skip> {
    let metadata = std::fs::metadata(path).map_err(|_| Skip::Unreadable)?;
    if metadata.len() > MAX_SEARCH_FILE_BYTES {
        return Err(Skip::Oversized);
    }
    let bytes = std::fs::read(path).map_err(|_| Skip::Unreadable)?;
    if bytes[..bytes.len().min(8192)].contains(&0) {
        return Err(Skip::Binary);
    }
    // Line 1 of a BOM file starts after the BOM, as it does in read_file rows.
    let text = bytes.strip_prefix("\u{feff}".as_bytes()).unwrap_or(&bytes);
    Ok(String::from_utf8_lossy(text).into_owned())
}

/// Finds files whose path relative to `root` or `workspace`, or whose name,
/// matches a glob. Braces, `**`, and character classes are supported.
///
/// # Errors
///
/// Returns an error for an invalid glob, an unreadable root, or cancellation.
pub async fn glob(
    pattern: &str,
    case_sensitive: bool,
    include_ignored: bool,
    root: &Path,
    workspace: &Path,
    cancel: &CancellationToken,
) -> Result<GlobMatches, SearchError> {
    let filter = PathFilter::new(pattern, !case_sensitive, root, workspace)?;
    let root = root.to_path_buf();
    run_blocking(cancel, move |cancel| {
        let mut result = GlobMatches::default();
        result.unreadable = walk_files(&root, include_ignored, &cancel, |path| {
            if filter.matches(path) {
                result.paths.push(path.to_path_buf());
                result.capped = result.paths.len() >= MAX_GLOB_PATHS;
            }
            !result.capped
        })?;
        Ok(result)
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tree(files: &[(&str, &str)]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for (path, text) in files {
            let path = dir.path().join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
        dir
    }

    async fn grep_in(dir: &Path, root: &str, pattern: &str, glob: Option<&str>) -> GrepMatches {
        grep(
            GrepRequest {
                pattern: pattern.into(),
                case_sensitive: None,
                glob: glob.map(Into::into),
                include_ignored: false,
                keep: 100,
            },
            &dir.join(root),
            dir,
            &CancellationToken::new(),
        )
        .await
        .unwrap()
    }

    fn names(dir: &Path, paths: impl IntoIterator<Item = PathBuf>) -> Vec<String> {
        paths
            .into_iter()
            .map(|path| path.strip_prefix(dir).unwrap().display().to_string())
            .collect()
    }

    #[tokio::test]
    async fn walks_respect_gitignore_include_hidden_and_skip_git() {
        let dir = tree(&[
            (".gitignore", "target/\n"),
            ("src/lib.rs", "needle"),
            (".github/ci.yml", "needle"),
            ("target/out.rs", "needle"),
            (".git/config", "needle"),
        ]);
        let found = grep_in(dir.path(), ".", "needle", None).await;
        assert_eq!(
            names(dir.path(), found.per_file.into_iter().map(|(path, _)| path)),
            [".github/ci.yml", "src/lib.rs"]
        );
        let explicit = grep_in(dir.path(), "target", "needle", None).await;
        assert_eq!(
            explicit.total, 1,
            "an explicitly named ignored directory is searched"
        );
    }

    #[tokio::test]
    async fn blank_glob_is_absent_for_directories_and_explicit_files() {
        let dir = tree(&[("src/lib.rs", "needle")]);
        for root in [".", "src/lib.rs"] {
            for glob in ["", " \t\n "] {
                let found = grep_in(dir.path(), root, "needle", Some(glob)).await;
                assert_eq!(found.total, 1, "root={root}, glob={glob:?}");
                assert_eq!(found.files_searched, 1);
            }
        }
    }

    #[tokio::test]
    async fn shared_walk_can_include_ignored_without_changing_recovery_policy() {
        let dir = tree(&[
            (".gitignore", "target/\nsrc/parent-ignored.txt\n"),
            (".ignore", "cache/\n"),
            (".git/info/exclude", "excluded.txt\n"),
            (".git/config", "needle"),
            (".hidden.txt", "needle"),
            ("src/lib.txt", "needle"),
            ("src/parent-ignored.txt", "needle"),
            ("target/out.txt", "needle"),
            ("cache/out.txt", "needle"),
            ("excluded.txt", "needle"),
        ]);
        let cancel = CancellationToken::new();
        for include_ignored in [false, true] {
            let expected = if include_ignored {
                vec![
                    ".hidden.txt",
                    "cache/out.txt",
                    "excluded.txt",
                    "src/lib.txt",
                    "src/parent-ignored.txt",
                    "target/out.txt",
                ]
            } else {
                vec![".hidden.txt", "src/lib.txt"]
            };
            let found = grep(
                GrepRequest {
                    pattern: "needle".into(),
                    case_sensitive: None,
                    glob: None,
                    include_ignored,
                    keep: 100,
                },
                dir.path(),
                dir.path(),
                &cancel,
            )
            .await
            .unwrap();
            assert_eq!(
                names(dir.path(), found.matches.into_iter().map(|m| m.file)),
                expected
            );
            let found = glob(
                "*.txt",
                false,
                include_ignored,
                dir.path(),
                dir.path(),
                &cancel,
            )
            .await
            .unwrap();
            assert_eq!(names(dir.path(), found.paths), expected);
            let found = glob(
                "*.txt",
                false,
                include_ignored,
                &dir.path().join("src"),
                dir.path(),
                &cancel,
            )
            .await
            .unwrap();
            assert_eq!(found.paths.len(), if include_ignored { 2 } else { 1 });
        }
        let found = find_by_name(dir.path(), "out.txt".into(), 100, &cancel).await;
        assert!(
            found.is_empty(),
            "missing-path recovery still respects ignore rules"
        );
        let found = find_by_name(dir.path(), "lib.txt".into(), 100, &cancel).await;
        assert_eq!(names(dir.path(), found), ["src/lib.txt"]);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn including_ignored_does_not_follow_directory_symlinks() {
        let dir = tree(&[("src/lib.txt", "needle")]);
        std::os::unix::fs::symlink("src", dir.path().join("linked-dir")).unwrap();
        std::os::unix::fs::symlink("src/lib.txt", dir.path().join("linked-file.txt")).unwrap();
        for include_ignored in [false, true] {
            let found = glob(
                "*.txt",
                false,
                include_ignored,
                dir.path(),
                dir.path(),
                &CancellationToken::new(),
            )
            .await
            .unwrap();
            assert_eq!(
                names(dir.path(), found.paths),
                ["linked-file.txt", "src/lib.txt"]
            );
        }
    }

    #[tokio::test]
    async fn smart_case_and_invalid_regex_fall_back_sensibly() {
        let dir = tree(&[("a.txt", "Needle\nneedle\nSome\\('/')|x\n")]);
        assert_eq!(grep_in(dir.path(), ".", "needle", None).await.total, 2);
        assert_eq!(grep_in(dir.path(), ".", "Needle", None).await.total, 1);
        assert!(
            !grep_in(dir.path(), ".", "\\Wneedle", None)
                .await
                .case_sensitive
        );
        let literal = grep_in(dir.path(), ".", "Some\\('/')|", None).await;
        assert_eq!(literal.total, 1);
        assert!(literal.literal_fallback.is_some());
    }

    #[tokio::test]
    async fn globs_match_relative_to_the_root_or_the_workspace() {
        let dir = tree(&[
            ("crates/a/src/lib.rs", "needle"),
            ("crates/a/src/view/mod.rs", "needle"),
            ("crates/a/README.md", "needle"),
        ]);
        for glob in [
            "*.rs",
            "**/*.rs",
            "crates/**/*.rs",
            "src/**/*.{rs,toml}",
            "./src/*.rs",
        ] {
            assert_eq!(
                grep_in(dir.path(), "crates/a", "needle", Some(glob))
                    .await
                    .total,
                2,
                "{glob}"
            );
        }
        assert_eq!(
            grep_in(dir.path(), "crates/a", "needle", Some("*view*/*.rs"))
                .await
                .total,
            1
        );
    }

    #[tokio::test]
    async fn lines_are_numbered_like_read_file_rows() {
        let dir = tree(&[("a.txt", "\u{feff}first\n\nx\r\nneedle\n")]);
        let empty = grep_in(dir.path(), ".", "^$", None).await;
        assert_eq!(
            empty
                .matches
                .iter()
                .map(|m| m.line_number)
                .collect::<Vec<_>>(),
            [2],
            "no phantom row after the final newline"
        );
        assert_eq!(grep_in(dir.path(), ".", "^first$", None).await.total, 1);
        assert_eq!(grep_in(dir.path(), ".", "^x$", None).await.total, 1);
        let anchored = grep_in(dir.path(), ".", "\\Aneedle", None).await;
        assert_eq!(anchored.matches[0].line_number, 4, "\\A is per line");
    }

    #[test]
    fn smart_case_ignores_escapes_and_respects_inline_flags() {
        assert!(!smart_case_sensitive("\\p{Lu}x"));
        assert!(!smart_case_sensitive("\\pLx"));
        assert!(!smart_case_sensitive("\\Wneedle\\S\\D"));
        assert!(!smart_case_sensitive("(?i)NEEDLE"));
        assert!(smart_case_sensitive("\\p{Lu}Needle"));
        assert!(prefilter_safe("foo-main"));
        assert!(!prefilter_safe("(?-m)^foo"));
        assert!(!prefilter_safe("(?s-m:^foo)"));
    }

    #[tokio::test]
    async fn skipped_candidates_are_counted() {
        let dir = tree(&[("bin.dat", "needle\0"), ("a.txt", "needle")]);
        let found = grep_in(dir.path(), "bin.dat", "needle", None).await;
        assert_eq!(found.files_searched, 0);
        assert_eq!(found.skipped.binary, 1);
        assert_eq!(found.skipped.to_string(), "1 binary");
    }

    #[tokio::test]
    async fn keep_bounds_rows_but_every_match_is_counted() {
        let dir = tree(&[("a.txt", "x\nx\nx\n"), ("b.txt", "x\n")]);
        let found = grep(
            GrepRequest {
                pattern: "x".into(),
                case_sensitive: None,
                glob: None,
                include_ignored: false,
                keep: 2,
            },
            dir.path(),
            dir.path(),
            &CancellationToken::new(),
        )
        .await
        .unwrap();
        assert_eq!(found.matches.len(), 2);
        assert_eq!(found.total, 4);
        assert_eq!(found.files_searched, 2);
        assert_eq!(found.per_file.len(), 2);
    }

    #[tokio::test]
    async fn glob_supports_braces_and_bare_names() {
        let dir = tree(&[
            ("AGENTS.md", ""),
            ("docs/GUIDES.md", ""),
            ("docs/other.md", ""),
        ]);
        let cancel = CancellationToken::new();
        let found = glob(
            "**/{GUIDES,AGENTS}.md",
            false,
            false,
            dir.path(),
            dir.path(),
            &cancel,
        )
        .await
        .unwrap();
        assert_eq!(
            names(dir.path(), found.paths),
            ["AGENTS.md", "docs/GUIDES.md"]
        );
        let found = glob("other.md", false, false, dir.path(), dir.path(), &cancel)
            .await
            .unwrap();
        assert_eq!(names(dir.path(), found.paths), ["docs/other.md"]);
    }

    #[tokio::test]
    async fn cancellation_stops_the_walk() {
        let dir = tree(&[("a.txt", "x")]);
        let cancel = CancellationToken::new();
        cancel.cancel();
        for include_ignored in [false, true] {
            assert!(matches!(
                glob("*", false, include_ignored, dir.path(), dir.path(), &cancel).await,
                Err(SearchError::Cancelled)
            ));
            assert!(matches!(
                grep(
                    GrepRequest {
                        pattern: "x".into(),
                        case_sensitive: None,
                        glob: None,
                        include_ignored,
                        keep: 100,
                    },
                    dir.path(),
                    dir.path(),
                    &cancel,
                )
                .await,
                Err(SearchError::Cancelled)
            ));
        }
    }

    #[tokio::test]
    async fn an_unreadable_root_is_an_error_not_an_empty_result() {
        let dir = tempfile::tempdir().unwrap();
        let error = glob(
            "*",
            false,
            false,
            &dir.path().join("missing"),
            dir.path(),
            &CancellationToken::new(),
        )
        .await
        .unwrap_err();
        assert!(matches!(error, SearchError::Traversal(_)));
    }
}
