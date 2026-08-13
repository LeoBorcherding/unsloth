//! Filesystem Git-worktree detection and async operations via the Git CLI.
//!
//! Worktree detection uses filesystem metadata only. CLI-backed operations use
//! `tokio::process::Command`.

use std::path::Path;

/// Returns whether `path` is inside a Git worktree.
///
/// Both ordinary repositories (`.git` directories) and linked worktrees
/// (`.git` files) are recognized without invoking Git.
#[must_use]
pub fn is_git_worktree(path: &Path) -> bool {
    path.ancestors().any(|ancestor| {
        let dot_git = ancestor.join(".git");
        dot_git.is_dir() || dot_git.is_file()
    })
}

/// Git repository status.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitStatus {
    pub branch: Option<String>,
    pub files: Vec<GitFileStatus>,
}

/// Status of a single file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitFileStatus {
    pub path: String,
    pub status: String, // "M", "A", "D", "??", etc.
}

/// A single git log entry.
#[derive(Debug, Clone)]
pub struct GitLogEntry {
    pub hash: String,
    pub message: String,
}

/// Git errors.
#[derive(Debug)]
pub enum GitError {
    NotARepo,
    CommandFailed(String),
    IoError(std::io::Error),
}

impl std::fmt::Display for GitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotARepo => write!(f, "not a git repository"),
            Self::CommandFailed(msg) => write!(f, "git command failed: {msg}"),
            Self::IoError(e) => write!(f, "I/O error: {e}"),
        }
    }
}

impl std::error::Error for GitError {}

impl From<std::io::Error> for GitError {
    fn from(e: std::io::Error) -> Self {
        Self::IoError(e)
    }
}

async fn git_cmd(path: &Path, args: &[&str]) -> Result<String, GitError> {
    let output = tokio::process::Command::new("git")
        .args(args)
        .current_dir(path)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .output()
        .await?;

    if output.status.success() {
        Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
    } else {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        Err(GitError::CommandFailed(stderr))
    }
}

/// Get the current branch name.
pub async fn current_branch(path: &Path) -> Option<String> {
    git_cmd(path, &["branch", "--show-current"])
        .await
        .ok()
        .filter(|s| !s.is_empty())
}

/// Get the repository status (branch + changed files).
pub async fn status(path: &Path) -> Result<GitStatus, GitError> {
    let branch = current_branch(path).await;

    let output = git_cmd(path, &["status", "--porcelain"]).await?;
    let files: Vec<GitFileStatus> = output
        .lines()
        .filter(|l| !l.is_empty())
        .map(|line| {
            let status = line[..2].trim().to_string();
            let file_path = line[3..].to_string();
            GitFileStatus {
                path: file_path,
                status,
            }
        })
        .collect();

    Ok(GitStatus { branch, files })
}

/// Get the diff (unified format).
/// `staged = true` shows staged changes, `false` shows unstaged.
pub async fn diff(path: &Path, staged: bool) -> Result<String, GitError> {
    if staged {
        git_cmd(path, &["diff", "--cached"])
    } else {
        git_cmd(path, &["diff"])
    }
    .await
}

/// Get the canonical repository root.
pub async fn repository_root(path: &Path) -> Result<std::path::PathBuf, GitError> {
    let root = git_cmd(path, &["rev-parse", "--show-toplevel"]).await?;
    Ok(std::path::PathBuf::from(root))
}

/// Get the current HEAD object identity.
pub async fn head(path: &Path) -> Result<String, GitError> {
    git_cmd(path, &["rev-parse", "HEAD"]).await
}

/// Get compact diff statistics for staged or unstaged changes.
pub async fn diff_stat(path: &Path, staged: bool) -> Result<String, GitError> {
    if staged {
        git_cmd(path, &["diff", "--cached", "--stat"])
    } else {
        git_cmd(path, &["diff", "--stat"])
    }
    .await
}

/// Get recent log entries.
pub async fn log(path: &Path, n: usize) -> Result<Vec<GitLogEntry>, GitError> {
    let output = git_cmd(path, &["log", "--oneline", &format!("-{n}")]).await?;
    let entries = output
        .lines()
        .filter_map(|line| {
            let (hash, message) = line.split_once(' ')?;
            Some(GitLogEntry {
                hash: hash.to_string(),
                message: message.to_string(),
            })
        })
        .collect();
    Ok(entries)
}

// ─── Tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn git_worktree_detection_matrix() {
        enum Fixture {
            DirectoryAtRoot,
            DirectoryFromNested,
            LinkedWorktreeFile,
            Missing,
        }

        let cases = [
            ("detects_normal_repository", Fixture::DirectoryAtRoot, true),
            (
                "detects_repository_from_nested_path",
                Fixture::DirectoryFromNested,
                true,
            ),
            (
                "detects_linked_worktree_git_file",
                Fixture::LinkedWorktreeFile,
                true,
            ),
            ("rejects_non_repository", Fixture::Missing, false),
        ];

        for (label, fixture, expected) in cases {
            let temp = tempfile::tempdir().expect("tempdir should be created");
            let candidate = match fixture {
                Fixture::DirectoryAtRoot => {
                    std::fs::create_dir(temp.path().join(".git")).expect(".git directory");
                    temp.path().to_path_buf()
                }
                Fixture::DirectoryFromNested => {
                    std::fs::create_dir(temp.path().join(".git")).expect(".git directory");
                    let nested = temp.path().join("src/module");
                    std::fs::create_dir_all(&nested).expect("nested path");
                    nested
                }
                Fixture::LinkedWorktreeFile => {
                    std::fs::write(
                        temp.path().join(".git"),
                        "gitdir: /repo/.git/worktrees/linked\n",
                    )
                    .expect(".git file");
                    temp.path().to_path_buf()
                }
                Fixture::Missing => temp.path().to_path_buf(),
            };

            assert_eq!(is_git_worktree(&candidate), expected, "{label}");
        }
    }

    #[tokio::test]
    async fn test_status_empty_repo() {
        let tmp = tempfile::tempdir().unwrap();
        tokio::process::Command::new("git")
            .args(["init"])
            .current_dir(tmp.path())
            .output()
            .await
            .unwrap();

        let st = status(tmp.path()).await.unwrap();
        assert!(st.files.is_empty());
    }
}
