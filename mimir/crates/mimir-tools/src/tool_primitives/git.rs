// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::path::Path;

/// Linked worktrees have a `.git` file.
#[must_use]
pub fn is_git_worktree(path: &Path) -> bool {
    path.ancestors().any(|ancestor| {
        let dot_git = ancestor.join(".git");
        dot_git.is_dir() || dot_git.is_file()
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitStatus {
    pub branch: Option<String>,
    pub files: Vec<GitFileStatus>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitFileStatus {
    pub path: String,
    pub status: String, // "M", "A", "D", "??", etc.
}

#[derive(Debug, Clone)]
pub struct GitLogEntry {
    pub hash: String,
    pub message: String,
}

#[derive(Debug)]
pub enum GitError {
    CommandFailed(String),
    IoError(std::io::Error),
}

impl std::fmt::Display for GitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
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

/// Git would start the programs these settings name, and a sandboxed command can write the project's settings.
const NO_PROGRAMS: &[&str] = &[
    "--no-optional-locks",
    "-c",
    "core.fsmonitor=false",
    "-c",
    "core.hooksPath=/dev/null",
];

async fn git_cmd(path: &Path, args: &[&str]) -> Result<String, GitError> {
    run_git(path, args, &[]).await
}

/// For a command that reads the files of the checkout, which is where Git applies configured filters.
async fn git_cmd_without_filters(path: &Path, args: &[&str]) -> Result<String, GitError> {
    // Git exits with 1 when nothing matches.
    let names = git_cmd(
        path,
        &[
            "config",
            "--null",
            "--name-only",
            "--get-regexp",
            r"^filter\.",
        ],
    )
    .await
    .unwrap_or_default();
    let overrides = names
        .split('\0')
        .filter(|name| !name.is_empty())
        .map(|name| {
            let required = name.ends_with(".required");
            (name, if required { "false" } else { "" })
        })
        .collect::<Vec<_>>();
    run_git(path, args, &overrides).await
}

async fn run_git(
    path: &Path,
    args: &[&str],
    settings: &[(&str, &str)],
) -> Result<String, GitError> {
    let mut command = tokio::process::Command::new("git");
    if !settings.is_empty() {
        // Not `-c name=value`: a filter's name may contain `=`.
        let given = std::env::var("GIT_CONFIG_COUNT")
            .ok()
            .and_then(|count| count.parse::<usize>().ok())
            .unwrap_or(0);
        for (index, (name, value)) in settings.iter().enumerate() {
            command
                .env(format!("GIT_CONFIG_KEY_{}", given + index), name)
                .env(format!("GIT_CONFIG_VALUE_{}", given + index), value);
        }
        command.env("GIT_CONFIG_COUNT", (given + settings.len()).to_string());
    }
    let output = command
        .args(NO_PROGRAMS)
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

pub async fn current_branch(path: &Path) -> Option<String> {
    git_cmd(path, &["branch", "--show-current"])
        .await
        .ok()
        .filter(|s| !s.is_empty())
}

pub async fn status(path: &Path) -> Result<GitStatus, GitError> {
    let branch = current_branch(path).await;

    let output = git_cmd_without_filters(
        path,
        &["status", "--porcelain", "--ignore-submodules=dirty"],
    )
    .await?;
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

const DIFF: &[&str] = &[
    "diff",
    "--no-ext-diff",
    "--no-textconv",
    "--ignore-submodules=dirty",
];

pub async fn diff(path: &Path, staged: bool) -> Result<String, GitError> {
    let mut args = DIFF.to_vec();
    args.extend(staged.then_some("--cached"));
    git_cmd_without_filters(path, &args).await
}

pub async fn repository_root(path: &Path) -> Result<std::path::PathBuf, GitError> {
    let root = git_cmd(path, &["rev-parse", "--show-toplevel"]).await?;
    Ok(std::path::PathBuf::from(root))
}

pub async fn head(path: &Path) -> Result<String, GitError> {
    git_cmd(path, &["rev-parse", "HEAD"]).await
}

pub async fn diff_stat(path: &Path, staged: bool) -> Result<String, GitError> {
    let mut args = DIFF.to_vec();
    args.push("--stat");
    args.extend(staged.then_some("--cached"));
    git_cmd_without_filters(path, &args).await
}

pub async fn log(path: &Path, n: usize) -> Result<Vec<GitLogEntry>, GitError> {
    let output = git_cmd(
        path,
        &["log", "--no-show-signature", "--oneline", &format!("-{n}")],
    )
    .await?;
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

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn git(path: &Path, args: &[&str]) {
        let done = std::process::Command::new("git")
            .args(["-c", "user.name=Test", "-c", "user.email=test@example.com"])
            .args(args)
            .current_dir(path)
            .output()
            .unwrap();
        assert!(done.status.success(), "{done:?}");
    }

    #[tokio::test]
    async fn reading_a_checkout_starts_none_of_the_programs_its_settings_name() {
        let temp = tempfile::tempdir().unwrap();
        let (repo, marks) = (temp.path().join("repo"), temp.path().join("marks"));
        std::fs::create_dir(&repo).unwrap();
        std::fs::create_dir(&marks).unwrap();
        git(&repo, &["init", "-q", "-b", "main"]);
        std::fs::write(repo.join("a.txt"), "one\n").unwrap();
        std::fs::write(repo.join(".gitattributes"), "*.txt filter=a=b diff=d\n").unwrap();
        git(&repo, &["add", "."]);
        git(&repo, &["commit", "-q", "-m", "first"]);
        std::fs::write(repo.join("a.txt"), "one\ntwo\n").unwrap();
        for (name, required) in [
            ("core.fsmonitor", false),
            ("filter.a=b.clean", true),
            ("diff.d.command", false),
            ("diff.d.textconv", false),
        ] {
            let program = format!("touch '{}'; false #", marks.join(name).display());
            git(&repo, &["config", name, &program]);
            if required {
                git(&repo, &["config", "filter.a=b.required", "true"]);
            }
        }

        // Kept as results: a started program can also make Git fail, and what started is the point here.
        let status = status(&repo).await;
        let unstaged = diff(&repo, false).await;
        let staged = diff(&repo, true).await;
        let stat = diff_stat(&repo, false).await;
        let entries = log(&repo, 5).await;
        let started = std::fs::read_dir(&marks)
            .unwrap()
            .map(|mark| mark.unwrap().file_name())
            .collect::<Vec<_>>();
        assert!(started.is_empty(), "started {started:?}");

        let status = status.unwrap();
        assert_eq!(status.branch.as_deref(), Some("main"));
        assert_eq!(status.files.len(), 1, "{status:?}");
        assert!(unstaged.unwrap().contains("+two"));
        assert_eq!(staged.unwrap(), "");
        assert!(stat.unwrap().contains("a.txt"));
        assert_eq!(entries.unwrap().len(), 1);
    }
}
