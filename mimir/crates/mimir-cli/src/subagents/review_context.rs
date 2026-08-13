//! Launch-time Git evidence for review subagents.

use std::path::Path;

const PATCH_CHARS: usize = 24_000;
const STAT_CHARS: usize = 4_000;
const STATUS_ITEMS: usize = 200;

#[derive(PartialEq, Eq)]
struct ReviewState {
    status: cersei_tools::tool_primitives::git::GitStatus,
    head: String,
    staged: String,
    unstaged: String,

    staged_stat: String,
    unstaged_stat: String,
}

pub(crate) async fn capture(cwd: &Path) -> Result<String, String> {
    use cersei_tools::tool_primitives::git;

    if !git::is_git_worktree(cwd) {
        return Err("Review subagent requires a Git repository".to_string());
    }
    let state = read_state(cwd).await?;
    let status = &state.status;
    if status.files.is_empty() {
        return Err(
            "Review subagent requires at least one staged, unstaged, or untracked change"
                .to_string(),
        );
    }
    let root = git::repository_root(cwd)
        .await
        .map_err(|error| error.to_string())?;

    ensure_unchanged(&state, &read_state(cwd).await?)?;

    let mut markdown = format!(
        "## Launch-time Git snapshot\n\nCaptured: {}\nRepository root: {}\nBranch: {}\nHEAD: {}\n\nThis is point-in-time evidence captured when the review attempt was admitted. Inspect current files or read-only Git evidence when more detail is needed.\n\n### Changed files\n",
        chrono::Utc::now().to_rfc3339(),
        root.display(),
        state.status.branch.as_deref().unwrap_or("(detached)"),
        state.head,
    );
    for file in state.status.files.iter().take(STATUS_ITEMS) {
        markdown.push_str(&format!("- {} {}\n", file.status, file.path));
    }
    if state.status.files.len() > STATUS_ITEMS {
        markdown.push_str(&format!(
            "- [{} additional paths omitted]\n",
            state.status.files.len() - STATUS_ITEMS
        ));
    }
    append_section(
        &mut markdown,
        "Staged diff statistics",
        &state.staged_stat,
        STAT_CHARS,
    );
    append_section(
        &mut markdown,
        "Unstaged diff statistics",
        &state.unstaged_stat,
        STAT_CHARS,
    );
    let untracked = state
        .status
        .files
        .iter()
        .filter(|file| file.status == "??")
        .map(|file| file.path.as_str())
        .collect::<Vec<_>>();
    markdown.push_str("\n### Untracked paths\n");
    if untracked.is_empty() {
        markdown.push_str("(none)\n");
    } else {
        for path in untracked {
            markdown.push_str(&format!("- {path}\n"));
        }
        markdown.push_str("Untracked file contents were not injected.\n");
    }
    append_section(&mut markdown, "Staged diff", &state.staged, PATCH_CHARS);
    append_section(&mut markdown, "Unstaged diff", &state.unstaged, PATCH_CHARS);
    Ok(markdown)
}
fn ensure_unchanged(before: &ReviewState, after: &ReviewState) -> Result<(), String> {
    if before == after {
        Ok(())
    } else {
        Err(
            "Repository changed while capturing the review snapshot; retry after active mutations settle"
                .to_string(),
        )
    }
}

async fn read_state(cwd: &Path) -> Result<ReviewState, String> {
    use cersei_tools::tool_primitives::git;

    Ok(ReviewState {
        status: git::status(cwd).await.map_err(|error| error.to_string())?,
        head: git::head(cwd).await.map_err(|error| error.to_string())?,
        staged: git::diff(cwd, true)
            .await
            .map_err(|error| error.to_string())?,
        unstaged: git::diff(cwd, false)
            .await
            .map_err(|error| error.to_string())?,

        staged_stat: git::diff_stat(cwd, true)
            .await
            .map_err(|error| error.to_string())?,
        unstaged_stat: git::diff_stat(cwd, false)
            .await
            .map_err(|error| error.to_string())?,
    })
}

fn append_section(output: &mut String, title: &str, text: &str, limit: usize) {
    output.push_str(&format!("\n### {title}\n```diff\n"));
    let rendered = cersei_types::text::take_chars(text, limit);
    output.push_str(&rendered);
    if rendered.chars().count() < text.chars().count() {
        output.push_str(&format!(
            "\n[{} characters omitted]\n",
            text.chars().count() - rendered.chars().count()
        ));
    }
    output.push_str("\n```\n");
}

#[cfg(test)]
mod tests {
    use super::*;
    use cersei_tools::tool_primitives::git::{GitFileStatus, GitStatus};

    fn state(unstaged: &str) -> ReviewState {
        ReviewState {
            status: GitStatus {
                branch: Some("main".to_string()),
                files: vec![GitFileStatus {
                    path: "src/lib.rs".to_string(),
                    status: "M".to_string(),
                }],
            },
            head: "abc123".to_string(),
            staged: String::new(),
            unstaged: unstaged.to_string(),
            staged_stat: String::new(),
            unstaged_stat: "1 file changed".to_string(),
        }
    }

    #[test]
    fn changed_repository_state_rejects_the_review_snapshot() {
        let before = state("old patch");
        let after = state("new patch");

        assert!(ensure_unchanged(&before, &before).is_ok());
        assert_eq!(
            ensure_unchanged(&before, &after).unwrap_err(),
            "Repository changed while capturing the review snapshot; retry after active mutations settle"
        );
    }
}
