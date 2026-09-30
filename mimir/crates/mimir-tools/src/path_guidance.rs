use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use crate::ToolContext;

// Local recovery inspects one directory.
const MAX_LOCAL_ENTRIES: usize = 64;
// Same-name recovery examines a bounded number of workspace files.
const MAX_NAME_SEARCH_FILES: usize = 20_000;
const MAX_NAME_SUGGESTIONS: usize = 5;

pub(crate) const FILE_PATH_DESCRIPTION: &str = "Workspace-relative file path preferred, for example crates/foo/src/lib.rs. Absolute paths are also accepted. If search_paths_by_glob or search_contents_by_grep returned the target, copy that exact path.";
pub(crate) const SEARCH_PATH_DESCRIPTION: &str = "Literal workspace-relative file or directory path preferred; use glob for wildcard filters. Absolute paths are also accepted. If another tool returned the target, copy that exact path.";
pub(crate) const DIRECTORY_PATH_DESCRIPTION: &str = "Literal workspace-relative directory path preferred; files are invalid and wildcard filters belong in pattern. Absolute paths are also accepted. If another tool returned the directory, copy that exact path.";

pub(crate) async fn missing_path_error(
    label: &str,
    field_name: &str,
    requested: &str,
    resolved: &Path,
    ctx: &ToolContext,
) -> String {
    let working_dir = ctx.working_dir.as_path();
    let mut message = format!(
        "{label} not found: {}\nRequested {field_name}: {requested}\nResolved path: {}\nWorking directory: {}\nHint: If a search returned the target, copy the exact returned path. Suggestions below are advisory; no alternate path was read. If this is a generated artifact, verify its producer has created it before retrying.",
        resolved.display(),
        resolved.display(),
        working_dir.display()
    );
    if requested.contains(['*', '?', '[', ']']) {
        let _ = write!(
            message,
            "\n{field_name} is a literal path, not a wildcard filter. Use search_paths_by_glob with a directory in path and wildcards in pattern; for search_contents_by_grep put file filters in glob, not path."
        );
    }
    append_local_recovery(&mut message, resolved, working_dir);
    append_same_name_files(&mut message, resolved, ctx).await;
    message
}

/// Lists workspace files with the requested file name; models often guess the
/// directory of a file whose name they know.
async fn append_same_name_files(message: &mut String, resolved: &Path, ctx: &ToolContext) {
    let Some(name) = resolved.file_name().filter(|name| {
        Path::new(name).extension().is_some() && !name.to_string_lossy().contains(['*', '?', '['])
    }) else {
        return;
    };
    let working_dir = ctx.working_dir.as_path();
    let found = crate::tool_primitives::search::find_by_name(
        working_dir,
        name.to_owned(),
        MAX_NAME_SEARCH_FILES,
        &ctx.cancel_token,
    )
    .await;
    if found.is_empty() {
        return;
    }
    let mut listed = found
        .iter()
        .take(MAX_NAME_SUGGESTIONS)
        .map(|path| workspace_display(path, working_dir))
        .collect::<Vec<_>>();
    if found.len() > MAX_NAME_SUGGESTIONS {
        listed.push(format!("{} more", found.len() - MAX_NAME_SUGGESTIONS));
    }
    let _ = write!(
        message,
        "\nWorkspace files with this name: {}",
        listed.join(", ")
    );
}

pub(crate) async fn path_io_error(
    action: &str,
    error: &std::io::Error,
    field_name: &str,
    requested: &str,
    resolved: &Path,
    ctx: &ToolContext,
) -> String {
    if error.kind() == std::io::ErrorKind::NotFound {
        return format!(
            "{action}: {error}\n{}",
            missing_path_error("Path", field_name, requested, resolved, ctx).await
        );
    }
    format!(
        "{action}: {error}\nRequested {field_name}: {requested}\nResolved path: {}\nWorking directory: {}",
        resolved.display(),
        ctx.working_dir.display()
    )
}

/// Renders a path for model-facing messages: workspace-relative with
/// forward slashes when it lives under the working directory, otherwise
/// the full forward-slashed path.
pub(crate) fn workspace_display(path: &Path, working_dir: &Path) -> String {
    path.strip_prefix(working_dir)
        .map_or_else(|_| slash_path(path), slash_path)
}

fn append_local_recovery(message: &mut String, resolved: &Path, working_dir: &Path) {
    let Some(parent) = resolved
        .ancestors()
        .skip(1)
        .find(|path| std::fs::metadata(path).is_ok_and(|metadata| metadata.is_dir()))
    else {
        return;
    };
    let display_parent = workspace_display(parent, working_dir);
    let _ = write!(
        message,
        "\nNearest existing directory: {}",
        if display_parent.is_empty() {
            "."
        } else {
            &display_parent
        }
    );
    if let Some(alternate) = module_layout_alternative(resolved)
        && std::fs::metadata(&alternate).is_ok_and(|metadata| metadata.is_file())
    {
        let _ = write!(
            message,
            "\nDid you mean: {}",
            workspace_display(&alternate, working_dir)
        );
        return;
    }
    let Ok(entries) = std::fs::read_dir(parent) else {
        return;
    };
    let mut entries = entries
        .take(MAX_LOCAL_ENTRIES)
        .filter_map(Result::ok)
        .collect::<Vec<_>>();
    entries.sort_by_key(std::fs::DirEntry::file_name);
    let Ok(missing) = resolved.strip_prefix(parent) else {
        return;
    };
    let mut components = missing.components();
    let Some(first) = components.next() else {
        return;
    };
    let tail = components.as_path();
    let mut candidates = Vec::new();
    for entry in &entries {
        let distance = levenshtein(
            &first.as_os_str().to_string_lossy(),
            &entry.file_name().to_string_lossy(),
        );
        // A matching remaining suffix is stronger evidence than name similarity.
        if tail.as_os_str().is_empty() && distance > 2 {
            continue;
        }
        let candidate = entry.path().join(tail);
        if std::fs::metadata(&candidate)
            .is_ok_and(|metadata| metadata.is_file() || metadata.is_dir())
        {
            candidates.push((distance, candidate));
        }
    }
    candidates.sort();
    if let Some((_, candidate)) = candidates.first() {
        let _ = write!(
            message,
            "\nDid you mean: {}",
            workspace_display(candidate, working_dir)
        );
    } else if !entries.is_empty() {
        let nearby = entries
            .iter()
            .take(5)
            .map(|entry| workspace_display(&entry.path(), working_dir))
            .collect::<Vec<_>>();
        let _ = write!(
            message,
            "\nNearby entries (not replacements): {}",
            nearby.join(", ")
        );
    }
}

fn module_layout_alternative(path: &Path) -> Option<PathBuf> {
    if path.file_name()? == "mod.rs" {
        Some(path.parent()?.with_extension("rs"))
    } else if path.extension()? == "rs" {
        Some(path.with_extension("").join("mod.rs"))
    } else {
        None
    }
}

fn slash_path(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

fn levenshtein(left: &str, right: &str) -> usize {
    let right_chars = right.chars().collect::<Vec<_>>();
    let mut costs = (0..=right_chars.len()).collect::<Vec<_>>();

    for (left_index, left_char) in left.chars().enumerate() {
        let mut previous = costs[0];
        costs[0] = left_index + 1;
        for (right_index, right_char) in right_chars.iter().enumerate() {
            let insert = costs[right_index + 1] + 1;
            let delete = costs[right_index] + 1;
            let replace = previous + usize::from(left_char != *right_char);
            previous = costs[right_index + 1];
            costs[right_index + 1] = insert.min(delete).min(replace);
        }
    }

    costs[right_chars.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn path_regression_local_recovery_and_module_layout() {
        let temp = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(temp.path().join("src/foo")).unwrap();
        std::fs::write(temp.path().join("src/foo/mod.rs"), "").unwrap();
        std::fs::write(temp.path().join("src/bar.rs"), "").unwrap();
        for (requested, suggestion) in [
            ("src/foo.rs", "src/foo/mod.rs"),
            ("src/bar/mod.rs", "src/bar.rs"),
            ("scr/bar.rs", "src/bar.rs"),
        ] {
            let message = missing_path_error(
                "File",
                "paths",
                requested,
                &temp.path().join(requested),
                &crate::test_support::tool_context(temp.path().to_path_buf()),
            )
            .await;
            assert!(
                message.contains(&format!("Did you mean: {suggestion}")),
                "{message}"
            );
            assert!(message.contains("Nearest existing directory:"), "{message}");
        }
    }

    #[tokio::test]
    async fn distant_files_with_the_same_name_are_listed_separately() {
        let temp = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(temp.path().join("nested/src")).unwrap();
        std::fs::write(temp.path().join("nested/src/lib.rs"), "").unwrap();
        let message = missing_path_error(
            "File",
            "paths",
            "src/lib.rs",
            &temp.path().join("src/lib.rs"),
            &crate::test_support::tool_context(temp.path().to_path_buf()),
        )
        .await;
        assert!(!message.contains("Did you mean:"), "{message}");
        assert!(message.contains("Nearest existing directory: ."));
        assert!(message.contains("Nearby entries (not replacements): nested"));
        assert!(
            message.contains("Workspace files with this name: nested/src/lib.rs"),
            "{message}"
        );
    }

    #[tokio::test]
    async fn missing_path_error_suggests_workspace_near_miss() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let workspace = temp.path().join("mimir");
        let file = workspace
            .join("crates")
            .join("mimir-agent")
            .join("src")
            .join("summary_runtime.rs");
        std::fs::create_dir_all(file.parent().expect("fixture should have parent"))
            .expect("fixture directory should be created");
        std::fs::write(&file, "fn main() {}\n").expect("fixture file should be written");
        let requested = temp
            .path()
            .join("cerei")
            .join("crates")
            .join("mimir-agent")
            .join("src")
            .join("summary_runtime.rs");

        let message = missing_path_error(
            "File",
            "file_path",
            &requested.to_string_lossy(),
            &requested,
            &crate::test_support::tool_context(workspace.clone()),
        )
        .await;

        assert!(message.contains("Did you mean: crates/mimir-agent/src/summary_runtime.rs"));
    }

    #[tokio::test]
    async fn missing_path_error_omits_suggestion_without_near_miss() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let workspace = temp.path();
        let requested = workspace.join("missing.rs");

        let message = missing_path_error(
            "File",
            "file_path",
            "missing.rs",
            &requested,
            &crate::test_support::tool_context(workspace.to_path_buf()),
        )
        .await;

        assert!(!message.contains("Did you mean:"));
    }
}
