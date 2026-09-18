use std::collections::VecDeque;
use std::fmt::Write as _;
use std::path::Path;

const MAX_NEAR_MISS_SCAN_ENTRIES: usize = 20_000;
const SKIPPED_NEAR_MISS_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".direnv",
    ".cache",
    ".codebase-memory",
];

pub(crate) const FILE_PATH_DESCRIPTION: &str = "Workspace-relative file path preferred, for example crates/foo/src/lib.rs. Absolute paths are also accepted. If search_paths_by_glob or search_contents_by_grep returned the target, copy that exact path.";
pub(crate) const SEARCH_PATH_DESCRIPTION: &str = "Literal workspace-relative file or directory path preferred; use glob for wildcard filters. Absolute paths are also accepted. If another tool returned the target, copy that exact path.";
pub(crate) const DIRECTORY_PATH_DESCRIPTION: &str = "Workspace-relative directory path preferred. Absolute paths are also accepted. If another tool returned the directory, copy that exact path.";

pub(crate) fn missing_path_error(
    label: &str,
    field_name: &str,
    requested: &str,
    resolved: &Path,
    working_dir: &Path,
) -> String {
    let mut message = format!(
        "{label} not found: {}\nRequested {field_name}: {requested}\nResolved path: {}\nWorking directory: {}\nHint: Prefer workspace-relative paths such as crates/foo/src/lib.rs. If search_paths_by_glob or search_contents_by_grep returned a matching file, copy the exact returned path instead of reconstructing it.",
        resolved.display(),
        resolved.display(),
        working_dir.display()
    );
    if let Some(suggestion) = near_miss_path_suggestion(requested, working_dir) {
        let _ = write!(message, "\nDid you mean: {suggestion}");
    }
    message
}

pub(crate) fn path_io_error(
    action: &str,
    error: &dyn std::fmt::Display,
    field_name: &str,
    requested: &str,
    resolved: &Path,
    working_dir: &Path,
) -> String {
    format!(
        "{action}: {error}\nRequested {field_name}: {requested}\nResolved path: {}\nWorking directory: {}\nHint: Re-check the path with search_paths_by_glob or search_contents_by_grep and copy the exact returned path.",
        resolved.display(),
        working_dir.display()
    )
}

/// Renders a path for model-facing messages: workspace-relative with
/// forward slashes when it lives under the working directory, otherwise
/// the full forward-slashed path.
pub(crate) fn workspace_display(path: &Path, working_dir: &Path) -> String {
    path.strip_prefix(working_dir)
        .map_or_else(|_| slash_path(path), slash_path)
}

fn near_miss_path_suggestion(requested: &str, working_dir: &Path) -> Option<String> {
    let requested_path = Path::new(requested);
    let requested_name = requested_path.file_name()?.to_string_lossy();
    if requested_name.is_empty() {
        return None;
    }

    let requested_display = slash_path(requested_path);
    let requested_components = path_components(requested_path);
    let mut queue = VecDeque::from([working_dir.to_path_buf()]);
    let mut visited = 0usize;
    let mut best: Option<NearMissCandidate> = None;

    while let Some(dir) = queue.pop_front() {
        if visited >= MAX_NEAR_MISS_SCAN_ENTRIES {
            break;
        }
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut entries = entries.filter_map(Result::ok).collect::<Vec<_>>();
        entries.sort_by_key(std::fs::DirEntry::path);

        for entry in entries {
            visited = visited.saturating_add(1);
            if visited > MAX_NEAR_MISS_SCAN_ENTRIES {
                break;
            }

            let path = entry.path();
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            if file_type.is_dir() && !skip_near_miss_dir(&path) {
                queue.push_back(path.clone());
            }

            if entry.file_name().to_string_lossy() != requested_name {
                continue;
            }

            let display_path = workspace_display(&path, working_dir);
            let suffix = common_suffix_len(&requested_components, &path_components(&path));
            let distance = levenshtein(&requested_display, &slash_path(&path))
                .min(levenshtein(&requested_display, &display_path));

            if suffix < 2 && distance > 8 {
                continue;
            }

            let candidate = NearMissCandidate {
                suffix,
                distance,
                display_path,
            };
            if best
                .as_ref()
                .is_none_or(|best| candidate.is_better_than(best))
            {
                best = Some(candidate);
            }
        }
    }

    best.map(|candidate| candidate.display_path)
}

struct NearMissCandidate {
    suffix: usize,
    distance: usize,
    display_path: String,
}

impl NearMissCandidate {
    fn is_better_than(&self, other: &Self) -> bool {
        self.suffix
            .cmp(&other.suffix)
            .then_with(|| other.distance.cmp(&self.distance))
            .then_with(|| other.display_path.cmp(&self.display_path))
            .is_gt()
    }
}

fn skip_near_miss_dir(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| SKIPPED_NEAR_MISS_DIRS.contains(&name))
}

fn path_components(path: &Path) -> Vec<String> {
    path.components()
        .map(|component| component.as_os_str().to_string_lossy().into_owned())
        .collect()
}

fn common_suffix_len(left: &[String], right: &[String]) -> usize {
    left.iter()
        .rev()
        .zip(right.iter().rev())
        .take_while(|(left, right)| left == right)
        .count()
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

    #[test]
    fn missing_path_error_suggests_workspace_near_miss() {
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
            &workspace,
        );

        assert!(message.contains("Did you mean: crates/mimir-agent/src/summary_runtime.rs"));
    }

    #[test]
    fn missing_path_error_omits_suggestion_without_near_miss() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let workspace = temp.path();
        let requested = workspace.join("missing.rs");

        let message = missing_path_error("File", "file_path", "missing.rs", &requested, workspace);

        assert!(!message.contains("Did you mean:"));
    }
}
