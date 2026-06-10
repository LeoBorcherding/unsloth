use std::path::Path;

pub(crate) const FILE_PATH_DESCRIPTION: &str = "Workspace-relative file path preferred, for example crates/foo/src/lib.rs. Absolute paths are also accepted. If Glob, Grep, CodeSearch, or LSP returned the target, copy that exact path.";
pub(crate) const SEARCH_PATH_DESCRIPTION: &str = "Workspace-relative file or directory path preferred. Absolute paths are also accepted. If another tool returned the target, copy that exact path.";
pub(crate) const DIRECTORY_PATH_DESCRIPTION: &str = "Workspace-relative directory path preferred. Absolute paths are also accepted. If another tool returned the directory, copy that exact path.";
pub(crate) const NOTEBOOK_PATH_DESCRIPTION: &str = "Workspace-relative path to a .ipynb file preferred. Absolute paths are also accepted. If Glob or Grep returned the notebook, copy that exact path.";

pub(crate) fn missing_path_error(
    label: &str,
    field_name: &str,
    requested: &str,
    resolved: &Path,
    working_dir: &Path,
) -> String {
    format!(
        "{label} not found: {}\nRequested {field_name}: {requested}\nResolved path: {}\nWorking directory: {}\nHint: Prefer workspace-relative paths such as crates/foo/src/lib.rs. If Glob, Grep, CodeSearch, or LSP returned a matching file, copy the exact returned path instead of reconstructing it.",
        resolved.display(),
        resolved.display(),
        working_dir.display()
    )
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
        "{action}: {error}\nRequested {field_name}: {requested}\nResolved path: {}\nWorking directory: {}\nHint: Re-check the path with Glob or Grep and copy the exact returned path.",
        resolved.display(),
        working_dir.display()
    )
}
