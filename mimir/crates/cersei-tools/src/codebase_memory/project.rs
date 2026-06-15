use std::path::{Path, PathBuf};

/// Builds the codebase-memory project name for a repository path.
#[must_use]
pub fn project_name_for_path(path: &Path) -> String {
    let path = absolute_display_path(path);
    let name = path
        .to_string_lossy()
        .trim_start_matches(&['/', '\\'][..])
        .replace(['/', '\\'], "-");

    if name.is_empty() {
        "root".to_string()
    } else {
        name
    }
}

pub(super) fn anchored_path_filter(root: &Path, path: &str) -> String {
    let relative = workspace_relative_path(root, path);
    let escaped = escape_regex(&relative);
    if escaped.is_empty() {
        return "^".to_string();
    }
    let candidate = root.join(&relative);
    if candidate.is_file() || Path::new(&relative).extension().is_some() {
        format!("^{escaped}$")
    } else {
        format!("^{escaped}(/|$)")
    }
}

fn workspace_relative_path(root: &Path, path: &str) -> String {
    let candidate = Path::new(path);
    let relative = if candidate.is_absolute() {
        candidate.strip_prefix(root).unwrap_or(candidate)
    } else {
        candidate
    };
    relative
        .to_string_lossy()
        .trim_start_matches("./")
        .trim_end_matches('/')
        .to_string()
}

fn escape_regex(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for ch in value.chars() {
        if matches!(
            ch,
            '\\' | '^' | '$' | '.' | '|' | '?' | '*' | '+' | '(' | ')' | '[' | ']' | '{' | '}'
        ) {
            escaped.push('\\');
        }
        escaped.push(ch);
    }
    escaped
}

fn absolute_display_path(path: &Path) -> PathBuf {
    if path.is_absolute() {
        return path.to_path_buf();
    }
    std::env::current_dir().map_or_else(|_| path.to_path_buf(), |cwd| cwd.join(path))
}
