use std::path::{Path, PathBuf};

/// Formats a working directory for compact UI display, replacing the user's
/// home directory with `~` when possible.
pub(super) fn format_cwd(path: &Path) -> String {
    format_cwd_with_home(path, dirs::home_dir().as_deref())
}

fn format_cwd_with_home(path: &Path, home: Option<&Path>) -> String {
    let Some(home) = home else {
        return path.display().to_string();
    };
    if path == home {
        return "~".to_string();
    }
    let Ok(relative) = path.strip_prefix(home) else {
        return path.display().to_string();
    };

    let mut compact = PathBuf::from("~");
    compact.push(relative);
    compact.display().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replaces_home_prefix_without_touching_unrelated_paths() {
        let home = Path::new("/home/mimir");

        assert_eq!(format_cwd_with_home(home, Some(home)), "~");
        assert_eq!(
            format_cwd_with_home(Path::new("/home/mimir/code/project"), Some(home)),
            format!(
                "~{}code{}project",
                std::path::MAIN_SEPARATOR,
                std::path::MAIN_SEPARATOR
            )
        );
        assert_eq!(
            format_cwd_with_home(Path::new("/workspace/project"), Some(home)),
            Path::new("/workspace/project").display().to_string()
        );
    }

    #[test]
    fn falls_back_to_display_path_without_a_home_directory() {
        let path = Path::new("relative/project");
        assert_eq!(format_cwd_with_home(path, None), path.display().to_string());
    }
}
