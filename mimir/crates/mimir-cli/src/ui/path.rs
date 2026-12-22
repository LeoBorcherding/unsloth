use std::path::{Path, PathBuf};

use ratatui::buffer::CellWidth;

use super::text::width::truncate_to_width;

/// Formats a working directory for compact UI display, replacing the user's
/// home directory with `~` when possible.
pub(super) fn format_cwd(path: &Path) -> String {
    format_cwd_with_home(path, dirs::home_dir().as_deref())
}

/// Formats a path like [`format_cwd`], then shortens its middle with `…` so it
/// fits `max_width` cells while keeping the start and the file name.
pub(super) fn format_path(path: &Path, max_width: usize) -> String {
    truncate_middle(&format_cwd(path), max_width)
}

fn truncate_middle(text: &str, max_width: usize) -> String {
    if usize::from(text.cell_width()) <= max_width {
        return text.to_string();
    }
    let Some(budget) = max_width.checked_sub(1) else {
        return String::new();
    };
    let tail_budget = budget - budget / 2;
    let mut tail = Vec::new();
    let mut tail_width = 0;
    for character in text.chars().rev() {
        let width = usize::from(character.to_string().cell_width());
        if tail_width + width > tail_budget {
            break;
        }
        tail.push(character);
        tail_width += width;
    }
    let mut output = truncate_to_width(text, budget - tail_width);
    output.push('…');
    output.extend(tail.into_iter().rev());
    output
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
}
