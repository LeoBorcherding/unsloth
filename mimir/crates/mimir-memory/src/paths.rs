//! Session path and identifier helpers.

use std::path::{Component, Path, PathBuf};

use mimir_types::{MimirError, Result};

const WIN32_RESERVED_BASENAMES: &[&str] = &[
    "CON", "PRN", "AUX", "NUL", "CLOCK$", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7",
    "COM8", "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
];

/// Validates that a session id is one safe normal path component.
///
/// # Errors
///
/// Returns a configuration error for empty, special, prefixed, or separated ids.
pub fn validate_session_id(id: &str) -> Result<()> {
    let mut components = Path::new(id).components();
    let is_single_normal = matches!(components.next(), Some(Component::Normal(component)) if component == id)
        && components.next().is_none();
    let uses_safe_characters = id
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.'));
    let win32_basename = id.split('.').next().unwrap_or(id).to_ascii_uppercase();
    let is_win32_reserved = WIN32_RESERVED_BASENAMES.contains(&win32_basename.as_str());
    if !id.is_empty()
        && id != "."
        && id != ".."
        && !id.ends_with([' ', '.'])
        && !id.contains(['/', '\\', ':'])
        && !id.chars().any(char::is_control)
        && !is_win32_reserved
        && is_single_normal
        && uses_safe_characters
    {
        return Ok(());
    }

    Err(MimirError::Config(format!("Invalid session id '{id}'")))
}

/// Returns whether a session id is one safe normal path component.
#[must_use]
pub fn is_valid_session_id(id: &str) -> bool {
    validate_session_id(id).is_ok()
}

/// Creates a timestamped session identifier.
///
/// The identifier is suitable for use as a `.jsonl` file stem.
#[must_use]
pub fn new_session_id() -> String {
    format!(
        "{}_{}",
        chrono::Utc::now().format("%Y-%m-%dT%H-%M-%S-%3fZ"),
        uuid::Uuid::new_v4()
    )
}

/// Converts a working directory into a session folder name.
///
/// The returned value is wrapped with double hyphens to match agent session
/// directory conventions.
#[must_use]
pub fn sanitize_session_cwd(cwd: &Path) -> String {
    let raw = cwd.to_string_lossy();
    let body = raw
        .trim_matches(|ch| ch == '/' || ch == '\\')
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '.' || ch == '_' {
                ch
            } else {
                '-'
            }
        })
        .collect::<String>()
        .trim_matches('-')
        .to_string();

    if body.is_empty() {
        "--root--".to_string()
    } else {
        format!("--{body}--")
    }
}

/// The one folder identity used for session storage, headers, listings and
/// lookups from every frontend: the canonical path, without a Windows verbatim
/// prefix. A folder that no longer exists keeps its absolute path so sessions
/// saved there stay listable.
#[must_use]
pub fn session_cwd(cwd: &Path) -> PathBuf {
    let absolute = std::path::absolute(cwd).unwrap_or_else(|_| cwd.to_path_buf());
    std::fs::canonicalize(&absolute).map_or(absolute, without_verbatim_prefix)
}

/// `canonicalize` returns `\\?\C:\...` on Windows while the process working
/// directory is `C:\...`; both must name the same session folder.
#[cfg(windows)]
fn without_verbatim_prefix(path: PathBuf) -> PathBuf {
    use std::path::{Component, Prefix};
    let mut components = path.components();
    let prefix = match components.next() {
        Some(Component::Prefix(prefix)) => match prefix.kind() {
            Prefix::VerbatimDisk(drive) => format!("{}:", char::from(drive)),
            Prefix::VerbatimUNC(server, share) => format!(
                r"\\{}\{}",
                server.to_string_lossy(),
                share.to_string_lossy()
            ),
            _ => return path,
        },
        _ => return path,
    };
    let mut plain = PathBuf::from(prefix);
    plain.extend(components);
    plain
}

#[cfg(not(windows))]
fn without_verbatim_prefix(path: PathBuf) -> PathBuf {
    path
}

/// Relocates the agent directory, including its sessions, when set.
pub const AGENT_DIR_ENV: &str = "MIMIR_CODING_AGENT_DIR";

/// Returns the agent directory: `MIMIR_CODING_AGENT_DIR`, else `~/.mimir/agent`.
#[must_use]
pub fn agent_dir() -> PathBuf {
    resolve_existing_ancestors(agent_dir_from(std::env::var_os(AGENT_DIR_ENV), home_dir))
}

/// Resolves links among the configured directory's existing ancestors (macOS
/// `/var`, a linked home) once, so contained access below it never follows one.
fn resolve_existing_ancestors(path: PathBuf) -> PathBuf {
    if cfg!(windows) {
        return path;
    }
    let mut existing = path.as_path();
    let mut missing = Vec::new();
    loop {
        if let Ok(resolved) = std::fs::canonicalize(existing) {
            return missing
                .iter()
                .rev()
                .fold(resolved, |dir, name| dir.join(name));
        }
        match (existing.parent(), existing.file_name()) {
            (Some(parent), Some(name)) => {
                missing.push(name.to_os_string());
                existing = parent;
            }
            _ => return path,
        }
    }
}

fn agent_dir_from(
    configured: Option<std::ffi::OsString>,
    home: impl FnOnce() -> PathBuf,
) -> PathBuf {
    configured.map_or_else(|| home().join(".mimir").join("agent"), PathBuf::from)
}

/// Returns the root directory for Mimir agent session folders.
#[must_use]
pub fn sessions_root() -> PathBuf {
    agent_dir().join("sessions")
}

/// Returns the session directory for a working directory.
#[must_use]
pub fn session_dir_for_cwd(cwd: &Path) -> PathBuf {
    sessions_root().join(sanitize_session_cwd(cwd))
}

fn home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("USERPROFILE").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."))
}
#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn a_linked_checkout_shares_its_targets_session_folder() {
        let temp = tempfile::tempdir().unwrap();
        let real = temp.path().join("real");
        std::fs::create_dir(&real).unwrap();
        let link = temp.path().join("link");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let canonical = std::fs::canonicalize(&real).unwrap();
        assert_eq!(session_cwd(&link), canonical);
        assert_eq!(session_cwd(&real.join(".")), canonical);
        assert_eq!(
            sanitize_session_cwd(&session_cwd(&link)),
            sanitize_session_cwd(&canonical)
        );
        let removed = canonical.join("removed");
        assert_eq!(
            session_cwd(&removed),
            removed,
            "a removed folder keeps its absolute path"
        );
    }

    #[cfg(windows)]
    #[test]
    fn a_verbatim_canonical_path_names_the_plain_folder() {
        let temp = tempfile::tempdir().unwrap();
        let plain = session_cwd(temp.path());
        assert!(
            !plain.to_string_lossy().starts_with(r"\\?\"),
            "{}",
            plain.display()
        );
        assert_eq!(
            without_verbatim_prefix(PathBuf::from(r"\\?\C:\Users\dev\repo")),
            PathBuf::from(r"C:\Users\dev\repo")
        );
        assert_eq!(
            without_verbatim_prefix(PathBuf::from(r"\\?\UNC\server\share\repo")),
            PathBuf::from(r"\\server\share\repo")
        );
        assert_eq!(
            sanitize_session_cwd(&without_verbatim_prefix(PathBuf::from(
                r"\\?\C:\Users\dev\repo"
            ))),
            sanitize_session_cwd(Path::new(r"C:\Users\dev\repo"))
        );
    }

    #[test]
    fn agent_dir_and_sessions_follow_the_configured_agent_dir() {
        let home = || PathBuf::from("/home/user");
        assert_eq!(
            agent_dir_from(None, home),
            PathBuf::from("/home/user/.mimir/agent")
        );
        assert_eq!(
            agent_dir_from(Some("/srv/mimir-test/agent".into()), home),
            PathBuf::from("/srv/mimir-test/agent")
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_linked_ancestor_of_the_agent_dir_is_resolved_for_contained_access() {
        let temp = tempfile::tempdir().unwrap();
        let real = temp.path().join("real");
        std::fs::create_dir(&real).unwrap();
        std::os::unix::fs::symlink(&real, temp.path().join("link")).unwrap();

        let resolved = resolve_existing_ancestors(temp.path().join("link/agent/sessions"));
        assert_eq!(
            resolved,
            std::fs::canonicalize(&real).unwrap().join("agent/sessions")
        );
        assert!(
            crate::contained_fs::ContainedDir::open(&resolved, true)
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn session_id_requires_one_safe_normal_component() {
        for valid in ["session-a", "session_a", "session.a", "a..b", "7"] {
            assert!(validate_session_id(valid).is_ok(), "{valid}");
        }
        for invalid in [
            "",
            ".",
            "..",
            " session",
            "session ",
            "session.",
            "a/b",
            "a\\b",
            "/absolute",
            "C:\\absolute",
            "C:relative",
            "./session",
            "session/..",
            "session:stream",
            "session\0control",
            "CON",
            "con",
            "Con.txt",
            "PRN.jsonl",
            "aux.data.more",
            "NUL",
            "CLOCK$",
            "COM1",
            "com9.log",
            "LPT1",
            "lpt9.txt",
        ] {
            assert!(validate_session_id(invalid).is_err(), "{invalid}");
            assert!(!is_valid_session_id(invalid), "{invalid}");
        }
    }
}
