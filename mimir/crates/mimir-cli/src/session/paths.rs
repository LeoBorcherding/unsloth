use std::path::PathBuf;

/// Session storage settings for a Mimir launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionConfig {
    pub id: String,
    pub dir: PathBuf,
    pub cwd: PathBuf,
}

impl SessionConfig {
    /// Creates a fresh session for the current working directory.
    pub fn new() -> Self {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        Self::for_cwd(cwd)
    }

    /// Creates a fresh session for `cwd`.
    pub fn for_cwd(cwd: impl Into<PathBuf>) -> Self {
        Self::with_id(cwd, cersei::memory::new_session_id())
    }

    /// Creates a session config for `cwd` with a fixed id.
    pub fn with_id(cwd: impl Into<PathBuf>, id: impl Into<String>) -> Self {
        let cwd = cwd.into();
        let dir = sessions_root().join(cersei::memory::sanitize_session_cwd(&cwd));
        Self {
            id: id.into(),
            dir,
            cwd,
        }
    }

    /// Returns the full JSONL path for this session.
    pub fn file_path(&self) -> PathBuf {
        self.dir.join(format!("{}.jsonl", self.id))
    }
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self::new()
    }
}

fn sessions_root() -> PathBuf {
    home_dir().join(".mimir").join("agent").join("sessions")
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
    use std::path::Path;

    #[test]
    fn config_uses_cwd_folder_under_mimir_root() {
        let config = SessionConfig::with_id(Path::new("/home/alice/code/unsloth"), "session-a");

        assert_eq!(config.id, "session-a");
        assert!(config.dir.ends_with(Path::new(
            ".mimir/agent/sessions/--home-alice-code-unsloth--"
        )));
        assert!(config.file_path().ends_with(Path::new(
            ".mimir/agent/sessions/--home-alice-code-unsloth--/session-a.jsonl"
        )));
    }
}
