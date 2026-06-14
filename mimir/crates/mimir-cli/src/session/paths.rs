use std::path::PathBuf;

use crate::codebase::CodebaseSettings;
use crate::observability::AgentTraceSettings;

/// Session storage settings for a Mimir launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionConfig {
    pub id: String,
    pub dir: PathBuf,
    pub cwd: PathBuf,
    pub codebase: CodebaseSettings,
    pub trace: AgentTraceSettings,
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
        let dir = cersei::memory::session_dir_for_cwd(&cwd);
        Self {
            id: id.into(),
            dir,
            cwd,
            codebase: CodebaseSettings::default(),
            trace: AgentTraceSettings::from_env(),
        }
    }

    /// Returns the full JSONL path for this session.
    pub fn file_path(&self) -> PathBuf {
        self.dir.join(format!("{}.jsonl", self.id))
    }

    /// Returns the JSONL diagnostics path for this session when tracing is enabled.
    pub fn trace_path(&self) -> PathBuf {
        self.trace
            .dir
            .as_deref()
            .unwrap_or(&self.dir)
            .join(format!("{}.trace.jsonl", self.id))
    }
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn config_uses_cwd_folder_under_mimir_root() {
        let config = SessionConfig::with_id(Path::new("/home/alice/code/unsloth"), "session-a");

        assert_eq!(config.id, "session-a");
        assert_eq!(config.codebase, CodebaseSettings::default());
        assert!(config.dir.ends_with(Path::new(
            ".mimir/agent/sessions/--home-alice-code-unsloth--"
        )));
        assert!(config.file_path().ends_with(Path::new(
            ".mimir/agent/sessions/--home-alice-code-unsloth--/session-a.jsonl"
        )));
        assert!(config.trace_path().ends_with(Path::new(
            ".mimir/agent/sessions/--home-alice-code-unsloth--/session-a.trace.jsonl"
        )));
    }

    #[test]
    fn trace_path_uses_explicit_trace_dir() {
        let mut config = SessionConfig::with_id(Path::new("/home/alice/code/unsloth"), "session-a");
        config.trace.dir = Some(PathBuf::from("/tmp/mimir-traces"));

        assert_eq!(
            config.trace_path(),
            PathBuf::from("/tmp/mimir-traces/session-a.trace.jsonl")
        );
    }
}
