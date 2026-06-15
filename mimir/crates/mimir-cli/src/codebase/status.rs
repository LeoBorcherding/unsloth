use std::fmt::{Display, Formatter};
use std::path::PathBuf;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodebaseSettings {
    pub enabled: bool,
    pub auto_index: bool,
}

impl Default for CodebaseSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            auto_index: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SidecarState {
    Disabled,
    StartsWithModel,
    Missing,
    Available,
    Connected,
    Error,
}

impl Display for SidecarState {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        let value = match self {
            Self::Disabled => "disabled",
            Self::StartsWithModel => "starts with model",
            Self::Missing => "missing",
            Self::Available => "available",
            Self::Connected => "connected",
            Self::Error => "error",
        };
        formatter.write_str(value)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexState {
    NotChecked,
    NotGitRepo,
    AutoIndexOff,
    Indexing,
    Ready,
    Error,
}

impl Display for IndexState {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        let value = match self {
            Self::NotChecked => "not checked",
            Self::NotGitRepo => "not a git repo",
            Self::AutoIndexOff => "auto-index off",
            Self::Indexing => "indexing",
            Self::Ready => "ready",
            Self::Error => "error",
        };
        formatter.write_str(value)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodebaseStatus {
    pub sidecar: SidecarState,
    pub index: IndexState,
    pub project: Option<String>,
    pub repo_root: Option<PathBuf>,
    pub error: Option<String>,
}

impl CodebaseStatus {
    pub fn disabled() -> Self {
        Self {
            sidecar: SidecarState::Disabled,
            index: IndexState::NotChecked,
            project: None,
            repo_root: None,
            error: None,
        }
    }

    pub fn enabled() -> Self {
        Self {
            sidecar: SidecarState::StartsWithModel,
            index: IndexState::NotChecked,
            project: None,
            repo_root: None,
            error: None,
        }
    }

    pub fn has_error(&self) -> bool {
        self.error.is_some()
    }
}

impl Default for CodebaseStatus {
    fn default() -> Self {
        Self::disabled()
    }
}
