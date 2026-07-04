//! Permission policies for tool execution.

use super::{PermissionLevel, ToolCategory};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::path::{Component, Path, PathBuf};

// ─── Permission policy trait ─────────────────────────────────────────────────

#[async_trait]
pub trait PermissionPolicy: Send + Sync {
    async fn check(&self, request: &PermissionRequest) -> PermissionDecision;
}

#[derive(Debug, Clone)]
pub struct PermissionRequest {
    pub id: String,
    pub session_id: String,
    pub permission_scope_id: String,
    pub working_dir: PathBuf,
    pub tool_name: String,
    pub tool_category: ToolCategory,
    pub permission_level: PermissionLevel,
    pub tool_input: serde_json::Value,
    pub targets: Vec<PermissionTarget>,
    pub description: String,
}

impl PermissionRequest {
    /// Return this request with canonical permission targets.
    #[must_use]
    pub fn with_normalized_targets(mut self) -> Self {
        self.normalize_targets();
        self
    }

    /// Canonicalize target paths and ordering in place.
    pub fn normalize_targets(&mut self) {
        self.targets = normalized_targets(&self.targets, &self.working_dir);
    }
}

#[derive(Debug, Clone)]
pub enum PermissionDecision {
    Allow,
    Deny { reason: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PermissionTarget {
    Tool { name: String },
    Category { category: ToolCategory },
    Path { path: String, access: PathAccess },
    Command { command: String },
    Invocation { description: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PathAccess {
    Read,
    Write,
    Execute,
}

impl PermissionTarget {
    pub fn tool(name: impl Into<String>) -> Self {
        Self::Tool {
            name: name.into().trim().to_string(),
        }
    }

    #[must_use]
    pub const fn category(category: ToolCategory) -> Self {
        Self::Category { category }
    }

    pub fn path(path: impl Into<String>, access: PathAccess) -> Self {
        Self::path_in_workdir(path, access, std::env::current_dir().unwrap_or_default())
    }

    pub fn path_in_workdir(
        path: impl Into<String>,
        access: PathAccess,
        working_dir: impl AsRef<Path>,
    ) -> Self {
        let path = PathBuf::from(path.into());
        let normalized = normalize_path(&path, working_dir.as_ref());
        Self::Path {
            path: normalized.to_string_lossy().replace('\\', "/"),
            access,
        }
    }

    pub fn command(command: impl Into<String>) -> Self {
        Self::Command {
            command: command.into().trim().to_string(),
        }
    }

    fn normalized_for(&self, working_dir: &Path) -> Self {
        match self {
            Self::Tool { name } => Self::tool(name),
            Self::Category { category } => Self::category(*category),
            Self::Path { path, access } => {
                Self::path_in_workdir(path.clone(), *access, working_dir)
            }
            Self::Command { command } => Self::command(command),
            Self::Invocation { description } => Self::invocation(description),
        }
    }

    pub fn invocation(description: impl Into<String>) -> Self {
        Self::Invocation {
            description: description.into().trim().to_string(),
        }
    }
}

fn normalized_targets(targets: &[PermissionTarget], working_dir: &Path) -> Vec<PermissionTarget> {
    let mut targets = targets
        .iter()
        .map(|target| target.normalized_for(working_dir))
        .collect::<Vec<_>>();
    targets.sort_by_key(permission_target_sort_key);
    targets.dedup();
    targets
}

fn permission_target_sort_key(target: &PermissionTarget) -> (u8, String, u8) {
    match target {
        PermissionTarget::Tool { name } => (0, name.clone(), 0),
        PermissionTarget::Category { category } => {
            (1, tool_category_name(*category).to_string(), 0)
        }
        PermissionTarget::Path { path, access } => (2, path.clone(), path_access_sort_key(*access)),
        PermissionTarget::Command { command } => (3, command.clone(), 0),
        PermissionTarget::Invocation { description } => (4, description.clone(), 0),
    }
}

const fn path_access_sort_key(access: PathAccess) -> u8 {
    match access {
        PathAccess::Read => 0,
        PathAccess::Write => 1,
        PathAccess::Execute => 2,
    }
}

// ─── Built-in policies ──────────────────────────────────────────────────────

/// Allow all tool invocations. Suitable for CI/headless/trusted environments.
pub struct AllowAll;

#[async_trait]
impl PermissionPolicy for AllowAll {
    async fn check(&self, _request: &PermissionRequest) -> PermissionDecision {
        PermissionDecision::Allow
    }
}

fn tool_category_name(category: ToolCategory) -> &'static str {
    match category {
        ToolCategory::FileSystem => "filesystem",
        ToolCategory::Shell => "shell",
        ToolCategory::Web => "web",
        ToolCategory::Memory => "memory",
        ToolCategory::Orchestration => "orchestration",
        ToolCategory::Mcp => "mcp",
        ToolCategory::Custom => "custom",
    }
}

/// Resolves a path exactly like permission targets do.
#[must_use]
pub fn resolve_path(path: impl AsRef<Path>, working_dir: impl AsRef<Path>) -> PathBuf {
    normalize_path(path.as_ref(), working_dir.as_ref())
}

fn normalize_path(path: &Path, working_dir: &Path) -> PathBuf {
    let mut normalized = if path.is_absolute() {
        PathBuf::new()
    } else {
        working_dir.to_path_buf()
    };

    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            Component::RootDir | Component::Prefix(_) => normalized.push(component.as_os_str()),
            Component::Normal(part) => normalized.push(part),
        }
    }

    normalized
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Extensions, Tool, ToolContext};
    use std::sync::Arc;

    fn request_with_targets(targets: Vec<PermissionTarget>) -> PermissionRequest {
        PermissionRequest {
            id: "call-1".into(),
            session_id: "session-1".into(),
            permission_scope_id: "scope-1".into(),
            working_dir: std::env::current_dir().unwrap_or_default(),
            tool_name: crate::tool_names::CREATE.into(),
            tool_category: ToolCategory::FileSystem,
            permission_level: PermissionLevel::Write,
            tool_input: serde_json::json!({ "file_path": "src/main.rs" }),
            targets,
            description: "write file".into(),
        }
    }

    #[test]
    fn permission_request_normalizes_targets_for_policy() {
        let mut request = request_with_targets(vec![
            PermissionTarget::Command {
                command: " cargo test ".into(),
            },
            PermissionTarget::Path {
                path: "src/../src/main.rs".into(),
                access: PathAccess::Write,
            },
            PermissionTarget::command("cargo test"),
        ]);
        request.working_dir = std::env::current_dir().unwrap();

        request.normalize_targets();

        assert_eq!(
            request.targets,
            vec![
                PermissionTarget::Path {
                    path: request
                        .working_dir
                        .join("src/main.rs")
                        .to_string_lossy()
                        .replace('\\', "/"),
                    access: PathAccess::Write,
                },
                PermissionTarget::command("cargo test"),
            ]
        );
    }

    #[test]
    fn builtin_tools_report_permission_targets() {
        let ctx = ToolContext {
            working_dir: std::env::current_dir().unwrap(),
            session_id: "session-1".into(),
            permission_scope_id: "scope-1".into(),
            cancel_token: tokio_util::sync::CancellationToken::new(),
            permissions: Arc::new(AllowAll),
            task_store: crate::tasks::TaskStore::new(),
            tool_runtime: crate::ToolRuntimeState::new(),
            mcp_manager: None,
            extensions: Extensions::default(),
        };

        let read_targets = crate::file_read::ReadFileTool
            .permission_targets(&serde_json::json!({ "paths": ["src/lib.rs"] }), &ctx);
        assert!(matches!(
            read_targets.as_slice(),
            [PermissionTarget::Path {
                access: PathAccess::Read,
                ..
            }]
        ));

        let shell_targets = crate::shell::ShellTool
            .permission_targets(&serde_json::json!({ "command": "cargo test" }), &ctx);
        assert!(matches!(
            shell_targets.as_slice(),
            [PermissionTarget::Command { command }] if command == "cargo test"
        ));

        let worktree_targets = crate::worktree::EnterWorktreeTool
            .permission_targets(&serde_json::json!({ "branch": "topic" }), &ctx);
        assert!(matches!(
            worktree_targets.as_slice(),
            [PermissionTarget::Path {
                access: PathAccess::Write,
                ..
            }]
        ));
    }
}
