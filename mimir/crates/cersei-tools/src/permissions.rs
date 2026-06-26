//! Permission policies for tool execution.

use super::{PermissionLevel, PermissionPreview, ToolCategory};
use async_trait::async_trait;
use glob::Pattern;
use serde::{Deserialize, Serialize};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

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
    pub preview: Option<PermissionPreview>,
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
    AllowForSession,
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

/// Session-scoped cache for permission approvals.
#[derive(Clone, Default)]
pub struct PermissionGrantStore {
    grants: Arc<dashmap::DashMap<PermissionGrantKey, ()>>,
}

impl PermissionGrantStore {
    /// Creates an empty grant store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a grant matching the request exactly.
    pub fn grant(&self, request: &PermissionRequest) {
        self.grants
            .insert(PermissionGrantKey::from_request(request), ());
    }

    /// Returns whether an exact grant already exists.
    #[must_use]
    pub fn allows(&self, request: &PermissionRequest) -> bool {
        self.grants
            .contains_key(&PermissionGrantKey::from_request(request))
    }

    /// Removes all grants from this store.
    pub fn clear(&self) {
        self.grants.clear();
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct PermissionGrantKey {
    permission_scope_id: String,
    tool_name: String,
    tool_category: ToolCategory,
    permission_level: PermissionLevel,
    targets: Vec<PermissionTarget>,
}

impl PermissionGrantKey {
    fn from_request(request: &PermissionRequest) -> Self {
        Self {
            permission_scope_id: request.permission_scope_id.clone(),
            tool_name: request.tool_name.clone(),
            tool_category: request.tool_category,
            permission_level: request.permission_level,
            targets: normalized_targets(&request.targets, &request.working_dir),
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

/// Only allow tools with `PermissionLevel::None` or `ReadOnly`.
pub struct AllowReadOnly;

#[async_trait]
impl PermissionPolicy for AllowReadOnly {
    async fn check(&self, request: &PermissionRequest) -> PermissionDecision {
        match request.permission_level {
            PermissionLevel::None | PermissionLevel::ReadOnly => PermissionDecision::Allow,
            _ => PermissionDecision::Deny {
                reason: format!(
                    "Tool '{}' requires {:?} permission (read-only mode)",
                    request.tool_name, request.permission_level
                ),
            },
        }
    }
}

/// Deny all tool invocations.
pub struct DenyAll;

#[async_trait]
impl PermissionPolicy for DenyAll {
    async fn check(&self, request: &PermissionRequest) -> PermissionDecision {
        PermissionDecision::Deny {
            reason: format!("Tool '{}' blocked by DenyAll policy", request.tool_name),
        }
    }
}

/// Rule-based permission policy with pattern matching.
pub struct RuleBased {
    pub rules: Vec<PermissionRule>,
    allow_by_default: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PermissionRule {
    pub tool_name: Option<String>,
    pub tool_category: Option<String>,
    pub path_pattern: Option<String>,
    pub action: PermissionAction,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum PermissionAction {
    Allow,
    Deny,
}

impl RuleBased {
    /// Creates a rule policy that denies when no rule matches.
    #[must_use]
    pub const fn new(rules: Vec<PermissionRule>) -> Self {
        Self {
            rules,
            allow_by_default: false,
        }
    }

    /// Creates a rule policy that allows when no rule matches.
    #[must_use]
    pub const fn allow_by_default(rules: Vec<PermissionRule>) -> Self {
        Self {
            rules,
            allow_by_default: true,
        }
    }
}

#[async_trait]
impl PermissionPolicy for RuleBased {
    async fn check(&self, request: &PermissionRequest) -> PermissionDecision {
        for rule in &self.rules {
            if rule.matches(request) {
                return match rule.action {
                    PermissionAction::Allow => PermissionDecision::Allow,
                    PermissionAction::Deny => PermissionDecision::Deny {
                        reason: format!("Tool '{}' blocked by rule", request.tool_name),
                    },
                };
            }
        }
        if self.allow_by_default {
            PermissionDecision::Allow
        } else {
            PermissionDecision::Deny {
                reason: format!("Tool '{}' did not match any allow rule", request.tool_name),
            }
        }
    }
}

impl PermissionRule {
    fn matches(&self, request: &PermissionRequest) -> bool {
        let name_matches = self
            .tool_name
            .as_ref()
            .is_none_or(|name| name == &request.tool_name || name == "all");
        if !name_matches {
            return false;
        }

        let category_matches = self.tool_category.as_deref().is_none_or(|category| {
            category.eq_ignore_ascii_case("all")
                || category.eq_ignore_ascii_case(tool_category_name(request.tool_category))
        });
        if !category_matches {
            return false;
        }

        self.path_pattern.as_deref().is_none_or(|pattern| {
            let path_targets = request
                .targets
                .iter()
                .filter(|target| matches!(target, PermissionTarget::Path { .. }))
                .collect::<Vec<_>>();

            if path_targets.is_empty() {
                return false;
            }

            match self.action {
                PermissionAction::Allow => path_targets
                    .iter()
                    .all(|target| path_matches(pattern, target, &request.working_dir)),
                PermissionAction::Deny => path_targets
                    .iter()
                    .any(|target| path_matches(pattern, target, &request.working_dir)),
            }
        })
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

fn path_matches(pattern: &str, target: &PermissionTarget, working_dir: &Path) -> bool {
    let PermissionTarget::Path { path, .. } = target else {
        return false;
    };

    let Ok(pattern) = Pattern::new(pattern) else {
        return false;
    };

    candidate_paths(path, working_dir)
        .iter()
        .any(|candidate| pattern.matches(candidate))
}

fn candidate_paths(path: &str, working_dir: &Path) -> Vec<String> {
    let raw = PathBuf::from(path);
    let normalized = normalize_path(&raw, working_dir);
    let mut candidates = vec![normalized.to_string_lossy().replace('\\', "/")];

    let normalized_cwd = normalize_path(working_dir, working_dir);
    if let Ok(relative) = normalized.strip_prefix(&normalized_cwd) {
        candidates.push(relative.to_string_lossy().replace('\\', "/"));
    }

    candidates.sort();
    candidates.dedup();
    candidates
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

/// Interactive permission policy that defers to a callback.
pub struct InteractivePolicy {
    pub handler: Box<dyn Fn(&PermissionRequest) -> PermissionDecision + Send + Sync>,
}

impl InteractivePolicy {
    pub fn new(
        handler: impl Fn(&PermissionRequest) -> PermissionDecision + Send + Sync + 'static,
    ) -> Self {
        Self {
            handler: Box::new(handler),
        }
    }
}

#[async_trait]
impl PermissionPolicy for InteractivePolicy {
    async fn check(&self, request: &PermissionRequest) -> PermissionDecision {
        (self.handler)(request)
    }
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
            tool_name: crate::tool_names::WRITE.into(),
            tool_category: ToolCategory::FileSystem,
            permission_level: PermissionLevel::Write,
            tool_input: serde_json::json!({ "file_path": "src/main.rs" }),
            targets,
            preview: None,
            description: "write file".into(),
        }
    }

    #[tokio::test]
    async fn rule_based_denies_when_no_rule_matches() {
        let policy = RuleBased::new(Vec::new());
        let decision = policy.check(&request_with_targets(Vec::new())).await;
        assert!(matches!(decision, PermissionDecision::Deny { .. }));
    }

    #[tokio::test]
    async fn path_glob_matches_absolute_and_relative_candidates() {
        let abs = std::env::current_dir().unwrap().join("src/main.rs");
        let policy = RuleBased::new(vec![PermissionRule {
            tool_name: Some(crate::tool_names::WRITE.into()),
            tool_category: None,
            path_pattern: Some("src/*.rs".into()),
            action: PermissionAction::Allow,
        }]);

        let decision = policy
            .check(&request_with_targets(vec![PermissionTarget::path(
                abs.display().to_string(),
                PathAccess::Write,
            )]))
            .await;

        assert!(matches!(decision, PermissionDecision::Allow));
    }

    #[tokio::test]
    async fn path_glob_requires_every_path_target_to_match() {
        let policy = RuleBased::new(vec![PermissionRule {
            tool_name: Some(crate::tool_names::WRITE.into()),
            tool_category: None,
            path_pattern: Some("src/**".into()),
            action: PermissionAction::Allow,
        }]);
        let request = request_with_targets(vec![
            PermissionTarget::path("src/lib.rs", PathAccess::Write),
            PermissionTarget::path("outside.txt", PathAccess::Write),
        ]);

        let decision = policy.check(&request).await;

        assert!(matches!(decision, PermissionDecision::Deny { .. }));
    }

    #[tokio::test]
    async fn deny_path_glob_matches_any_path_target() {
        let policy = RuleBased::allow_by_default(vec![PermissionRule {
            tool_name: None,
            tool_category: None,
            path_pattern: Some("secrets/**".into()),
            action: PermissionAction::Deny,
        }]);
        let request = request_with_targets(vec![
            PermissionTarget::path("src/lib.rs", PathAccess::Write),
            PermissionTarget::path("secrets/key.txt", PathAccess::Write),
        ]);

        let decision = policy.check(&request).await;

        assert!(matches!(decision, PermissionDecision::Deny { .. }));
    }

    #[test]
    fn session_grants_are_exact_to_scope_tool_level_and_targets() {
        let store = PermissionGrantStore::new();
        let request = request_with_targets(vec![PermissionTarget::path(
            "src/main.rs",
            PathAccess::Write,
        )]);
        store.grant(&request);
        assert!(store.allows(&request));

        let mut other_scope = request.clone();
        other_scope.permission_scope_id = "scope-2".into();
        assert!(!store.allows(&other_scope));

        let mut other_target = request;
        other_target.targets = vec![PermissionTarget::path("src/lib.rs", PathAccess::Write)];
        assert!(!store.allows(&other_target));
    }

    #[test]
    fn session_grants_canonicalize_target_order_and_paths() {
        let store = PermissionGrantStore::new();
        let mut request = request_with_targets(vec![
            PermissionTarget::Command {
                command: " cargo test ".into(),
            },
            PermissionTarget::Path {
                path: "src/../src/main.rs".into(),
                access: PathAccess::Write,
            },
        ]);
        request.working_dir = std::env::current_dir().unwrap();
        store.grant(&request);

        let mut same_grant = request.clone();
        same_grant.targets = vec![
            PermissionTarget::Path {
                path: request
                    .working_dir
                    .join("src/main.rs")
                    .to_string_lossy()
                    .into_owned(),
                access: PathAccess::Write,
            },
            PermissionTarget::command("cargo test"),
        ];

        assert!(store.allows(&same_grant));
    }

    #[test]
    fn permission_request_normalizes_targets_for_policy_and_grants() {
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
            permission_grants: PermissionGrantStore::new(),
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

        let shell_targets = crate::bash::BashTool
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
