use std::collections::VecDeque;
use std::fmt;

use cersei::tools::permissions::{
    PathAccess, PermissionDecision, PermissionRequest, PermissionTarget,
};
use cersei::tools::{PermissionLevel, ToolCategory};
use tokio::sync::oneshot;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum PermissionApprovalAction {
    #[default]
    AllowOnce,
    AllowForSession,
    Deny,
}

impl PermissionApprovalAction {
    pub(crate) const fn actions() -> [Self; 3] {
        [Self::AllowOnce, Self::AllowForSession, Self::Deny]
    }

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::AllowOnce => "Allow once",
            Self::AllowForSession => "Allow session",
            Self::Deny => "Deny",
        }
    }
}

pub struct PendingPermissionRequest {
    request: PermissionRequest,
    respond_to: Option<oneshot::Sender<PermissionDecision>>,
}

impl fmt::Debug for PendingPermissionRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PendingPermissionRequest")
            .field("request", &self.request)
            .field("respond_to", &self.respond_to.as_ref().map(|_| "<open>"))
            .finish()
    }
}

impl PendingPermissionRequest {
    fn new(request: PermissionRequest, respond_to: oneshot::Sender<PermissionDecision>) -> Self {
        Self {
            request,
            respond_to: Some(respond_to),
        }
    }

    pub fn request(&self) -> &PermissionRequest {
        &self.request
    }

    pub fn title(&self) -> &'static str {
        approval_title(&self.request)
    }

    pub fn detail_lines(&self) -> Vec<String> {
        approval_detail_lines(&self.request)
    }

    fn respond(mut self, decision: PermissionDecision) {
        let Some(respond_to) = self.respond_to.take() else {
            return;
        };
        let _ = respond_to.send(decision);
    }
}

#[derive(Debug, Default)]
pub struct PermissionState {
    pending: VecDeque<PendingPermissionRequest>,
    selected_action: PermissionApprovalAction,
}

impl PermissionState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn enqueue(
        &mut self,
        request: PermissionRequest,
        respond_to: oneshot::Sender<PermissionDecision>,
    ) {
        let was_empty = self.pending.is_empty();
        self.pending
            .push_back(PendingPermissionRequest::new(request, respond_to));
        if was_empty {
            self.selected_action = PermissionApprovalAction::default();
        }
    }

    pub fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    pub fn current(&self) -> Option<&PendingPermissionRequest> {
        self.pending.front()
    }

    pub fn pending_requests(&self) -> impl Iterator<Item = &PendingPermissionRequest> {
        self.pending.iter()
    }

    pub(crate) const fn selected_action(&self) -> PermissionApprovalAction {
        self.selected_action
    }

    pub fn select_next(&mut self) {
        self.selected_action = next_action(self.selected_action);
    }

    pub fn select_previous(&mut self) {
        self.selected_action = previous_action(self.selected_action);
    }

    pub fn resolve_selected(&mut self) -> bool {
        self.resolve(self.selected_action)
    }

    pub(crate) fn resolve(&mut self, action: PermissionApprovalAction) -> bool {
        let Some(pending) = self.pending.pop_front() else {
            return false;
        };

        pending.respond(decision_for_action(action));
        self.selected_action = PermissionApprovalAction::default();
        true
    }

    pub fn deny_all(&mut self, reason: impl Into<String>) -> usize {
        let reason = reason.into();
        let mut denied = 0usize;
        while let Some(pending) = self.pending.pop_front() {
            pending.respond(PermissionDecision::Deny {
                reason: reason.clone(),
            });
            denied = denied.saturating_add(1);
        }
        self.selected_action = PermissionApprovalAction::default();
        denied
    }
}

const fn next_action(action: PermissionApprovalAction) -> PermissionApprovalAction {
    match action {
        PermissionApprovalAction::AllowOnce => PermissionApprovalAction::AllowForSession,
        PermissionApprovalAction::AllowForSession => PermissionApprovalAction::Deny,
        PermissionApprovalAction::Deny => PermissionApprovalAction::AllowOnce,
    }
}

const fn previous_action(action: PermissionApprovalAction) -> PermissionApprovalAction {
    match action {
        PermissionApprovalAction::AllowOnce => PermissionApprovalAction::Deny,
        PermissionApprovalAction::AllowForSession => PermissionApprovalAction::AllowOnce,
        PermissionApprovalAction::Deny => PermissionApprovalAction::AllowForSession,
    }
}

fn decision_for_action(action: PermissionApprovalAction) -> PermissionDecision {
    match action {
        PermissionApprovalAction::AllowOnce => PermissionDecision::Allow,
        PermissionApprovalAction::AllowForSession => PermissionDecision::AllowForSession,
        PermissionApprovalAction::Deny => PermissionDecision::Deny {
            reason: "Denied by user".to_string(),
        },
    }
}

fn approval_title(request: &PermissionRequest) -> &'static str {
    let summary = PermissionTargetSummary::from_request(request);
    match request.tool_category {
        ToolCategory::Mcp => "Allow running MCP?",
        ToolCategory::Shell => "Allow running this command?",
        ToolCategory::FileSystem if summary.write_paths == 1 => "Allow changes in this file?",
        ToolCategory::FileSystem if summary.write_paths > 1 => "Allow changes in these files?",
        ToolCategory::FileSystem if summary.read_paths > 0 => "Allow viewing files?",
        ToolCategory::Web => "Allow web access?",
        ToolCategory::Memory => "Allow updating memory?",
        ToolCategory::Orchestration => "Allow coordinating agents?",
        ToolCategory::Custom | ToolCategory::FileSystem => match request.permission_level {
            PermissionLevel::None | PermissionLevel::ReadOnly => "Allow reading?",
            PermissionLevel::Write => "Allow editing?",
            PermissionLevel::Execute => "Allow running?",
            PermissionLevel::Dangerous => "Allow dangerous action?",
            PermissionLevel::Forbidden => "Allow forbidden action?",
        },
    }
}

fn approval_detail_lines(request: &PermissionRequest) -> Vec<String> {
    let mut lines = Vec::new();
    lines.push(format!("Tool: {}", request.tool_name));
    if let Some(command) = first_command(request) {
        lines.push(format!("Command: {command}"));
    }
    let paths = target_paths(request);
    match paths.as_slice() {
        [] => {}
        [(path, access)] => lines.push(format!("{}: {path}", path_access_label(*access))),
        _ => lines.push(format!("Targets: {} paths", paths.len())),
    }
    lines.push(format!("Permission: {:?}", request.permission_level));
    lines
}

fn first_command(request: &PermissionRequest) -> Option<&str> {
    request.targets.iter().find_map(|target| match target {
        PermissionTarget::Command { command } if !command.is_empty() => Some(command.as_str()),
        _ => None,
    })
}

fn target_paths(request: &PermissionRequest) -> Vec<(&str, PathAccess)> {
    request
        .targets
        .iter()
        .filter_map(|target| match target {
            PermissionTarget::Path { path, access } => Some((path.as_str(), *access)),
            _ => None,
        })
        .collect()
}

const fn path_access_label(access: PathAccess) -> &'static str {
    match access {
        PathAccess::Read | PathAccess::Write => "Path",
        PathAccess::Execute => "Executable",
    }
}

#[derive(Debug, Default)]
struct PermissionTargetSummary {
    read_paths: usize,
    write_paths: usize,
}

impl PermissionTargetSummary {
    fn from_request(request: &PermissionRequest) -> Self {
        let mut summary = Self::default();
        for target in &request.targets {
            let PermissionTarget::Path { access, .. } = target else {
                continue;
            };
            match access {
                PathAccess::Read => summary.read_paths = summary.read_paths.saturating_add(1),
                PathAccess::Write => summary.write_paths = summary.write_paths.saturating_add(1),
                PathAccess::Execute => {}
            }
        }
        summary
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(
        tool_category: ToolCategory,
        permission_level: PermissionLevel,
        targets: Vec<PermissionTarget>,
    ) -> PermissionRequest {
        PermissionRequest {
            id: "call-1".to_string(),
            session_id: "session-1".to_string(),
            permission_scope_id: "scope-1".to_string(),
            working_dir: std::env::current_dir().unwrap_or_default(),
            tool_name: "Edit".to_string(),
            tool_category,
            permission_level,
            tool_input: serde_json::json!({ "file_path": "sample.txt" }),
            targets,
            description: "edit file".to_string(),
        }
    }

    #[test]
    fn file_write_request_uses_user_impact_title() {
        let request = request(
            ToolCategory::FileSystem,
            PermissionLevel::Write,
            vec![PermissionTarget::path("sample.txt", PathAccess::Write)],
        );

        assert_eq!(approval_title(&request), "Allow changes in this file?");
    }

    #[test]
    fn shell_request_uses_command_title() {
        let request = request(
            ToolCategory::Shell,
            PermissionLevel::Execute,
            vec![PermissionTarget::command("cargo test")],
        );

        assert_eq!(approval_title(&request), "Allow running this command?");
    }

    #[tokio::test]
    async fn resolving_request_sends_selected_decision() {
        let request = request(ToolCategory::Shell, PermissionLevel::Execute, Vec::new());
        let (sender, receiver) = oneshot::channel();
        let mut permissions = PermissionState::new();
        permissions.enqueue(request, sender);
        permissions.select_next();

        assert!(permissions.resolve_selected());
        assert!(matches!(
            receiver.await.unwrap(),
            PermissionDecision::AllowForSession
        ));
        assert!(!permissions.has_pending());
    }

    #[test]
    fn enqueue_preserves_selection_for_current_request() {
        let first_request = request(ToolCategory::Shell, PermissionLevel::Execute, Vec::new());
        let second_request = request(ToolCategory::FileSystem, PermissionLevel::Write, Vec::new());
        let (first_sender, _first_receiver) = oneshot::channel();
        let (second_sender, _second_receiver) = oneshot::channel();
        let mut permissions = PermissionState::new();

        permissions.enqueue(first_request, first_sender);
        permissions.select_next();
        permissions.enqueue(second_request, second_sender);

        assert_eq!(
            permissions.selected_action(),
            PermissionApprovalAction::AllowForSession
        );
    }
}
