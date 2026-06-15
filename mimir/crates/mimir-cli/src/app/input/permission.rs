use crate::state::PermissionApprovalAction;

use super::super::App;
use super::super::ui_action::PermissionInputAction;

impl App {
    pub(super) fn handle_permission_request_action(&mut self, action: PermissionInputAction) {
        self.disarm_quit();
        match action {
            PermissionInputAction::Activate => self.state.approve_selected_permission(),
            PermissionInputAction::AllowOnce => self
                .state
                .approve_permission_action(PermissionApprovalAction::AllowOnce),
            PermissionInputAction::AllowForSession => self
                .state
                .approve_permission_action(PermissionApprovalAction::AllowForSession),
            PermissionInputAction::Deny => self
                .state
                .approve_permission_action(PermissionApprovalAction::Deny),
            PermissionInputAction::Next => {
                self.state.permissions.select_next();
                self.state.request_redraw();
            }
            PermissionInputAction::Previous => {
                self.state.permissions.select_previous();
                self.state.request_redraw();
            }
        }
    }
}
