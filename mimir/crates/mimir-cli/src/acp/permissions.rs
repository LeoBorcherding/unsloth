use std::{
    collections::HashMap,
    sync::{Arc, Mutex as StdMutex},
};

use agent_client_protocol::schema::v1::{
    PermissionOption, PermissionOptionKind, RequestPermissionOutcome, RequestPermissionRequest,
    SessionId, ToolCallUpdate, ToolCallUpdateFields,
};
use agent_client_protocol::{Client, ConnectionTo};
use async_trait::async_trait;
use cersei_agent::approval::Approver;
use cersei_types::{ApprovalDecision, ApprovalRequest};
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

const ALLOW_ONCE: &str = "mimir.allow.once";
const ALLOW_ALWAYS: &str = "mimir.allow.always";
const REJECT_ONCE: &str = "mimir.reject.once";
const REJECT_ALWAYS: &str = "mimir.reject.always";

/// Per-session permission bridge. Requests are serialized and "always" choices
/// live only as long as the actor.
pub(super) struct AcpApprover {
    session_id: SessionId,
    connection: StdMutex<Option<ConnectionTo<Client>>>,
    cancellation: Arc<StdMutex<CancellationToken>>,
    cache: StdMutex<HashMap<String, bool>>,
    gate: Mutex<()>,
}

impl AcpApprover {
    pub(super) fn new(
        session_id: impl Into<SessionId>,
        cancellation: Arc<StdMutex<CancellationToken>>,
    ) -> Self {
        Self {
            session_id: session_id.into(),
            connection: StdMutex::new(None),
            cancellation,
            cache: StdMutex::new(HashMap::new()),
            gate: Mutex::new(()),
        }
    }

    pub(super) fn set_connection(&self, connection: ConnectionTo<Client>) {
        *self
            .connection
            .lock()
            .expect("ACP connection mutex poisoned") = Some(connection);
    }

    fn cached(&self, tool: &str) -> Option<bool> {
        self.cache
            .lock()
            .expect("ACP permission cache poisoned")
            .get(tool)
            .copied()
    }

    fn remember(&self, tool: String, allow: bool) {
        self.cache
            .lock()
            .expect("ACP permission cache poisoned")
            .insert(tool, allow);
    }
}

#[async_trait]
impl Approver for AcpApprover {
    async fn approve(&self, request: ApprovalRequest) -> ApprovalDecision {
        if let Some(allow) = self.cached(&request.tool_name) {
            return decision(allow, "permission denied by remembered client choice");
        }
        let _serialized = self.gate.lock().await;
        if let Some(allow) = self.cached(&request.tool_name) {
            return decision(allow, "permission denied by remembered client choice");
        }
        let connection = self
            .connection
            .lock()
            .expect("ACP connection mutex poisoned")
            .clone();
        let Some(connection) = connection else {
            return ApprovalDecision::deny("ACP client is unavailable for permission approval");
        };
        let tool_call = permission_tool_call(&request);
        let options = vec![
            PermissionOption::new(ALLOW_ONCE, "Allow once", PermissionOptionKind::AllowOnce),
            PermissionOption::new(
                ALLOW_ALWAYS,
                "Always allow this tool",
                PermissionOptionKind::AllowAlways,
            ),
            PermissionOption::new(REJECT_ONCE, "Reject once", PermissionOptionKind::RejectOnce),
            PermissionOption::new(
                REJECT_ALWAYS,
                "Always reject this tool",
                PermissionOptionKind::RejectAlways,
            ),
        ];
        let cancel = self
            .cancellation
            .lock()
            .expect("ACP cancellation mutex poisoned")
            .clone();
        let response = connection
            .send_request(RequestPermissionRequest::new(
                self.session_id.clone(),
                tool_call,
                options,
            ))
            .block_task();
        let response = tokio::select! {
            biased;
            () = cancel.cancelled() => return ApprovalDecision::deny("prompt cancelled while awaiting permission"),
            response = response => response,
        };
        let Ok(response) = response else {
            return ApprovalDecision::deny("ACP permission request failed closed");
        };
        let RequestPermissionOutcome::Selected(selected) = response.outcome else {
            return ApprovalDecision::deny("ACP permission request was cancelled");
        };
        match selected.option_id.to_string().as_str() {
            ALLOW_ONCE => ApprovalDecision::Allow,
            ALLOW_ALWAYS => {
                self.remember(request.tool_name, true);
                ApprovalDecision::Allow
            }
            REJECT_ONCE => ApprovalDecision::deny("permission rejected by client"),
            REJECT_ALWAYS => {
                self.remember(request.tool_name, false);
                ApprovalDecision::deny("permission rejected and remembered by client")
            }
            _ => ApprovalDecision::deny("client returned an unknown permission option"),
        }
    }
}
fn permission_tool_call(request: &ApprovalRequest) -> ToolCallUpdate {
    ToolCallUpdate::new(
        request.tool_call_id.clone(),
        ToolCallUpdateFields::new()
            .title(format!("Approve {}", request.tool_name))
            .raw_input(super::tools::external_raw_input(&request.tool_input)),
    )
}

fn decision(allow: bool, reason: &str) -> ApprovalDecision {
    if allow {
        ApprovalDecision::Allow
    } else {
        ApprovalDecision::deny(reason)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_permission_ids_cover_once_and_always_choices() {
        let kinds = [ALLOW_ONCE, ALLOW_ALWAYS, REJECT_ONCE, REJECT_ALWAYS];
        assert_eq!(kinds.len(), 4);
        assert_eq!(decision(true, "ignored"), ApprovalDecision::Allow);
        assert!(matches!(
            decision(false, "denied"),
            ApprovalDecision::Deny { .. }
        ));
    }

    #[test]
    fn permission_input_remains_inspectable_without_exporting_secrets() {
        let request = ApprovalRequest {
            session_id: "session".into(),
            tool_call_id: "call".into(),
            tool_name: "shell".into(),
            tool_input: serde_json::json!({
                "command": "echo safe",
                "token": "permission-secret",
                "provider_metadata": {"opaque": "provider-secret"},
            }),
        };

        let update = permission_tool_call(&request);
        assert_eq!(update.fields.title.as_deref(), Some("Approve shell"));
        let raw = update
            .fields
            .raw_input
            .expect("permission input should be inspectable");
        assert_eq!(raw["command"], "echo safe");
        assert_eq!(raw["token"], "[redacted]");
        assert_eq!(raw["provider_metadata"], "[redacted]");
        let serialized = serde_json::to_string(&raw).expect("raw input should serialize");
        assert!(!serialized.contains("permission-secret"));
        assert!(!serialized.contains("provider-secret"));
    }
}
