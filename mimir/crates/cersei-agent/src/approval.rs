//! Async host approval port for mutating parent tool calls.

use async_trait::async_trait;
use cersei_tools::InvocationDeadline;
use cersei_types::{ApprovalDecision, ApprovalRequest};
use tokio_util::sync::CancellationToken;

/// Concurrent async approval port implemented by the embedding host.
#[async_trait]
pub trait Approver: Send + Sync {
    async fn approve(&self, request: ApprovalRequest) -> ApprovalDecision;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ApprovalOutcome {
    Allowed,
    Denied(String),
    Cancelled,
    Deadline,
}

pub(crate) async fn request_approval(
    approver: Option<&dyn Approver>,
    request: ApprovalRequest,
    deadline: Option<InvocationDeadline>,
    cancel: &CancellationToken,
) -> ApprovalOutcome {
    let Some(approver) = approver else {
        return ApprovalOutcome::Allowed;
    };

    tokio::select! {
        biased;
        () = cancel.cancelled() => ApprovalOutcome::Cancelled,
        () = wait_for_deadline(deadline) => ApprovalOutcome::Deadline,
        decision = approver.approve(request) => match decision {
            ApprovalDecision::Allow => ApprovalOutcome::Allowed,
            ApprovalDecision::Deny { reason } => ApprovalOutcome::Denied(reason),
        },
    }
}

async fn wait_for_deadline(deadline: Option<InvocationDeadline>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline.instant()).await,
        None => std::future::pending().await,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    struct StaticApprover {
        calls: AtomicUsize,
        decision: ApprovalDecision,
    }

    #[async_trait]
    impl Approver for StaticApprover {
        async fn approve(&self, _request: ApprovalRequest) -> ApprovalDecision {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.decision.clone()
        }
    }

    fn request() -> ApprovalRequest {
        ApprovalRequest {
            session_id: "session".to_string(),
            tool_call_id: "call".to_string(),
            tool_name: "write".to_string(),
            tool_input: serde_json::json!({"value": "final"}),
        }
    }

    #[tokio::test]
    async fn allow_and_deny_are_forwarded() {
        let cancel = CancellationToken::new();
        let allow = StaticApprover {
            calls: AtomicUsize::new(0),
            decision: ApprovalDecision::Allow,
        };
        let deny = StaticApprover {
            calls: AtomicUsize::new(0),
            decision: ApprovalDecision::deny("not now"),
        };

        assert_eq!(
            request_approval(Some(&allow), request(), None, &cancel).await,
            ApprovalOutcome::Allowed
        );
        assert_eq!(
            request_approval(Some(&deny), request(), None, &cancel).await,
            ApprovalOutcome::Denied("not now".to_string())
        );
    }

    #[tokio::test]
    async fn cancellation_wins_over_a_ready_allow() {
        let cancel = CancellationToken::new();
        cancel.cancel();
        let approver = StaticApprover {
            calls: AtomicUsize::new(0),
            decision: ApprovalDecision::Allow,
        };

        assert_eq!(
            request_approval(Some(&approver), request(), None, &cancel).await,
            ApprovalOutcome::Cancelled
        );
        assert_eq!(approver.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn deadline_wins_over_a_ready_allow() {
        let cancel = CancellationToken::new();
        let approver = StaticApprover {
            calls: AtomicUsize::new(0),
            decision: ApprovalDecision::Allow,
        };
        let deadline = InvocationDeadline::new(tokio::time::Instant::now());

        assert_eq!(
            request_approval(Some(&approver), request(), Some(deadline), &cancel).await,
            ApprovalOutcome::Deadline
        );
        assert_eq!(approver.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn absent_approver_is_brave_by_default() {
        let cancel = CancellationToken::new();
        assert_eq!(
            request_approval(None, request(), None, &cancel).await,
            ApprovalOutcome::Allowed
        );
    }
}
