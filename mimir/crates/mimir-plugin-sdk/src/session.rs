//! Small helpers over Session Control for the callback's current session.
//!
//! They call the same `raw::session_control` functions an author could call
//! directly; nothing is cached, and every call still requires the capability.

use crate::{
    CallContext,
    raw::session_control::{self as sessions, Event, EventDetail, Notice, Session, SessionStatus},
};

/// The exact live session associated with this call, without owning it.
///
/// # Errors
/// Returns an error when the call has no associated session, or while the
/// session is still opening or already retiring.
pub fn current(context: &CallContext) -> Result<Session, String> {
    sessions::current(context)?.ok_or_else(|| "this call has no associated session".to_string())
}

/// A notice that waits for the session's next model boundary.
#[must_use]
pub fn notice(key: impl Into<String>, title: impl Into<String>, body: impl Into<String>) -> Notice {
    Notice {
        key: key.into(),
        title: title.into(),
        body: body.into(),
        wake: false,
    }
}

/// A notice that also ends a `wait_for_updates` call or starts a delivery run
/// in an idle session.
#[must_use]
pub fn wake_notice(
    key: impl Into<String>,
    title: impl Into<String>,
    body: impl Into<String>,
) -> Notice {
    Notice {
        wake: true,
        ..notice(key, title, body)
    }
}

/// Queues `notice` from this plugin for the current session's model.
///
/// # Errors
/// Returns an error when there is no current session or the notice exceeds
/// the host limits.
pub fn notify(context: &CallContext, notice: &Notice) -> Result<(), String> {
    current(context)?.notify(notice)
}

/// The current session's info, configuration, and requests, without messages.
///
/// # Errors
/// Returns an error when there is no current session or it cannot be read.
pub async fn status(context: &CallContext) -> Result<SessionStatus, String> {
    current(context)?.status(context).await
}

/// Subscribes to completions, configuration changes, resyncs, and lifecycle
/// observations, including per-request context pressure (`model-request-started`
/// and `token-warning`). The host drops streaming deltas before they reach the
/// guest.
///
/// # Errors
/// Returns an error when the session is no longer live.
pub fn subscribe_lifecycle(session: &Session) -> Result<wit_bindgen::StreamReader<Event>, String> {
    session.subscribe_detail(EventDetail::Lifecycle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notice_constructors_set_only_wake() {
        let quiet = notice("task-7", "Task 7 review finished", "Review passed.");
        let wake = wake_notice("task-7", "Task 7 review finished", "Review passed.");
        assert!(!quiet.wake);
        assert!(wake.wake);
        assert_eq!(
            (quiet.key, quiet.title, quiet.body),
            (wake.key, wake.title, wake.body)
        );
    }
}
