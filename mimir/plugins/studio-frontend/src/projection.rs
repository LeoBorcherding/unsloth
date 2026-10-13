//! Allowlist projection for the Studio initial slice; never serialize raw views.
use mimir_plugin_sdk::raw::session_control as api;
use serde_json::{Value, json};

pub fn state(state: &api::ViewState) -> Value {
    json!({
        "info": state.info,
        "configuration": state.configuration,
        "active_request": state.active_request,
        "requests": state.requests.iter().map(|request| json!({
            "id": request.id, "status": request.status
        })).collect::<Vec<_>>(),
        "plan": state.plan.as_ref().map(|plan| json!({"id": plan.id, "status": plan.status})),
        "goal": state.goal.as_ref().map(|goal| json!({
            "id": goal.id, "phase": goal.phase, "cause": goal.cause, "work_turns": goal.work_turns
        })),
        "pending_user_request": state.user_request.is_some(),
    })
}

pub fn event(event: &api::ViewEvent) -> Option<Value> {
    match &event.item {
        api::ViewItem::Start(start) => Some(json!({
            "type": "start", "state": state(&start.state), "recovering": start.recovering
        })),
        api::ViewItem::Reset(start) => Some(json!({
            "type": "reset", "state": state(&start.state), "recovering": start.recovering
        })),
        api::ViewItem::State(current) => Some(json!({"type": "state", "state": state(current)})),
        // Even lifecycle observations can contain submitted input or private payloads.
        // History, child details and all observations are outside this initial slice.
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn native_state() -> api::ViewState {
        serde_json::from_value(json!({
            "info":{"id":"conversation","cwd":"/project","title":null,"live":true},
            "configuration":{"provider":"provider","model":"model","reasoning":null,"mode":"build"},
            "active_request":null,
            "requests":[{"id":"request","status":"completed","submission_key":"PRIVATE_KEY"}],
            "plan":{"id":"plan","name":"PRIVATE_PLAN_NAME","status":"completed"},
            "goal":{"id":"goal","objective":"PRIVATE_OBJECTIVE","phase":"paused","cause":"manual",
                "reason":"PRIVATE_REASON","review_gap":"PRIVATE_REVIEW","work_turns":1,"started_at":"PRIVATE_DATE","completion":null},
            "user_request":null
        })).unwrap()
    }
    #[test]
    fn state_is_an_allowlist_not_raw_sdk_serialization() {
        let native = native_state();
        assert!(serde_json::to_string(&native).unwrap().contains("PRIVATE_"));
        let public = state(&native);
        assert!(!public.to_string().contains("PRIVATE_"));
        assert_eq!(
            public["requests"],
            json!([{"id":"request","status":"completed"}])
        );
        assert_eq!(public["plan"], json!({"id":"plan","status":"completed"}));
        assert_eq!(
            public["goal"],
            json!({"id":"goal","phase":"paused","cause":"manual","work_turns":1})
        );
    }
    #[test]
    fn display_and_completion_errors_are_never_forwarded() {
        assert!(
            event(&api::ViewEvent {
                position: 1,
                item: api::ViewItem::Display("PRIVATE_DISPLAY".into())
            })
            .is_none()
        );
        assert!(
            event(&api::ViewEvent {
                position: 2,
                item: api::ViewItem::Completed(api::Completion {
                    request_id: "request".into(),
                    stop_reason: "error".into(),
                    error: Some("PRIVATE_ERROR".into())
                })
            })
            .is_none()
        );
    }
    #[test]
    fn native_start_and_reset_keep_atomic_state_without_child_details() {
        for reset in [false, true] {
            let start = api::ViewStart {
                state: native_state(),
                children: Vec::new(),
                recovering: true,
                root: api::ViewCheckpoint {
                    cut: api::JournalCut {
                        journal: api::JournalRef::Root,
                        leaf: None,
                    },
                    live_invocations: vec!["PRIVATE_INVOCATION".into()],
                },
            };
            let projected = event(&api::ViewEvent {
                position: 7,
                item: if reset {
                    api::ViewItem::Reset(start)
                } else {
                    api::ViewItem::Start(start)
                },
            })
            .unwrap();
            assert_eq!(projected["recovering"], true);
            assert_eq!(projected["type"], if reset { "reset" } else { "start" });
            assert!(!projected.to_string().contains("PRIVATE_"));
            assert!(projected.get("root").is_none());
            assert!(projected.get("children").is_none());
        }
    }
}
