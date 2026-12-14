use super::*;

fn state() -> api::ViewState {
    serde_json::from_value(json!({
        "info":{"id":"conversation","cwd":"/project","title":null,"live":true,"updated_at":"2026-12-09T10:00:00+00:00"},
        "configuration":{"provider":"external","model":"model","reasoning":null,"mode":"build"},
        "running_configuration":null,
        "active_request":"request",
        "requests":[{"id":"request","status":"running","submission_key":null}],
        "plan":null,
        "todos":{"items":[
            {"step":"Read","active_form":"Reading","status":"completed","blocked_by":[]},
            {"step":"Write","active_form":"Writing tests","status":"in_progress","blocked_by":[]},
            {"step":"Ship","active_form":"Shipping","status":"pending","blocked_by":[2]}
        ],"next_step":null},
        "goal":null,"goal_controls":{"revision":"r","actions":[]},"user_requests":[]
    }))
    .unwrap()
}
fn child(handle: &str, status: &str, activity: Option<&str>) -> api::ViewChild {
    api::ViewChild::Child(serde_json::from_value(json!({
        "handle":handle,"attempt":1,"profile":"general","description":"Inspect parser",
        "model":"offline","status":status,"background":true,"spawned_by":"invocation",
        "completion_pending":false,"cut":{"journal":{"child":handle},"leaf":null},"activity":activity,
        "presentation":{"attempt":1,"agent_id":handle,"agent":"general","model":"offline",
            "description":"Inspect parser","status":status,"continued":false,"background":true,
            "turns":1,"timeout_ms":null,"remaining_ms":null,"phase":"working","tool_uses":0,
            "tokens":0,"context_percent":null,"compactions":0,"elapsed_ms":0}
    })).unwrap())
}
fn start(state: api::ViewState, children: Vec<api::ViewChild>) -> api::ViewItem {
    api::ViewItem::Start(api::ViewStart {
        activity: vec![],
        state,
        children,
        root: api::ViewCheckpoint {
            cut: api::JournalCut {
                journal: api::JournalRef::Root,
                leaf: None,
            },
            live_invocations: vec![],
        },
    })
}
fn no_approvals(state: &api::ViewState) -> Vec<Value> {
    crate::projection::user_requests(state)
}

#[test]
fn a_summary_reports_progress_and_only_the_children_still_working() {
    let mut watched = Watched::default();
    assert_eq!(watched.summary(no_approvals), None);
    let children = vec![
        child("agent-a", "running", Some("Read: src/lib.rs")),
        child("agent-b", "completed", Some("done")),
    ];
    assert!(watched.apply(&start(state(), children)));
    assert_eq!(
        watched.summary(no_approvals).unwrap(),
        json!({
            "conversation_id":"conversation","cwd":"/project","updated_at":"2026-12-09T10:00:00+00:00",
            "running":true,"waiting":[],
            "todos":{"completed":1,"total":3,"in_progress":"Writing tests"},
            "goal_phase":null,
            "children":[{"handle":"agent-a","attempt":1,"status":"running","label":"Inspect parser",
                "profile":"general","activity":"Read: src/lib.rs"}],
        })
    );

    // A child update replaces that child; a finished one leaves the list.
    assert!(watched.apply(&api::ViewItem::Child(child("agent-a", "completed", None))));
    assert!(watched.apply(&api::ViewItem::Child(child("agent-c", "queued", None))));
    let summary = watched.summary(no_approvals).unwrap();
    assert_eq!(summary["children"].as_array().unwrap().len(), 1);
    assert_eq!(summary["children"][0]["handle"], "agent-c");
    assert_eq!(summary["children"][0]["activity"], Value::Null);

    assert!(!watched.apply(&api::ViewItem::Display("output".into())));
}

#[test]
fn waiting_names_each_reason_the_person_must_act_on() {
    let mut idle = state();
    idle.active_request = None;
    idle.requests.clear();
    idle.todos = None;
    idle.info.updated_at = None;
    idle.user_requests = serde_json::from_value(json!([
        {"request":{"id":"approval-1","questions":[]},"source":"main"},
        {"request":{"id":"approval-2","questions":[]},"source":{"child":{"handle":"agent-a","attempt":2}}},
        {"request":{"id":"question-1","questions":[]},"source":"main"},
    ]))
    .unwrap();
    idle.plan = Some(
        serde_json::from_value(json!({"id":"plan","name":"Plan","path":"/project/plan.md",
        "markdown":"# Plan","status":"review_pending","version":1,"fingerprint":"a".repeat(64),"sections":[],
        "stages":[],"action_disabled_reason":null}))
        .unwrap(),
    );
    idle.goal = Some(
        serde_json::from_value(json!({"id":"goal","revision":3,"objective":"Ship",
        "done_when":[],"phase":"blocked","cause":"blocked","reason":"Needs a token",
        "review_gap":null,"rounds":2,"max_rounds":null,"started_at":"2026-12-09T09:00:00+00:00",
        "completion":null,"alternative":null,"accepted_alternatives":[]}))
        .unwrap(),
    );
    let mut watched = Watched::default();
    watched.apply(&api::ViewItem::State(idle.clone()));
    let summary = watched
        .summary(|state| {
            let mut requests = crate::projection::user_requests(state);
            for request in &mut requests {
                if request["id"] != "question-1" {
                    request["approval"] = json!({"tool":"shell"});
                }
            }
            requests
        })
        .unwrap();
    assert_eq!(summary["running"], false);
    assert_eq!(summary["updated_at"], Value::Null);
    assert_eq!(summary["todos"], Value::Null);
    assert_eq!(summary["goal_phase"], "blocked");
    assert_eq!(
        summary["waiting"],
        json!([
            {"kind":"approval","source":{"kind":"main"},"request_id":"approval-1"},
            {"kind":"approval","source":{"kind":"child","handle":"agent-a","attempt":2},"request_id":"approval-2"},
            {"kind":"question","source":{"kind":"main"},"request_id":"question-1"},
            {"kind":"plan_review","source":{"kind":"main"}},
            {"kind":"goal_blocked","source":{"kind":"main"},"reason":"Needs a token"},
        ])
    );
}

#[test]
fn queued_work_counts_as_running() {
    let mut queued = state();
    queued.active_request = None;
    queued.requests[0].status = api::RequestStatus::Queued;
    let mut watched = Watched::default();
    watched.apply(&start(queued, vec![]));
    assert_eq!(watched.summary(no_approvals).unwrap()["running"], true);
}

#[test]
fn a_goal_paused_for_the_person_waits_but_their_own_pause_does_not() {
    let mut paused = state();
    paused.goal = Some(
        serde_json::from_value(json!({"id":"goal","revision":5,"objective":"Ship",
        "done_when":[],"phase":"paused","cause":"round_limit","reason":null,
        "review_gap":null,"rounds":30,"max_rounds":30,"started_at":"2026-12-09T09:00:00+00:00",
        "completion":null,"alternative":null,"accepted_alternatives":[]}))
        .unwrap(),
    );
    let mut watched = Watched::default();
    watched.apply(&api::ViewItem::State(paused.clone()));
    assert_eq!(
        watched.summary(no_approvals).unwrap()["waiting"],
        json!([{"kind":"goal_paused","source":{"kind":"main"},"cause":"round_limit","reason":null}])
    );
    paused.goal.as_mut().unwrap().cause = api::GoalCause::UserPaused;
    watched.apply(&api::ViewItem::State(paused));
    assert_eq!(watched.summary(no_approvals).unwrap()["waiting"], json!([]));
}
