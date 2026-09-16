//! Negotiated, read-only public child views and native goal controls.
//!
//! Extension payloads contain explicit public projections, never runtime records.
use agent_client_protocol::schema::v1::{SessionId, SessionUpdate};
use agent_client_protocol::{Client, ConnectionTo, JsonRpcMessage, JsonRpcRequest, UntypedMessage};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use super::{
    actor::SessionClient,
    error::{invalid_params, invalid_request},
};

pub(super) const CAPABILITY: &str = "mimir.dev/session";
const MAX_CHILDREN: usize = 128;
const MAX_UPDATES: usize = 128;
const MAX_PAGE_BYTES: usize = 512 * 1024;

pub(super) fn capability() -> Value {
    json!({"version": 1, "goalControl": true,
        "goalCommands": ["show", "pause", "edit", "clear"], "childTranscript": true})
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Request {
    #[serde(skip)]
    method: String,
    pub session_id: SessionId,
    #[serde(default)]
    command: Option<String>,
    #[serde(default)]
    child_id: Option<String>,
    #[serde(default)]
    cursor: usize,
    #[serde(default)]
    revision: Option<String>,
}

impl JsonRpcMessage for Request {
    fn matches_method(method: &str) -> bool {
        matches!(
            method,
            "_mimir/session/state" | "_mimir/session/goal" | "_mimir/session/child"
        )
    }
    fn method(&self) -> &str {
        &self.method
    }
    fn to_untyped_message(&self) -> agent_client_protocol::Result<UntypedMessage> {
        UntypedMessage::new(&self.method, self)
    }
    fn parse_message(method: &str, params: &impl Serialize) -> agent_client_protocol::Result<Self> {
        if !Self::matches_method(method) {
            return Err(agent_client_protocol::Error::method_not_found());
        }
        let mut request: Self = serde_json::from_value(serde_json::to_value(params)?)
            .map_err(|_| invalid_params("invalid Mimir session extension parameters"))?;
        request.method = method.to_string();
        Ok(request)
    }
}
impl JsonRpcRequest for Request {
    type Response = Value;
}

fn bounded(text: &str) -> String {
    const LIMIT: usize = 16 * 1024;
    if text.len() <= LIMIT {
        return text.to_string();
    }
    let mut end = LIMIT;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…[truncated]", &text[..end])
}

fn public_goal(record: &mimir_types::GoalRecord) -> Value {
    // Retry stores private verifier feedback in both reason and check_feedback.
    // User pause/block reasons remain public; checker rejection details do not.
    let reason = (record.cause != mimir_types::GoalCause::CheckRejected)
        .then_some(record.reason.as_deref())
        .flatten();
    json!({"id": record.id, "objective": bounded(&record.objective), "phase": record.phase,
    "reason": reason.map(bounded),
    "completion": record.completion.as_ref().map(|completion| json!({
        "outcome": bounded(&completion.outcome), "verification": bounded(&completion.verification)
    }))})
}

pub(super) fn state(client: &SessionClient, id: &SessionId) -> Value {
    let goal = client
        .controller
        .presentation()
        .goal
        .as_ref()
        .and_then(|goal| goal.controller.snapshot());
    let snapshots = client.controller.subagents().snapshots();
    let children = snapshots.iter().take(MAX_CHILDREN).map(|child| {
        json!({"childId": child.id, "toolCallId": child.parent_invocation_id,
            "title": bounded(&child.description), "agent": bounded(&child.agent), "status": child.status.as_str(),
            "transcript": true})
    }).collect::<Vec<_>>();
    json!({"sessionId": id, "goal": goal.as_ref().map(public_goal), "children": children,
        "childrenTruncated": snapshots.len() > MAX_CHILDREN})
}

pub(super) async fn handle(
    client: &Arc<SessionClient>,
    request: Request,
) -> agent_client_protocol::Result<Value> {
    match request.method.as_str() {
        "_mimir/session/state" => Ok(state(client, &request.session_id)),
        "_mimir/session/goal" => {
            let command = request
                .command
                .as_deref()
                .ok_or_else(|| invalid_params("command is required"))?;
            if command.len() > 64 * 1024 {
                return Err(invalid_params("goal command exceeds maximum size"));
            }
            let accepted = client
                .controller
                .command_snapshot()
                .map_err(invalid_request)?
                .accept(&format!("/goal {command}"))
                .ok_or_else(|| invalid_request("native goal command unavailable"))?
                .map_err(|error| invalid_params(error.to_string()))?;
            if !accepted.is_goal_control() {
                return Err(invalid_params(
                    "only show, pause, edit and clear are controls; start or resume using session/prompt",
                ));
            }
            let token = client.controller.command_token();
            client
                .controller
                .execute_human_command(accepted, &token, None)
                .await
                .map_err(invalid_request)?;
            Ok(state(client, &request.session_id))
        }
        "_mimir/session/child" => child(client, &request).await,
        _ => Err(agent_client_protocol::Error::method_not_found()),
    }
}

async fn child(client: &SessionClient, request: &Request) -> agent_client_protocol::Result<Value> {
    let child_id = request
        .child_id
        .as_deref()
        .ok_or_else(|| invalid_params("childId is required"))?;
    let projection = client
        .controller
        .child_projection(child_id)
        .await
        .map_err(invalid_request)?;
    let presentation = client.controller.presentation();
    let mut transcript = super::content::Transcript::new(&presentation.config.cwd, 0);
    // Child input is assembled delegation scaffolding, not a human transcript.
    // The shared normalizer excludes reasoning and model-only guidance; also
    // omit child user messages so parent runtime/handoff prompts never escape.
    let updates = transcript
        .reconcile(&projection, true)
        .into_iter()
        .filter(|update| !matches!(update, SessionUpdate::UserMessageChunk(_)))
        .collect::<Vec<_>>();
    child_page(request, child_id, &updates)
}

fn child_page(
    request: &Request,
    child_id: &str,
    updates: &[SessionUpdate],
) -> agent_client_protocol::Result<Value> {
    let bytes = serde_json::to_vec(&updates)?;
    // A revision is a content identity, not a runtime sequence counter. Clients
    // restart pagination if a compaction or a newly committed event changes it.
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut hasher);
    let revision = format!("{:016x}", hasher.finish());
    if request.cursor > 0 && request.revision.as_ref() != Some(&revision) {
        return Err(invalid_request(
            "child transcript changed; restart at cursor 0",
        ));
    }
    if request.cursor > updates.len() {
        return Err(invalid_params("invalid child cursor"));
    }
    let mut page: Vec<&SessionUpdate> = Vec::new();
    let mut size = 0;
    let mut next = request.cursor;
    let mut omitted = 0;
    for update in updates.iter().skip(request.cursor).take(MAX_UPDATES) {
        let length = serde_json::to_vec(update)?.len();
        if length > MAX_PAGE_BYTES {
            omitted += 1;
            next += 1;
            continue;
        }
        if size + length > MAX_PAGE_BYTES {
            break;
        }
        size += length;
        next += 1;
        page.push(update);
    }
    Ok(
        json!({"sessionId": request.session_id, "childId": child_id, "revision": revision,
        "updates": page, "nextCursor": (next < updates.len()).then_some(next), "omittedUpdates": omitted}),
    )
}

pub(super) fn observe(
    client: &Arc<SessionClient>,
    connection: &ConnectionTo<Client>,
    id: SessionId,
) -> agent_client_protocol::Result<()> {
    let weak = Arc::downgrade(client);
    let stop = client.observer_stop.clone();
    let connection_for_task = connection.clone();
    connection.spawn(async move {
        let mut previous = Value::Null;
        let mut interval = tokio::time::interval(std::time::Duration::from_millis(250));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! { biased; () = stop.cancelled() => break, _ = interval.tick() => {} }
            let Some(client) = weak.upgrade() else {
                break;
            };
            let current = state(&client, &id);
            if current != previous {
                connection_for_task
                    .send_notification(UntypedMessage::new("_mimir/session/state", &current)?)?;
                previous = current;
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_client_protocol::schema::v1::ContentChunk;

    fn update(text: &str) -> SessionUpdate {
        SessionUpdate::AgentMessageChunk(ContentChunk::new(text.into()))
    }

    #[test]
    fn child_pages_are_bounded_and_revisions_detect_changes() {
        let mut request = Request::parse_message(
            "_mimir/session/child",
            &json!({
                "sessionId":"parent", "childId":"child"
            }),
        )
        .unwrap();
        let updates = vec![update("public"); MAX_UPDATES + 2];
        let first = child_page(&request, "child", &updates).unwrap();
        assert_eq!(first["updates"].as_array().unwrap().len(), MAX_UPDATES);
        assert_eq!(first["nextCursor"], MAX_UPDATES);
        request.cursor = MAX_UPDATES;
        request.revision = Some(first["revision"].as_str().unwrap().to_string());
        let second = child_page(&request, "child", &updates).unwrap();
        assert_eq!(second["updates"].as_array().unwrap().len(), 2);
        assert!(second["nextCursor"].is_null());
        assert!(child_page(&request, "child", &updates[..MAX_UPDATES]).is_err());
        request.cursor = 0;
        let oversized = child_page(
            &request,
            "child",
            &[update(&"x".repeat(MAX_PAGE_BYTES)), update("visible")],
        )
        .unwrap();
        assert_eq!(oversized["omittedUpdates"], 1);
        assert_eq!(oversized["updates"].as_array().unwrap().len(), 1);
        assert!(oversized["nextCursor"].is_null());
    }

    #[test]
    fn reconstructed_notice_pages_keep_journal_identity() {
        use mimir_memory::{SessionDisplayEntry, SessionDisplayItem};
        let mut projection = mimir_memory::SessionProjectionSnapshot::from_transcript(
            "child",
            0,
            &mimir_memory::SessionTranscript::default(),
            &mimir_memory::SessionLeafTarget::Default,
        )
        .unwrap();
        for index in 0..130 {
            let item = match index % 3 {
                0 => SessionDisplayItem::Compaction(mimir_memory::SessionCompactionDisplay {
                    trigger: mimir_memory::SessionCompactionTrigger::Manual,
                    checkpoint_id: format!("checkpoint-{index}"),

                    messages: Vec::new(),

                    measurement: None,
                }),
                1 => SessionDisplayItem::PluginSnapshot(mimir_memory::PluginDisplaySnapshot {
                    plugin_id: "fixture".into(),
                    title: "Snapshot".into(),
                    revision: 1,
                    anchor: mimir_memory::PluginSnapshotAnchor {
                        turn: 0,
                        part: 0,
                        sequence: 0,
                    },
                    lines: vec![],
                    fallback: "Public plugin snapshot".into(),
                }),
                _ => SessionDisplayItem::PlanLifecycle(mimir_memory::SessionPlanLifecycle {
                    artifact: mimir_types::PlanArtifactIdentity::new(
                        format!("plan-{index}"),
                        "fixture",
                        "Fixture",
                    ),
                    notice_kind: mimir_memory::PlanNoticeKind::Submitted,
                    status: mimir_memory::PlanLifecycleStatus::ReviewPending,
                    source_tool_id: None,
                }),
            };
            projection.display_items.push(SessionDisplayEntry {
                entry_id: format!("notice-{index}"),
                item,
            });
        }
        let first_updates =
            super::super::content::Transcript::new(std::path::Path::new("/repo"), 0)
                .reconcile(&projection, true);
        let mut request = Request::parse_message(
            "_mimir/session/child",
            &json!({"sessionId":"parent","childId":"child"}),
        )
        .unwrap();
        let first = child_page(&request, "child", &first_updates).unwrap();
        request.cursor = usize::try_from(first["nextCursor"].as_u64().unwrap()).unwrap();
        request.revision = Some(first["revision"].as_str().unwrap().into());
        let second_updates =
            super::super::content::Transcript::new(std::path::Path::new("/repo"), 0)
                .reconcile(&projection, true);
        let second = child_page(&request, "child", &second_updates)
            .expect("unchanged reconstructed history must paginate");
        assert_eq!(second["revision"], first["revision"]);
        assert_eq!(
            serde_json::to_value(first_updates).unwrap(),
            serde_json::to_value(second_updates).unwrap()
        );
        assert_eq!(second["updates"][0]["messageId"], "notice-128");
    }

    #[test]
    fn rejected_check_reason_is_private_but_pause_reason_is_public() {
        use mimir_types::{GoalCause, GoalController, GoalId, GoalPhase, GoalRecord};
        let controller = GoalController::new(GoalRecord {
            id: GoalId::new("goal"),
            revision: 1,
            objective: "Public objective".into(),
            phase: GoalPhase::Checking,
            cause: GoalCause::Checking,
            reason: None,
            check_feedback: None,
            work_rounds_started: 1,
            proposal: None,
            completion: None,
            requested_duration: None,
        });
        let retried = controller
            .retry(1, "PRIVATE_VERIFIER_FEEDBACK_SENTINEL".into())
            .unwrap();
        let serialized = public_goal(&retried).to_string();
        assert!(!serialized.contains("PRIVATE_VERIFIER_FEEDBACK_SENTINEL"));
        assert!(public_goal(&retried)["reason"].is_null());
        let paused = controller
            .pause(
                retried.revision,
                GoalCause::UserPaused,
                Some("Public pause reason".into()),
            )
            .unwrap();
        assert_eq!(public_goal(&paused)["reason"], "Public pause reason");
    }

    #[test]
    fn public_strings_bound_utf8_without_corruption() {
        let text = "界".repeat(20_000);
        let result = bounded(&text);
        assert!(result.ends_with("…[truncated]"));
        assert!(result.len() < 17 * 1024);
    }
}
