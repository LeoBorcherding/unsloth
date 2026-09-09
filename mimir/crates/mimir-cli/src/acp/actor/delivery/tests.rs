mod lag;
mod terminal_recovery;

use super::*;
use crate::{
    commands::CommandOutcome,
    runtime::{RuntimeHost, SessionFrontend, SessionHost, controller::SessionController},
};
use agent_client_protocol::{
    Agent,
    schema::v1::{PromptRequest, StopReason},
};
use mimir_agent::RunInput;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

#[test]
fn metadata_updates_omit_unchanged_fields_and_clear_with_null() {
    let first = SessionInfoUpdate::new()
        .title("First")
        .updated_at("2026-09-09T00:00:00Z");
    assert!(metadata_delta(&first, &first).is_none());
    let next = SessionInfoUpdate::new()
        .title("First")
        .updated_at("2026-09-09T00:00:01Z");
    assert_eq!(
        serde_json::to_value(metadata_delta(&first, &next).unwrap()).unwrap(),
        serde_json::json!({"updatedAt": "2026-09-09T00:00:01Z"})
    );
    let cleared = SessionInfoUpdate::new()
        .title(None::<String>)
        .updated_at("2026-09-09T00:00:01Z");
    assert_eq!(
        serde_json::to_value(metadata_delta(&next, &cleared).unwrap()).unwrap(),
        serde_json::json!({"title": null})
    );
}

#[tokio::test]
async fn display_completes_during_blocked_projection_io() {
    command_during_projection(CommandOutcome::Display("side answer".into())).await;
}

#[tokio::test]
async fn handled_completes_during_blocked_projection_io() {
    command_during_projection(CommandOutcome::Handled).await;
}

async fn show_parent_card(
    client: &SessionClient,
    connection: &ConnectionTo<Client>,
    id: &SessionId,
) -> agent_client_protocol::Result<()> {
    let event = SessionEvent::Tool(ToolEvent::Started {
        invocation_id: "parent-card".into(),
        name: "work".into(),
        id: "provider-parent".into(),
        input: serde_json::json!({}),
        presentation: mimir_types::ToolPresentation::new(
            mimir_types::ToolDisplayKind::Generic,
            "Parent work",
        ),
    });
    let mut owned = HashSet::new();
    {
        let mut delivery = client.delivery.lock().await;
        send_owned(
            connection,
            id,
            delivery.transcript.activity.translate(&event),
            &mut owned,
        )?;
    }
    assert!(owned.contains("parent-card"));
    Ok(())
}

async fn settled_request(
    temp: &tempfile::TempDir,
) -> (Arc<SessionController>, (String, RequestCompletion)) {
    let mut config = crate::session::SessionConfig::with_id(temp.path(), "delivery-lock-test");
    config.dir = temp.path().join("sessions");
    config.agent_dir = temp.path().join("agent");
    let runtime = RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
        SessionFrontend::Acp,
    );
    let controller = Arc::new(SessionController::new(
        runtime,
        SessionHost::for_test(config),
        Arc::new(Mutex::new(CancellationToken::new())),
    ));
    // A real completed receipt gives the projector immutable start/end boundaries.
    // No provider is configured: failure is still an accepted, settled request.
    let mut receipt = controller
        .submit(
            RunInput::new("parent"),
            crate::runtime::controller::InputDelivery::FollowUp,
        )
        .await
        .unwrap();
    let _ = tokio::time::timeout(Duration::from_secs(2), receipt.completion.outcome())
        .await
        .unwrap()
        .unwrap();
    assert!(receipt.completion.snapshot().start.is_some());
    (controller, (receipt.id, receipt.completion))
}

async fn command_during_projection(outcome: CommandOutcome) {
    let temp = tempfile::tempdir().unwrap();
    let (controller, receipt) = settled_request(&temp).await;
    let parent = controller.acquire_prompt().unwrap();
    let parent_cancel = parent.cancellation_token();
    let display = matches!(&outcome, CommandOutcome::Display(_));
    let _registration = controller.add_acp_test_command("side", outcome);
    let entered = CancellationToken::new();
    let release = CancellationToken::new();
    let client = Arc::new(SessionClient {
        controller: controller.clone(),
        attachment: Mutex::new(None),
        delivery: tokio::sync::Mutex::new(Delivery::new(temp.path().into(), 8192)),
        interests: Arc::new(Mutex::new(HashMap::from([(receipt.0, receipt.1)]))),
        observer_stop: CancellationToken::new(),
        observer_done: Mutex::new(None),
        terminal: None,
        form: None,
        projection_gate: Some((entered.clone(), release.clone())),
    });
    let seen = Arc::new(Mutex::new(Vec::new()));
    let captured = seen.clone();
    let peer = Client.builder().on_receive_notification(
        async move |notification: SessionNotification, _: ConnectionTo<Agent>| {
            captured.lock().unwrap().push(notification.update);
            Ok(())
        },
        agent_client_protocol::on_receive_notification!(),
    );
    Agent
        .builder()
        .connect_with(peer, async move |connection| {
            let id = SessionId::new("delivery-lock-test");
            show_parent_card(&client, &connection, &id).await?;
            let projection = async { Delivery::drain(&client, &connection, &id).await };
            tokio::pin!(projection);
            tokio::select! {
                result = &mut projection => panic!("projector did not block: {result:?}"),
                () = entered.cancelled() => {}
            }
            let lease = super::super::PromptLease {
                client: client.clone(),
                lease: controller
                    .prepare_frontend_input(RunInput::new("/side"))
                    .unwrap(),
            };
            let request = PromptRequest::new(id.clone(), vec![]);
            let result = tokio::time::timeout(
                Duration::from_secs(1),
                lease.run(request, connection.clone()),
            )
            .await;
            // Capture before releasing I/O; even command-only finalization must leave
            // another request's already-visible card alone.
            tokio::task::yield_now().await;
            let updates = seen.lock().unwrap().clone();
            assert!(
                !updates
                    .iter()
                    .any(|update| matches!(update, AcpUpdate::ToolCallUpdate(update)
            if update.tool_call_id.to_string() == "parent-card" && update.fields.status.is_some()))
            );
            assert!(!parent_cancel.is_cancelled());
            release.cancel();
            // Let a competing production drainer retire the receipt before the
            // suspended one resumes. Its stale prepared data must not recreate it.
            tokio::time::timeout(
                Duration::from_secs(2),
                Delivery::drain(&client, &connection, &id),
            )
            .await
            .expect("competing drainer blocked on presentation lock")?;
            assert!(client.interests.lock().unwrap().is_empty());
            assert!(client.delivery.lock().await.interval.is_none());
            projection.await?;
            assert!(client.interests.lock().unwrap().is_empty());
            assert!(client.delivery.lock().await.interval.is_none());
            drop(parent);
            controller.shutdown().await.unwrap();
            let response = result.expect("command-only RPC blocked behind projection I/O")?;
            assert_eq!(response.stop_reason, StopReason::EndTurn);
            assert_eq!(
                updates
                    .iter()
                    .any(|update| matches!(update, AcpUpdate::AgentMessageChunk(_))),
                display
            );
            Ok(())
        })
        .await
        .unwrap();
}
