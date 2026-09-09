use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Exercise actual receipt boundaries, journal I/O, bounded retention and the
/// production projector, not just a synthetic UpdateBatch passed to the reducer.
#[tokio::test]
async fn evicted_receipt_renders_only_its_own_answer_before_a_delayed_successor() {
    let temp = tempfile::tempdir().unwrap();
    let controller = answer_controller(&temp);
    let mut receipts = Vec::new();
    for index in 0..100 {
        let mut receipt = controller
            .submit(
                RunInput::new(format!("request-{index}")),
                crate::runtime::controller::InputDelivery::FollowUp,
            )
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), receipt.completion.outcome())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        receipts.push(receipt);
    }
    let first = receipts.remove(0);
    let last = receipts.pop().unwrap();
    let state = first.completion.snapshot();
    let start = state.start.unwrap();
    let end = state.end.unwrap();
    let batch = controller.updates_through(start.sequence, end.sequence);
    assert!(
        batch.reconcile,
        "real successor events must evict the first interval"
    );
    assert!(
        batch.entries.is_empty(),
        "no successor belongs to this interval"
    );

    let client = Arc::new(SessionClient {
        controller: controller.clone(),
        attachment: Mutex::new(None),
        delivery: tokio::sync::Mutex::new(Delivery::new(temp.path().into(), 32768)),
        interests: Arc::new(Mutex::new(HashMap::from([(first.id, first.completion)]))),
        observer_stop: CancellationToken::new(),
        observer_done: Mutex::new(None),
        terminal: None,
        form: None,
        projection_gate: None,
    });
    let (sender, mut updates) = tokio::sync::mpsc::unbounded_channel();
    let peer = Client.builder().on_receive_notification(
        async move |notification: SessionNotification, _: ConnectionTo<Agent>| {
            sender.send(notification.update).unwrap();
            Ok(())
        },
        agent_client_protocol::on_receive_notification!(),
    );
    Agent
        .builder()
        .connect_with(peer, async move |connection| {
            let id = SessionId::new("delivery-lag-test");
            let first_updates = drained_updates(&client, &connection, &id, &mut updates).await?;
            assert_eq!(answers(&first_updates), ["owned-answer-0"]);
            assert!(client.interests.lock().unwrap().is_empty());
            assert!(client.delivery.lock().await.interval.is_none());

            // Only the late final receipt becomes this attachment's interest. The
            // intervening accepted work is durable, but is not this RPC's output.
            client
                .interests
                .lock()
                .unwrap()
                .insert(last.id, last.completion);
            let last_updates = drained_updates(&client, &connection, &id, &mut updates).await?;
            assert_eq!(answers(&last_updates), ["owned-answer-99"]);
            assert!(client.interests.lock().unwrap().is_empty());
            let repeated = drained_updates(&client, &connection, &id, &mut updates).await?;
            assert!(
                answers(&repeated).is_empty(),
                "draining twice must not replay answers"
            );

            let projection = controller.projection().await.unwrap();
            let mut replay = Transcript::new(temp.path(), 32768);
            let all = replay.reconcile(&projection, true);
            assert_eq!(
                answers(&all).len(),
                100,
                "ownership filtering must not discard durable history"
            );
            controller.shutdown().await.unwrap();
            Ok(())
        })
        .await
        .unwrap();
}

#[tokio::test]
async fn explicit_close_retries_failed_observer_projection_without_replaying_output() {
    let temp = tempfile::tempdir().unwrap();
    let controller = answer_controller(&temp);
    let registry = Arc::new(crate::runtime::session_registry::LiveSessions::default());
    let owner = registry
        .reserve("delivery-lag-test")
        .unwrap()
        .attach(controller.clone());
    let client = Arc::new(SessionClient::new(
        owner.clone(),
        temp.path().into(),
        32768,
        None,
    ));
    let (sender, mut updates) = tokio::sync::mpsc::unbounded_channel();
    let peer = Client.builder().on_receive_notification(
        async move |notification: SessionNotification, _: ConnectionTo<Agent>| {
            sender.send(notification.update).unwrap();
            Ok(())
        },
        agent_client_protocol::on_receive_notification!(),
    );
    Agent
        .builder()
        .connect_with(peer, async move |connection| {
            let id = SessionId::new("delivery-lag-test");
            client.attach(&connection, &id, false).await?;
            let mut first = controller
                .submit(
                    RunInput::new("already published"),
                    crate::runtime::controller::InputDelivery::FollowUp,
                )
                .await
                .unwrap();
            first.completion.outcome().await.unwrap().unwrap();
            assert_eq!(
                answers(&drained_updates(&client, &connection, &id, &mut updates).await?),
                ["owned-answer-0"]
            );

            client.delivery.lock().await.fail_next_projection = true;
            let mut final_receipt = controller
                .submit(
                    RunInput::new("publish on close retry"),
                    crate::runtime::controller::InputDelivery::FollowUp,
                )
                .await
                .unwrap();
            final_receipt.completion.outcome().await.unwrap().unwrap();
            let mut observer = client.observer_done.lock().unwrap().clone().unwrap();
            tokio::time::timeout(Duration::from_secs(2), observer.wait_for(|done| *done))
                .await
                .unwrap()
                .unwrap();
            assert!(client.delivery.lock().await.failure.is_some());
            assert!(
                client
                    .interests
                    .lock()
                    .unwrap()
                    .contains_key(&final_receipt.id)
            );

            // The explicit final read can fail too. Neither attempt may release the
            // attachment or forget the receipt; a repaired read must remain retryable.
            client.delivery.lock().await.fail_next_projection = true;
            assert!(client.close(&connection, &id).await.is_err());
            assert!(client.attachment.lock().unwrap().is_some());
            assert!(
                client
                    .interests
                    .lock()
                    .unwrap()
                    .contains_key(&final_receipt.id)
            );
            assert!(!client.observer_stop.is_cancelled());
            client.delivery.lock().await.fail_next_projection = false;
            client.close(&connection, &id).await?;
            assert!(client.attachment.lock().unwrap().is_none());
            assert!(client.observer_done.lock().unwrap().is_none());
            assert!(client.observer_stop.is_cancelled());
            assert!(client.interests.lock().unwrap().is_empty());
            assert_eq!(
                answers(&drained_updates(&client, &connection, &id, &mut updates).await?),
                ["owned-answer-1"]
            );
            assert!(
                answers(&drained_updates(&client, &connection, &id, &mut updates).await?)
                    .is_empty()
            );
            owner.release().await.unwrap();
            Ok(())
        })
        .await
        .unwrap();
}

#[tokio::test]
async fn explicit_close_retires_shared_owner_before_final_delivery() {
    let temp = tempfile::tempdir().unwrap();
    let controller = answer_controller(&temp);
    let registry = Arc::new(crate::runtime::session_registry::LiveSessions::default());
    let owner = registry
        .reserve("delivery-lag-test")
        .unwrap()
        .attach(controller.clone());
    let mut receipt = controller
        .submit(
            RunInput::new("final answer"),
            crate::runtime::controller::InputDelivery::FollowUp,
        )
        .await
        .unwrap();
    receipt.completion.outcome().await.unwrap().unwrap();
    let mut client = SessionClient::new(owner.clone(), temp.path().into(), 32768, None);
    client
        .interests
        .lock()
        .unwrap()
        .insert(receipt.id, receipt.completion);
    let entered = CancellationToken::new();
    let release = CancellationToken::new();
    client.projection_gate = Some((entered.clone(), release.clone()));
    let (sender, mut updates) = tokio::sync::mpsc::unbounded_channel();
    let peer = Client.builder().on_receive_notification(
        async move |notification: SessionNotification, _: ConnectionTo<Agent>| {
            sender.send(notification.update).unwrap();
            Ok(())
        },
        agent_client_protocol::on_receive_notification!(),
    );
    Agent.builder().connect_with(peer, async move |connection| {
        let id = SessionId::new("delivery-lag-test");
        let mut close = Box::pin(client.close(&connection, &id));
        tokio::select! {
            result = &mut close => panic!("close returned before final delivery: {result:?}; retiring={}", controller.is_retiring()),
            () = entered.cancelled() => {}
        }
        assert!(controller.is_retiring());
        assert!(registry.get("delivery-lag-test").is_none());
        assert!(controller.prepare_frontend_input(RunInput::new("late request")).is_err());
        assert!(!client.observer_stop.is_cancelled());
        assert!(!client.interests.lock().unwrap().is_empty());
        // A cancelled close attempt retains its attachment and undelivered receipts.
        drop(close);
        release.cancel();
        client.close(&connection, &id).await?;
        assert!(client.observer_stop.is_cancelled());
        assert!(client.interests.lock().unwrap().is_empty());
        let delivered = drained_updates(&client, &connection, &id, &mut updates).await?;
        assert_eq!(answers(&delivered), ["owned-answer-0"]);
        let mut replay = Transcript::new(temp.path(), 32768);
        assert_eq!(answers(&replay.reconcile(&controller.projection().await.unwrap(), true)), ["owned-answer-0"]);
        owner.release().await.unwrap();
        Ok(())
    }).await.unwrap();
}

#[tokio::test]
async fn explicit_close_cancels_held_provider_despite_shared_owner() {
    let temp = tempfile::tempdir().unwrap();
    let entered = CancellationToken::new();
    let dropped = CancellationToken::new();
    let controller = controller_with_provider(
        &temp,
        HeldProvider {
            entered: entered.clone(),
            dropped: dropped.clone(),
        },
    );
    let registry = Arc::new(crate::runtime::session_registry::LiveSessions::default());
    let owner = registry
        .reserve("delivery-lag-test")
        .unwrap()
        .attach(controller.clone());
    let client = Arc::new(SessionClient::new(
        owner.clone(),
        temp.path().into(),
        32768,
        None,
    ));
    let peer = Client.builder().on_receive_notification(
        async |_: SessionNotification, _: ConnectionTo<Agent>| Ok(()),
        agent_client_protocol::on_receive_notification!(),
    );
    Agent
        .builder()
        .connect_with(peer, async move |connection| {
            let id = SessionId::new("delivery-lag-test");
            client.attach(&connection, &id, false).await?;
            let mut receipt = controller
                .submit(
                    RunInput::new("held request"),
                    crate::runtime::controller::InputDelivery::FollowUp,
                )
                .await
                .unwrap();
            tokio::time::timeout(Duration::from_secs(2), entered.cancelled())
                .await
                .unwrap();
            tokio::time::timeout(Duration::from_secs(2), client.close(&connection, &id))
                .await
                .expect("close must cancel and drain the held provider")?;
            assert!(
                dropped.is_cancelled(),
                "provider future must be dropped before close succeeds"
            );
            assert_eq!(
                receipt
                    .completion
                    .outcome()
                    .await
                    .unwrap()
                    .unwrap()
                    .stop_reason,
                mimir_types::StopReason::Cancelled
            );
            assert!(controller.is_retiring());
            assert!(client.interests.lock().unwrap().is_empty());
            assert!(
                controller
                    .prepare_frontend_input(RunInput::new("late request"))
                    .is_err()
            );
            owner.release().await.unwrap();
            Ok(())
        })
        .await
        .unwrap();
}

#[tokio::test]
async fn ordinary_detach_preserves_shared_owner() {
    let temp = tempfile::tempdir().unwrap();
    let controller = answer_controller(&temp);
    let registry = Arc::new(crate::runtime::session_registry::LiveSessions::default());
    let owner = registry
        .reserve("delivery-lag-test")
        .unwrap()
        .attach(controller.clone());
    let client = SessionClient::new(owner.clone(), temp.path().into(), 32768, None);
    client.shutdown().await.unwrap();
    assert!(!controller.is_retiring());
    assert!(registry.get("delivery-lag-test").is_some());
    let mut receipt = controller
        .submit(
            RunInput::new("after detach"),
            crate::runtime::controller::InputDelivery::FollowUp,
        )
        .await
        .unwrap();
    receipt.completion.outcome().await.unwrap().unwrap();
    owner.release().await.unwrap();
}

#[tokio::test]
async fn background_admission_is_live_after_replay_and_silent_resume() {
    for replay in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let controller = answer_controller(&temp);
        let mut history = controller
            .submit(
                RunInput::new("history"),
                crate::runtime::controller::InputDelivery::FollowUp,
            )
            .await
            .unwrap();
        history.completion.outcome().await.unwrap().unwrap();
        let client = Arc::new(SessionClient {
            controller: controller.clone(),
            attachment: Mutex::new(None),
            delivery: tokio::sync::Mutex::new(Delivery::new(temp.path().into(), 32768)),
            interests: Arc::new(Mutex::new(HashMap::new())),
            observer_stop: CancellationToken::new(),
            observer_done: Mutex::new(None),
            terminal: None,
            form: None,
            projection_gate: None,
        });
        let (sender, mut updates) = tokio::sync::mpsc::unbounded_channel();
        let peer = Client.builder().on_receive_notification(
            async move |notification: SessionNotification, _: ConnectionTo<Agent>| {
                sender.send(notification.update).unwrap();
                Ok(())
            },
            agent_client_protocol::on_receive_notification!(),
        );
        Agent.builder().connect_with(peer, async move |connection| {
            let id = SessionId::new("delivery-lag-test");
            client.attach(&connection, &id, replay).await?;
            let initial = drained_updates(&client, &connection, &id, &mut updates).await?;
            assert_eq!(answers(&initial), if replay { vec!["owned-answer-0"] } else { vec![] });

            // The same independent admission used by plugin session-control /loop:
            // no ACP PromptLease and no manually inserted delivery interest.
            for index in 1..=2 {
                let mut receipt = controller.submit(RunInput::new("background tick"), crate::runtime::controller::InputDelivery::FollowUp).await.unwrap();
                tokio::time::timeout(Duration::from_secs(5), receipt.completion.outcome()).await.unwrap().unwrap().unwrap();
                let mut live = Vec::new();
                tokio::time::timeout(Duration::from_secs(2), async {
                    loop {
                        live.push(updates.recv().await.unwrap());
                        if !answers(&live).is_empty() { break; }
                    }
                }).await.expect("completed background receipt must emit live ACP output without another prompt");
                live.extend(drained_updates(&client, &connection, &id, &mut updates).await?);
                assert_eq!(answers(&live), [format!("owned-answer-{index}")]);
            }
            let lease = super::super::super::PromptLease {
                client: client.clone(),
                lease: controller.prepare_frontend_input(RunInput::new("frontend successor")).unwrap(),
            };
            lease.run(PromptRequest::new(id.clone(), vec![]), connection.clone()).await?;
            let successor = drained_updates(&client, &connection, &id, &mut updates).await?;
            assert_eq!(answers(&successor), ["owned-answer-3"]);
            assert!(answers(&drained_updates(&client, &connection, &id, &mut updates).await?).is_empty());
            client.shutdown().await?;
            controller.shutdown().await.unwrap();
            Ok(())
        }).await.unwrap();
    }
}

async fn drained_updates(
    client: &SessionClient,
    connection: &ConnectionTo<Client>,
    id: &SessionId,
    updates: &mut tokio::sync::mpsc::UnboundedReceiver<AcpUpdate>,
) -> agent_client_protocol::Result<Vec<AcpUpdate>> {
    Delivery::drain(client, connection, id).await?;
    // An ordered notification barrier proves the entire drain was observed;
    // absence assertions must not depend on a scheduler yield or a sleep.
    send(
        connection,
        id,
        vec![AcpUpdate::AvailableCommandsUpdate(
            agent_client_protocol::schema::v1::AvailableCommandsUpdate::new(Vec::new()),
        )],
    )?;
    let mut captured = Vec::new();
    loop {
        let update = tokio::time::timeout(Duration::from_secs(2), updates.recv())
            .await
            .unwrap()
            .unwrap();
        if matches!(update, AcpUpdate::AvailableCommandsUpdate(_)) {
            return Ok(captured);
        }
        captured.push(update);
    }
}

fn answers(updates: &[AcpUpdate]) -> Vec<&str> {
    updates
        .iter()
        .filter_map(|update| {
            if let AcpUpdate::AgentMessageChunk(chunk) = update
                && let agent_client_protocol::schema::v1::ContentBlock::Text(text) = &chunk.content
            {
                Some(text.text.as_str())
            } else {
                None
            }
        })
        .collect()
}

fn answer_controller(temp: &tempfile::TempDir) -> Arc<SessionController> {
    controller_with_provider(temp, AnswerProvider(AtomicUsize::new(0)))
}

fn controller_with_provider(
    temp: &tempfile::TempDir,
    provider: impl mimir_provider::Provider + 'static,
) -> Arc<SessionController> {
    let mut config = crate::session::SessionConfig::with_id(temp.path(), "delivery-lag-test");
    config.dir = temp.path().join("sessions");
    config.agent_dir = temp.path().join("agent");
    let runtime = RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
        SessionFrontend::Acp,
    );
    let mut host = SessionHost::for_test(config.clone());
    host.session.attach_agent(Arc::new(
        mimir_agent::Agent::builder()
            .provider(provider)
            .session_id(&config.id)
            .shared_memory(host.memory.clone())
            .build()
            .unwrap(),
    ));
    Arc::new(SessionController::new(
        runtime,
        host,
        Arc::new(Mutex::new(CancellationToken::new())),
    ))
}

struct HeldProvider {
    entered: CancellationToken,
    dropped: CancellationToken,
}

#[async_trait::async_trait]
impl mimir_provider::Provider for HeldProvider {
    fn name(&self) -> &'static str {
        "held-close-provider"
    }
    fn context_window(&self, _: &str) -> u64 {
        32768
    }
    fn capabilities(&self, _: &str) -> mimir_provider::ProviderCapabilities {
        mimir_provider::ProviderCapabilities::default()
    }
    async fn complete(
        &self,
        _: mimir_provider::CompletionRequest,
    ) -> mimir_types::Result<mimir_provider::CompletionStream> {
        let _dropped = self.dropped.clone().drop_guard();
        self.entered.cancel();
        std::future::pending().await
    }
}

struct AnswerProvider(AtomicUsize);

#[async_trait::async_trait]
impl mimir_provider::Provider for AnswerProvider {
    fn name(&self) -> &'static str {
        "delivery-answers"
    }
    fn context_window(&self, _: &str) -> u64 {
        32768
    }
    fn capabilities(&self, _: &str) -> mimir_provider::ProviderCapabilities {
        mimir_provider::ProviderCapabilities::default()
    }
    async fn complete(
        &self,
        _: mimir_provider::CompletionRequest,
    ) -> mimir_types::Result<mimir_provider::CompletionStream> {
        use mimir_types::StreamEvent;
        let index = self.0.fetch_add(1, Ordering::SeqCst);
        let (sender, receiver) = tokio::sync::mpsc::channel(8);
        for event in [
            StreamEvent::MessageStart {
                id: format!("message-{index}"),
                model: "model".into(),
            },
            StreamEvent::ContentBlockStart {
                index: 0,
                block_type: "text".into(),
                id: None,
                name: None,
                provider_data: serde_json::Value::Null,
            },
            StreamEvent::TextDelta {
                index: 0,
                text: format!("owned-answer-{index}"),
            },
            StreamEvent::ContentBlockStop { index: 0 },
            StreamEvent::MessageDelta {
                stop_reason: Some(mimir_types::StopReason::EndTurn),
                usage: Some(mimir_types::Usage::default()),
            },
            StreamEvent::MessageStop,
        ] {
            sender.send(event).await.unwrap();
        }
        Ok(mimir_provider::CompletionStream::new(receiver))
    }
}
