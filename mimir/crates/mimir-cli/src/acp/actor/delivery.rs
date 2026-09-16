//! One ordered projector per ACP attachment, including load and silent resume.

use super::SessionClient;
use crate::{
    acp::{content::Transcript, error::internal},
    runtime::controller::{RequestCompletion, SessionUpdate},
};
use agent_client_protocol::{
    Client, ConnectionTo,
    schema::v1::{
        ConfigOptionUpdate, ContentChunk, SessionConfigOption, SessionId, SessionInfoUpdate,
        SessionNotification, SessionUpdate as AcpUpdate, TextContent,
    },
};
use mimir_agent::{SessionEvent, ToolEvent, events::RunEvent};
use std::{
    collections::{HashMap, HashSet},
    path::PathBuf,
    sync::{Arc, Mutex},
};

pub(super) type Interests = Arc<Mutex<HashMap<String, RequestCompletion>>>;

struct Interval {
    id: String,
    cursor: u64,
    owned: HashSet<String>,
}

pub(super) struct Delivery {
    transcript: Transcript,
    interval: Option<Interval>,
    config: Vec<SessionConfigOption>,
    metadata_revision: Option<mimir_memory::SessionRevision>,
    metadata: SessionInfoUpdate,
    failure: Option<String>,
    #[cfg(test)]
    fail_next_projection: bool,
}

impl Delivery {
    pub(super) fn new(cwd: PathBuf, context_window: u64) -> Self {
        Self {
            transcript: Transcript::new(&cwd, context_window),
            interval: None,
            config: Vec::new(),
            metadata_revision: None,
            metadata: SessionInfoUpdate::new(),
            failure: None,
            #[cfg(test)]
            fail_next_projection: false,
        }
    }

    pub(super) async fn command_update(
        client: &SessionClient,
        connection: &ConnectionTo<Client>,
        id: &SessionId,
        update: SessionUpdate,
        owned: &mut HashSet<String>,
    ) -> agent_client_protocol::Result<()> {
        // The shared driver has already filtered the exact command invocation.
        // Submitted model events are delivered only through their receipt below.
        match update {
            SessionUpdate::Display(text) => send(
                connection,
                id,
                vec![AcpUpdate::AgentMessageChunk(
                    ContentChunk::new(agent_client_protocol::schema::v1::ContentBlock::Text(
                        TextContent::new(text),
                    ))
                    .message_id(crate::acp::content::transient_message_id().as_str()),
                )],
            ),
            SessionUpdate::Event { event, .. } => {
                {
                    let mut delivery = client.delivery.lock().await;
                    send_owned(
                        connection,
                        id,
                        delivery.transcript.activity.translate(&event),
                        owned,
                    )?;
                }
                finish_terminal(client, &event).await;
                Ok(())
            }
            _ => Ok(()),
        }
    }

    pub(super) fn finish_command(
        &mut self,
        connection: &ConnectionTo<Client>,
        id: &SessionId,
        owned: &HashSet<String>,
        reason: &str,
    ) -> agent_client_protocol::Result<()> {
        send(
            connection,
            id,
            self.transcript.activity.finalize_active(owned, reason),
        )
    }

    fn position(&self) -> Option<(String, u64)> {
        self.interval
            .as_ref()
            .map(|interval| (interval.id.clone(), interval.cursor))
    }

    pub(super) async fn drain_for_close(
        client: &SessionClient,
        connection: &ConnectionTo<Client>,
        id: &SessionId,
    ) -> agent_client_protocol::Result<()> {
        let observer_failed = client.delivery.lock().await.failure.is_some();
        if observer_failed {
            let observer = client
                .observer_done
                .lock()
                .expect("ACP observer mutex poisoned")
                .clone();
            if let Some(mut observer) = observer {
                let _ = observer.wait_for(|done| *done).await;
            }
            // Retry the final read, not the exited observer's historical error.
            // Preserve the transcript, cursor and interests so published output
            // stays deduplicated and undelivered receipts remain owned.
            client.delivery.lock().await.failure = None;
        }
        Self::drain(client, connection, id).await
    }

    pub(super) async fn drain(
        client: &SessionClient,
        connection: &ConnectionTo<Client>,
        id: &SessionId,
    ) -> agent_client_protocol::Result<()> {
        loop {
            let (position, selected) = {
                let delivery = client.delivery.lock().await;
                if let Some(error) = &delivery.failure {
                    return Err(internal(error.clone()));
                }
                (delivery.position(), select_receipt(client))
            };
            let Some((_, request, receipt)) = selected else {
                break;
            };
            let start = receipt.snapshot().start.expect("selected started receipt");
            let new_interval = position.as_ref().is_none_or(|(id, _)| *id != request);
            let cursor = if new_interval {
                start.sequence
            } else {
                position.as_ref().unwrap().1
            };

            // Journal reads and terminal bindings can block. Prepare immutable data
            // without owning the single Transcript or its bookkeeping/send lock.
            let prepared = prepare(
                client,
                &receipt,
                new_interval.then_some(start.target),
                cursor,
            )
            .await;

            let (completed, terminal_events, recovered_terminals) = {
                let mut delivery = client.delivery.lock().await;
                if let Some(error) = &delivery.failure {
                    return Err(internal(error.clone()));
                }
                // Another drainer may have advanced/retired this receipt during I/O.
                // Discard stale data (including stale read errors), never rewind the
                // cursor, replay an interval, or let delayed B render successor C.
                if delivery.position() != position
                    || select_receipt(client)
                        .as_ref()
                        .is_none_or(|(_, id, _)| *id != request)
                {
                    continue;
                }
                let mut prepared = prepared?;
                let recovered_terminals = std::mem::take(&mut prepared.finished_terminals);
                let (completed, events) = delivery.project_prepared(
                    client,
                    connection,
                    id,
                    &request,
                    start.sequence,
                    prepared,
                )?;
                (completed, events, recovered_terminals)
            };
            for event in terminal_events {
                finish_terminal(client, &event).await;
            }
            if let Some(terminal) = &client.terminal {
                for invocation_id in recovered_terminals {
                    terminal.finish_tool(&invocation_id).await;
                }
            }
            if !completed {
                break;
            }
        }
        if let Some(terminal) = &client.terminal {
            let _ = terminal.cleanup_retired().await;
        }
        Self::sync_metadata(client, connection, id, true).await?;
        Self::sync_config(client, connection, id).await
    }

    fn project_prepared(
        &mut self,
        client: &SessionClient,
        connection: &ConnectionTo<Client>,
        id: &SessionId,
        request: &str,
        start_sequence: u64,
        prepared: Prepared,
    ) -> agent_client_protocol::Result<(bool, Vec<Arc<SessionEvent>>)> {
        let Prepared {
            initial,
            state,
            batch,
            projection,
            bindings,
            finished_terminals: _,
        } = prepared;
        if let Some(initial) = initial {
            self.transcript.reconcile(&initial, false);
            self.interval = Some(Interval {
                id: request.to_owned(),
                cursor: start_sequence,
                owned: HashSet::new(),
            });
        }
        let Delivery {
            transcript,
            interval,
            ..
        } = self;
        let interval = interval.as_mut().expect("selected interval");
        let mut terminal_events = Vec::new();
        if batch.reconcile {
            send_owned(
                connection,
                id,
                transcript.recover(&projection, &bindings),
                &mut interval.owned,
            )?;
        }
        for (owner, update) in batch.entries {
            if owner.as_deref() == Some(request)
                && let Some(event) =
                    project_update(transcript, interval, connection, id, &projection, update)?
            {
                terminal_events.push(event);
            }
        }
        interval.cursor = batch.sequence;
        let worker_updates = transcript
            .activity
            .sync_subagents(&client.controller.subagents());
        send(
            connection,
            id,
            worker_updates
                .into_iter()
                .filter(|update| match update {
                    AcpUpdate::ToolCallUpdate(update) => {
                        interval.owned.contains(&update.tool_call_id.to_string())
                    }
                    _ => false,
                })
                .collect(),
        )?;
        let completed = state.outcome.is_some();
        if let Some(outcome) = state.outcome {
            send_owned(
                connection,
                id,
                transcript.recover(&projection, &bindings),
                &mut interval.owned,
            )?;
            let reason = match outcome {
                Ok(outcome) if outcome.stop_reason == mimir_types::StopReason::Cancelled => {
                    "Cancelled by the client."
                }
                Ok(_) => "Prompt ended before activity completed.",
                Err(_) => "Prompt failed before activity completed.",
            };
            send(
                connection,
                id,
                transcript.activity.finalize_active(&interval.owned, reason),
            )?;
            client
                .interests
                .lock()
                .expect("ACP interests mutex poisoned")
                .remove(request);
            self.interval = None;
        }
        Ok((completed, terminal_events))
    }

    async fn sync_metadata(
        client: &SessionClient,
        connection: &ConnectionTo<Client>,
        id: &SessionId,
        publish: bool,
    ) -> agent_client_protocol::Result<()> {
        loop {
            let previous = client.delivery.lock().await.metadata_revision.clone();
            // The coalesced observer excludes token/output deltas. Summary I/O is
            // further gated by the durable revision and never holds the delivery lock.
            let Some((revision, info)) = client
                .controller
                .session_info_since(previous.as_ref())
                .await
                .map_err(internal)?
            else {
                return Ok(());
            };
            let metadata = session_metadata(info.as_ref());
            let mut delivery = client.delivery.lock().await;
            if delivery.metadata_revision != previous {
                continue;
            }
            if publish && let Some(update) = metadata_delta(&delivery.metadata, &metadata) {
                send(connection, id, vec![AcpUpdate::SessionInfoUpdate(update)])?;
            }
            delivery.metadata_revision = Some(revision);
            delivery.metadata = metadata;
            return Ok(());
        }
    }

    async fn sync_config(
        client: &SessionClient,
        connection: &ConnectionTo<Client>,
        id: &SessionId,
    ) -> agent_client_protocol::Result<()> {
        let mut delivery = client.delivery.lock().await;
        delivery
            .transcript
            .activity
            .set_context_size(client.controller.context_window());
        let config = client.config_options();
        if config != delivery.config {
            delivery.config.clone_from(&config);
            send(
                connection,
                id,
                vec![AcpUpdate::ConfigOptionUpdate(ConfigOptionUpdate::new(
                    config,
                ))],
            )?;
        }
        Ok(())
    }
}

fn session_metadata(info: Option<&mimir_types::SessionInfo>) -> SessionInfoUpdate {
    SessionInfoUpdate::new()
        .title(info.and_then(|info| (!info.title.is_empty()).then(|| info.title.clone())))
        .updated_at(info.map(|info| info.updated_at.to_rfc3339()))
}

fn metadata_delta(
    previous: &SessionInfoUpdate,
    current: &SessionInfoUpdate,
) -> Option<SessionInfoUpdate> {
    let mut update = SessionInfoUpdate::new();
    if previous.title != current.title {
        update.title = current.title.clone();
    }
    if previous.updated_at != current.updated_at {
        update.updated_at = current.updated_at.clone();
    }
    (update != SessionInfoUpdate::new()).then_some(update)
}

struct Prepared {
    initial: Option<Arc<mimir_memory::SessionProjectionSnapshot>>,
    state: crate::runtime::controller::RequestObservation,
    batch: crate::runtime::controller::updates::UpdateBatch,
    projection: Arc<mimir_memory::SessionProjectionSnapshot>,
    bindings: Vec<crate::acp::terminal::TerminalBinding>,
    finished_terminals: Vec<String>,
}

async fn prepare(
    client: &SessionClient,
    receipt: &RequestCompletion,
    initial_target: Option<mimir_memory::SessionLeafTarget>,
    cursor: u64,
) -> agent_client_protocol::Result<Prepared> {
    let initial = match initial_target {
        Some(target) => Some(projection_at(client, target).await?),
        None => None,
    };
    let state = receipt.snapshot();
    let (state, boundary) = if state.outcome.is_some() {
        let end = state
            .end
            .clone()
            .ok_or_else(|| internal("request finished without a journal boundary"))?;
        (state, end)
    } else {
        let boundary = client
            .controller
            .request_boundary()
            .await
            .map_err(internal)?;
        // A moving leaf read can yield until a successor is active. A settled
        // receipt must use its immutable end, not that successor's boundary.
        let state = receipt.snapshot();
        let boundary = if state.outcome.is_some() {
            state
                .end
                .clone()
                .ok_or_else(|| internal("request finished without a journal boundary"))?
        } else {
            boundary
        };
        (state, boundary)
    };
    let batch = client.controller.updates_through(cursor, boundary.sequence);
    let projection = projection_at(client, boundary.target).await?;
    let bindings = match &client.terminal {
        Some(terminal) => terminal.bindings().await,
        None => Vec::new(),
    };
    // A Finished update can be evicted while its durable result remains. Recover
    // cleanup ownership too, but release only after projection has sent the card.
    let bound: HashSet<_> = bindings
        .iter()
        .map(|binding| &binding.invocation_id)
        .collect();
    let finished_terminals =
        projection
            .display_items
            .iter()
            .filter(|_| batch.reconcile || state.outcome.is_some())
            .filter_map(|entry| {
                let mimir_memory::SessionDisplayItem::Message(mimir_types::Message::ToolResult(
                    result,
                )) = &entry.item
                else {
                    return None;
                };
                let invocation_id = result.invocation_id.as_ref()?;
                bound.contains(invocation_id).then(|| invocation_id.clone())
            })
            .collect();

    Ok(Prepared {
        initial,
        state,
        batch,
        projection,
        bindings,
        finished_terminals,
    })
}

fn project_update(
    transcript: &mut Transcript,
    interval: &mut Interval,
    connection: &ConnectionTo<Client>,
    id: &SessionId,
    projection: &mimir_memory::SessionProjectionSnapshot,
    update: SessionUpdate,
) -> agent_client_protocol::Result<Option<Arc<SessionEvent>>> {
    match update {
        SessionUpdate::Event { event, .. } => {
            if let SessionEvent::Run(RunEvent::MessageCommitted { entry_id }) = event.as_ref() {
                send_owned(
                    connection,
                    id,
                    transcript.reconcile_through(projection, entry_id),
                    &mut interval.owned,
                )?;
            }
            send_owned(
                connection,
                id,
                transcript.activity.translate(&event),
                &mut interval.owned,
            )?;
            Ok(Some(event))
        }
        SessionUpdate::SubagentCompletion(completion) => {
            send_owned(
                connection,
                id,
                transcript.activity.subagent_completion(&completion),
                &mut interval.owned,
            )?;
            Ok(None)
        }
        SessionUpdate::PlanChanged(lifecycle) => {
            send_owned(
                connection,
                id,
                transcript.plan_lifecycle(&lifecycle, None),
                &mut interval.owned,
            )?;
            Ok(None)
        }
        _ => Ok(None),
    }
}

fn select_receipt(client: &SessionClient) -> Option<(u64, String, RequestCompletion)> {
    let mut interests = client
        .interests
        .lock()
        .expect("ACP interests mutex poisoned");
    interests.retain(|_, receipt| {
        let state = receipt.snapshot();
        state.start.is_some() || state.outcome.is_none()
    });
    interests
        .iter()
        .filter_map(|(id, receipt)| {
            receipt
                .snapshot()
                .start
                .map(|start| (start.sequence, id.clone(), receipt.clone()))
        })
        .min_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)))
}

pub(super) async fn attach(
    client: &Arc<SessionClient>,
    connection: &ConnectionTo<Client>,
    id: &SessionId,
    replay: bool,
) -> agent_client_protocol::Result<()> {
    let mut updates = client.controller.observe_updates();
    let mut workers = client.controller.subagents().subscribe();
    let interests = Arc::downgrade(&client.interests);
    let observer_stop = client.observer_stop.clone();
    let model_observer = client
        .controller
        .observe_model_requests(Arc::new(move |id, receipt| {
            if let Some(interests) = interests.upgrade() {
                let mut interests = interests.lock().expect("ACP interests mutex poisoned");
                if !observer_stop.is_cancelled() {
                    interests.insert(id, receipt);
                }
            }
        }));
    let projection = client.controller.projection().await.map_err(internal)?;
    client
        .controller
        .subagents()
        .restore_parent_links(&projection);
    {
        let mut delivery = client.delivery.lock().await;
        let mut replay_updates = delivery.transcript.reconcile(&projection, true);
        replay_updates.extend(
            delivery
                .transcript
                .activity
                .sync_subagents(&client.controller.subagents()),
        );
        if !client.controller.is_busy() && !client.controller.subagents().has_background_work() {
            let owned = replay_updates
                .iter()
                .filter_map(|update| match update {
                    AcpUpdate::ToolCall(tool) => Some(tool.tool_call_id.to_string()),
                    _ => None,
                })
                .collect();
            replay_updates.extend(delivery.transcript.activity.finalize_active(
                &owned,
                "Activity interrupted before this attachment opened.",
            ));
        }
        if replay {
            send(connection, id, replay_updates)?;
        }
        delivery.config = client.config_options();
    }
    // Seed presentation without replaying anything on silent resume.
    Delivery::sync_metadata(client, connection, id, replay).await?;
    let weak = Arc::downgrade(client);
    let stop = client.observer_stop.clone();
    let (done, completed) = tokio::sync::watch::channel(false);
    let observer_connection = connection.clone();
    let terminal = client.terminal.clone();
    let id = id.clone();
    connection.spawn(async move {
        loop {
            tokio::select! {
                biased;
                () = stop.cancelled() => break,
                changed = updates.changed() => if changed.is_err() { break; },
                changed = workers.changed() => if changed.is_err() { break; },
                () = async {
                    match &terminal {
                        Some(terminal) => terminal.changed().await,
                        None => std::future::pending().await,
                    }
                } => {}
            }
            let Some(client) = weak.upgrade() else {
                break;
            };
            if stop.is_cancelled() {
                break;
            }
            if let Err(error) = Delivery::drain(&client, &observer_connection, &id).await {
                client.delivery.lock().await.failure = Some(error.to_string());
                // Observation failure does not own or cancel accepted session work.
                break;
            }
        }
        drop(model_observer);
        done.send_replace(true);
        Ok(())
    })?;
    *client
        .observer_done
        .lock()
        .expect("ACP observer mutex poisoned") = Some(completed);
    Ok(())
}

async fn projection_at(
    client: &SessionClient,
    target: mimir_memory::SessionLeafTarget,
) -> agent_client_protocol::Result<std::sync::Arc<mimir_memory::SessionProjectionSnapshot>> {
    #[cfg(test)]
    if let Some((entered, release)) = &client.projection_gate {
        entered.cancel();
        release.cancelled().await;
    }
    #[cfg(test)]
    if std::mem::take(&mut client.delivery.lock().await.fail_next_projection) {
        return Err(internal("injected projection read failure"));
    }

    client
        .controller
        .projection_at(target)
        .await
        .map_err(internal)
}

#[cfg(test)]
mod tests;

async fn finish_terminal(client: &SessionClient, event: &SessionEvent) {
    if let SessionEvent::Tool(ToolEvent::Finished(tool)) = event
        && let Some(terminal) = &client.terminal
    {
        terminal.finish_tool(&tool.invocation_id).await;
    }
}

fn send_owned(
    connection: &ConnectionTo<Client>,
    id: &SessionId,
    updates: Vec<AcpUpdate>,
    owned: &mut HashSet<String>,
) -> agent_client_protocol::Result<()> {
    for update in &updates {
        if let AcpUpdate::ToolCall(tool) = update {
            owned.insert(tool.tool_call_id.to_string());
        }
    }
    send(connection, id, updates)
}

fn send(
    connection: &ConnectionTo<Client>,
    id: &SessionId,
    updates: Vec<AcpUpdate>,
) -> agent_client_protocol::Result<()> {
    for update in updates {
        connection.send_notification(SessionNotification::new(id.clone(), update))?;
    }
    Ok(())
}
