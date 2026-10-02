//! Session resources carry live attachments across guest callbacks.

use std::sync::Arc;

use wasmtime::component::{Access, Accessor, HasSelf, Resource, StreamReader};

use super::{CallContext, GuestStore, bindings::mimir::sessions::session_control as wit};
use crate::{foundation::OperationContext, session_control::PluginSession};
use wit::SessionError;

fn operation(store: &GuestStore, context: &CallContext) -> Result<OperationContext, SessionError> {
    let operation = store
        .call_context(context)
        .map_err(SessionError::Invalid)?
        .operation
        .clone();
    if operation.is_cancelled() {
        return Err(SessionError::Cancelled);
    }
    Ok(operation)
}

/// Capture the querying tool's request mode before releasing the store borrow.
fn executing_mode(
    store: &GuestStore,
    context: &CallContext,
) -> Result<Option<(String, wit::Mode)>, SessionError> {
    operation(store, context)?;
    Ok(store
        .call_context(context)
        .map_err(SessionError::Invalid)?
        .tool_context
        .as_ref()
        .map(|tool| {
            let mode = match tool.session_mode {
                mimir_types::SessionMode::Build => wit::Mode::Build,
                mimir_types::SessionMode::Plan => wit::Mode::Plan,
            };
            (tool.session_id.clone(), mode)
        }))
}

fn project_executing_mode(
    id: &str,
    configuration: &mut wit::Configuration,
    executing: Option<(String, wit::Mode)>,
) {
    // Queued settings remain authoritative for ordinary inspection and other
    // sessions. Only the querying tool's own session exposes its executing mode.
    if let Some((_, mode)) = executing.filter(|(session_id, _)| session_id == id) {
        configuration.mode = mode;
    }
}

fn session(
    store: &GuestStore,
    handle: &Resource<wit::Session>,
) -> Result<Arc<dyn PluginSession>, SessionError> {
    store
        .session_handles
        .get(&handle.rep())
        .cloned()
        .ok_or(SessionError::Closed)
}

fn attach(
    store: &mut GuestStore,
    session: Arc<dyn PluginSession>,
) -> Result<Resource<wit::Session>, SessionError> {
    let rep = store.next_session_rep;
    store.next_session_rep = rep
        .checked_add(1)
        .ok_or_else(|| SessionError::Failed("session attachment identity exhausted".into()))?;
    store.session_handles.insert(rep, session);
    Ok(Resource::new_own(rep))
}

fn subscribe(
    mut access: Access<GuestStore>,
    handle: &Resource<wit::Session>,
    detail: wit::EventDetail,
) -> Result<StreamReader<wit::Event>, SessionError> {
    let events = session(access.get(), handle)?.subscribe(detail)?;
    let events = super::stream::Events(events, &mimir_types::metrics::PLUGIN_SESSION_EVENTS);
    StreamReader::new(&mut access, events).map_err(|error| SessionError::Failed(error.to_string()))
}

impl wit::Host for GuestStore {
    fn current(
        &mut self,
        context: CallContext,
    ) -> Result<Option<Resource<wit::Session>>, SessionError> {
        let operation = operation(self, &context)?;
        let Some(id) = operation.snapshot().session_id else {
            return Ok(None);
        };
        let session = self
            .activation()
            .session_control
            .as_ref()
            .expect("declared Session Control service is available")
            .0
            .current(&id)?;
        attach(self, session).map(Some)
    }

    fn catalog(&mut self) -> Vec<wit::ProviderChoice> {
        self.activation()
            .session_control
            .as_ref()
            .expect("declared Session Control service is available")
            .0
            .catalog()
    }
}

impl wit::HostWithStore<GuestStore> for HasSelf<GuestStore> {
    async fn list(
        accessor: &Accessor<GuestStore>,
        context: CallContext,
        cwd: Option<String>,
        cursor: Option<String>,
    ) -> Result<wit::SessionPage, SessionError> {
        let service = accessor.with(|mut access| {
            let store = access.get();
            operation(store, &context)?;
            Ok::<_, SessionError>(
                store
                    .activation()
                    .session_control
                    .as_ref()
                    .expect("declared Session Control service is available")
                    .clone(),
            )
        })?;
        service.0.list(cwd, cursor).await
    }

    async fn create(
        accessor: &Accessor<GuestStore>,
        context: CallContext,
        cwd: String,
        configuration: wit::ConfigurationChange,
    ) -> Result<Resource<wit::Session>, SessionError> {
        let (service, operation) = accessor.with(|mut access| {
            let store = access.get();
            let operation = operation(store, &context)?;
            Ok::<_, SessionError>((
                store
                    .activation()
                    .session_control
                    .as_ref()
                    .expect("declared Session Control service is available")
                    .clone(),
                operation,
            ))
        })?;
        let session = service.0.create(cwd, configuration).await?;
        if operation.is_cancelled() {
            return Err(SessionError::Cancelled);
        }
        accessor.with(|mut access| attach(access.get(), session))
    }

    async fn open(
        accessor: &Accessor<GuestStore>,
        context: CallContext,
        id: String,
    ) -> Result<Resource<wit::Session>, SessionError> {
        let (service, operation) = accessor.with(|mut access| {
            let store = access.get();
            let operation = operation(store, &context)?;
            Ok::<_, SessionError>((
                store
                    .activation()
                    .session_control
                    .as_ref()
                    .expect("declared Session Control service is available")
                    .clone(),
                operation,
            ))
        })?;
        let session = service.0.open(id).await?;
        if operation.is_cancelled() {
            return Err(SessionError::Cancelled);
        }
        accessor.with(|mut access| attach(access.get(), session))
    }
}

impl wit::HostSession for GuestStore {
    fn commands(
        &mut self,
        handle: Resource<wit::Session>,
    ) -> Result<Vec<super::human_commands::Descriptor>, SessionError> {
        session(self, &handle)?.commands()
    }

    fn steer(&mut self, handle: Resource<wit::Session>, text: String) -> Result<(), SessionError> {
        session(self, &handle)?.steer(text)
    }
    fn notify(
        &mut self,
        handle: Resource<wit::Session>,
        notice: wit::Notice,
    ) -> Result<(), SessionError> {
        session(self, &handle)?.notify(&self.plugin_id, &self.plugin_name, notice)
    }
    fn answer(
        &mut self,
        handle: Resource<wit::Session>,
        request_id: String,
        answers: Vec<wit::Answer>,
    ) -> Result<(), SessionError> {
        session(self, &handle)?.answer(&request_id, answers)
    }
    fn cancel_all(&mut self, handle: Resource<wit::Session>) {
        if let Ok(session) = session(self, &handle) {
            session.cancel_all();
        }
    }
    fn drop(&mut self, handle: Resource<wit::Session>) -> wasmtime::Result<()> {
        let session = self
            .session_handles
            .remove(&handle.rep())
            .ok_or_else(|| wasmtime::Error::msg("session attachment has been released"))?;
        self.track_retirement(session.release());
        Ok(())
    }
}

impl wit::HostSessionWithStore<GuestStore> for HasSelf<GuestStore> {
    async fn command(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
        name: String,
        tail: String,
    ) -> Result<wit::CommandResult, SessionError> {
        let (session, operation) = accessor.with(|mut access| {
            let store = access.get();
            Ok::<_, SessionError>((session(store, &handle)?, operation(store, &context)?))
        })?;
        let cancel = tokio_util::sync::CancellationToken::new();
        let _cancel_on_drop = cancel.clone().drop_guard();
        let command = session.command(name, tail, cancel.clone());
        tokio::pin!(command);
        tokio::select! {
            result = &mut command => result,
            () = operation.cancelled() => { cancel.cancel(); command.await }
        }
    }

    async fn cancel_request(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
        id: String,
    ) -> Result<bool, SessionError> {
        let session = accessor.with(|mut access| {
            let store = access.get();
            operation(store, &context)?;
            session(store, &handle)
        })?;
        session.cancel_request(&id).await
    }

    async fn read_messages(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
        selection: wit::MessageSelection,
    ) -> Result<wit::MessagePage, SessionError> {
        let session = accessor.with(|mut access| {
            let store = access.get();
            operation(store, &context)?;
            session(store, &handle)
        })?;
        session.read_messages(selection).await
    }

    async fn context_snapshot(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
        selection: wit::ContextSelection,
    ) -> Result<wit::ContextSnapshot, SessionError> {
        let session = accessor.with(|mut access| {
            let store = access.get();
            operation(store, &context)?;
            session(store, &handle)
        })?;
        session.context_snapshot(selection).await
    }

    async fn attach_mcp(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
        servers: Vec<wit::McpServer>,
    ) -> Result<Resource<wit::McpAttachment>, SessionError> {
        let cancel = tokio_util::sync::CancellationToken::new();
        let _cancel_on_drop = cancel.clone().drop_guard();
        let (reply, claimed) = accessor.with(|mut access| {
            let store = access.get();
            let session = session(store, &handle)?;
            let operation = operation(store, &context)?;
            let (sender, reply) = tokio::sync::oneshot::channel();
            let (claimed, claim) = tokio::sync::oneshot::channel();
            // Register ownership before admission can spawn work. Driver retirement
            // drains this same JoinSet after dropping guest callbacks/their replies.
            store.track_retirement(async move {
                let admission = session.attach_mcp(servers, cancel.clone());
                tokio::pin!(admission);
                let result = tokio::select! {
                    result = &mut admission => result,
                    () = operation.cancelled() => {
                        cancel.cancel();
                        admission.await
                    }
                };
                let _ = sender.send(result.clone());
                if claim.await.is_ok() {
                    return Ok(());
                }
                match result {
                    Ok(Some(attachment)) => {
                        attachment.close().await.map_err(|error| error.message())
                    }
                    Ok(None) => Ok(()),
                    Err(error) => Err(error.message()),
                }
            });
            Ok::<_, SessionError>((reply, claimed))
        })?;
        let result = reply
            .await
            .map_err(|_| SessionError::Failed("MCP admission completion was lost".into()))?;
        accessor.with(|mut access| {
            let store = access.get();
            operation(store, &context)?;
            let attachment = match result {
                Ok(Some(attachment)) => attachment,
                other => {
                    let _ = claimed.send(());
                    return Err(other.err().unwrap_or(SessionError::Cancelled));
                }
            };
            let rep = store.next_session_rep;
            store.next_session_rep = rep
                .checked_add(1)
                .ok_or_else(|| SessionError::Failed("MCP identity exhausted".into()))?;
            store.mcp_attachments.insert(rep, attachment);
            // No await separates publication and acknowledgment. If the hostcall
            // vanished beforehand, its unclaimed result is closed by the owned task.
            let _ = claimed.send(());
            Ok(Resource::new_own(rep))
        })
    }

    async fn decide_plan(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
        plan_id: String,
        decision: wit::PlanDecision,
    ) -> Result<Option<String>, SessionError> {
        let session = accessor.with(|mut access| {
            let store = access.get();
            operation(store, &context)?;
            session(store, &handle)
        })?;
        session.decide_plan(plan_id, decision).await
    }

    async fn change_goal(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
        change: wit::GoalChange,
    ) -> Result<Option<String>, SessionError> {
        let session = accessor.with(|mut access| {
            let store = access.get();
            operation(store, &context)?;
            session(store, &handle)
        })?;
        session.change_goal(change).await
    }
    async fn snapshot(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
    ) -> Result<wit::Snapshot, SessionError> {
        let (session, executing) = accessor.with(|mut access| {
            let store = access.get();
            Ok::<_, SessionError>((session(store, &handle)?, executing_mode(store, &context)?))
        })?;
        let mut snapshot = session.snapshot().await?;
        project_executing_mode(&snapshot.info.id, &mut snapshot.configuration, executing);
        mimir_types::metrics::PLUGIN_SNAPSHOTS.increment();
        mimir_types::metrics::PLUGIN_SNAPSHOT_MESSAGES.add(snapshot.messages.len());
        Ok(snapshot)
    }
    async fn status(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
    ) -> Result<wit::SessionStatus, SessionError> {
        let (session, executing) = accessor.with(|mut access| {
            let store = access.get();
            Ok::<_, SessionError>((session(store, &handle)?, executing_mode(store, &context)?))
        })?;
        let mut status = session.status().await?;
        project_executing_mode(&status.info.id, &mut status.configuration, executing);
        Ok(status)
    }
    fn subscribe(
        access: Access<GuestStore>,
        handle: Resource<wit::Session>,
    ) -> Result<StreamReader<wit::Event>, SessionError> {
        subscribe(access, &handle, wit::EventDetail::Full)
    }
    fn subscribe_detail(
        access: Access<GuestStore>,
        handle: Resource<wit::Session>,
        detail: wit::EventDetail,
    ) -> Result<StreamReader<wit::Event>, SessionError> {
        subscribe(access, &handle, detail)
    }
    async fn prompt(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
        input: wit::Input,
        delivery: wit::Delivery,
    ) -> Result<String, SessionError> {
        let session = accessor.with(|mut access| {
            let store = access.get();
            operation(store, &context)?;
            session(store, &handle)
        })?;
        session.prompt(input, delivery).await
    }
    async fn configure(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
        change: wit::ConfigurationChange,
    ) -> Result<wit::Configuration, SessionError> {
        let session = accessor.with(|mut access| {
            let store = access.get();
            operation(store, &context)?;
            session(store, &handle)
        })?;
        session.configure(change).await
    }
}

impl wit::HostMcpAttachment for GuestStore {
    fn drop(&mut self, handle: Resource<wit::McpAttachment>) -> wasmtime::Result<()> {
        let attachment = self
            .mcp_attachments
            .remove(&handle.rep())
            .ok_or_else(|| wasmtime::Error::msg("MCP attachment has been released"))?;
        self.retirements
            .spawn(async move { attachment.close().await.map_err(|error| error.message()) });
        Ok(())
    }
}

impl wit::HostMcpAttachmentWithStore<GuestStore> for HasSelf<GuestStore> {
    async fn close(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::McpAttachment>,
    ) -> Result<(), SessionError> {
        let attachment = accessor.with(|mut access| {
            access
                .get()
                .mcp_attachments
                .get(&handle.rep())
                .cloned()
                .ok_or(SessionError::Closed)
        })?;
        attachment.close().await
    }
}

#[cfg(test)]
#[path = "sessions_mode_tests.rs"]
mod tests;
