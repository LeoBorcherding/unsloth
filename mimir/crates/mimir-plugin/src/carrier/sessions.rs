//! Session resources carry live attachments across guest callbacks.

use std::sync::Arc;

use wasmtime::component::{Access, Accessor, HasSelf, Resource, StreamReader};

use super::{CallContext, GuestStore, bindings::mimir::plugin_runtime::session_control as wit};
use crate::{foundation::OperationContext, session_control::PluginSession};

fn operation(store: &GuestStore, context: &CallContext) -> Result<OperationContext, String> {
    let operation = store.call_context(context)?.operation.clone();
    if operation.is_cancelled() {
        return Err("session operation cancelled".into());
    }
    Ok(operation)
}

fn session(
    store: &GuestStore,
    handle: &Resource<wit::Session>,
) -> Result<Arc<dyn PluginSession>, String> {
    store
        .session_handles
        .get(&handle.rep())
        .cloned()
        .ok_or_else(|| "session attachment has been released".into())
}

fn attach(
    store: &mut GuestStore,
    session: Arc<dyn PluginSession>,
) -> Result<Resource<wit::Session>, String> {
    let rep = store.next_session_rep;
    store.next_session_rep = rep
        .checked_add(1)
        .ok_or("session attachment identity exhausted")?;
    store.session_handles.insert(rep, session);
    Ok(Resource::new_own(rep))
}

impl wit::Host for GuestStore {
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
    ) -> Result<wit::SessionPage, String> {
        let service = accessor.with(|mut access| {
            let store = access.get();
            operation(store, &context)?;
            Ok::<_, String>(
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
    ) -> Result<Resource<wit::Session>, String> {
        let (service, operation) = accessor.with(|mut access| {
            let store = access.get();
            let operation = operation(store, &context)?;
            Ok::<_, String>((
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
            return Err("session creation cancelled".into());
        }
        accessor.with(|mut access| attach(access.get(), session))
    }

    async fn open(
        accessor: &Accessor<GuestStore>,
        context: CallContext,
        id: String,
    ) -> Result<Resource<wit::Session>, String> {
        let (service, operation) = accessor.with(|mut access| {
            let store = access.get();
            let operation = operation(store, &context)?;
            Ok::<_, String>((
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
            return Err("session opening cancelled".into());
        }
        accessor.with(|mut access| attach(access.get(), session))
    }
}

impl wit::HostSession for GuestStore {
    fn steer(&mut self, handle: Resource<wit::Session>, text: String) -> Result<(), String> {
        session(self, &handle)?.steer(text)
    }
    fn answer(
        &mut self,
        handle: Resource<wit::Session>,
        request_id: String,
        answers: Vec<wit::Answer>,
    ) -> Result<(), String> {
        session(self, &handle)?.answer(&request_id, answers)
    }
    fn cancel(&mut self, handle: Resource<wit::Session>) {
        if let Ok(session) = session(self, &handle) {
            session.cancel();
        }
    }
    fn drop(&mut self, handle: Resource<wit::Session>) -> wasmtime::Result<()> {
        let session = self
            .session_handles
            .remove(&handle.rep())
            .ok_or_else(|| wasmtime::Error::msg("session attachment has been released"))?;
        while let Some(result) = self.dropped_sessions.try_join_next() {
            match result {
                Ok(Ok(())) => {}
                Ok(Err(error)) => self.session_cleanup_errors.push(error),
                Err(error) => self
                    .session_cleanup_errors
                    .push(format!("session cleanup failed: {error}")),
            }
        }
        self.dropped_sessions.spawn(session.release());
        Ok(())
    }
}

impl wit::HostSessionWithStore<GuestStore> for HasSelf<GuestStore> {
    async fn decide_plan(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
        plan_id: String,
        decision: wit::PlanDecision,
    ) -> Result<Option<String>, String> {
        let session = accessor.with(|mut access| {
            let store = access.get();
            operation(store, &context)?;
            session(store, &handle)
        })?;
        session.decide_plan(plan_id, decision).await
    }
    async fn snapshot(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
    ) -> Result<wit::Snapshot, String> {
        let session = accessor.with(|mut access| {
            let store = access.get();
            operation(store, &context)?;
            session(store, &handle)
        })?;
        session.snapshot().await
    }
    fn subscribe(
        mut access: Access<GuestStore>,
        handle: Resource<wit::Session>,
    ) -> Result<StreamReader<wit::Event>, String> {
        let events = session(access.get(), &handle)?.subscribe()?;
        StreamReader::new(&mut access, super::stream::Events(events))
            .map_err(|error| error.to_string())
    }
    async fn prompt(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
        input: wit::Input,
        delivery: wit::Delivery,
    ) -> Result<String, String> {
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
    ) -> Result<wit::Configuration, String> {
        let session = accessor.with(|mut access| {
            let store = access.get();
            operation(store, &context)?;
            session(store, &handle)
        })?;
        session.configure(change).await
    }
}
