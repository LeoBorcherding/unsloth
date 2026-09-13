//! Callback-scoped tool snapshots, independent of contribution registration.

use std::{future::Future, pin::Pin, sync::Arc};
use wasmtime::component::{Accessor, HasSelf, Resource};

use super::{
    CallContext, GuestStore, agent_types as types,
    bindings::mimir::{sessions::session_control, tools::tool_invocation as wit},
};

type Invoke = dyn Fn(
        mimir_tools::PinnedTool,
        types::JsonValue,
        mimir_tools::ToolContext,
    ) -> Pin<Box<dyn Future<Output = Result<types::ToolResult, String>> + Send>>
    + Send
    + Sync;

/// Context inherited by a tool snapshot acquired on an owned session.
pub struct ToolCallContext {
    pub plugin_id: String,
    pub command_invocation: Option<Arc<str>>,
    pub cancellation: tokio_util::sync::CancellationToken,
    pub deadline: Option<tokio::time::Instant>,
    pub parent: Option<mimir_tools::ToolContext>,
}

/// One pinned catalog and its session's existing invocation path.
#[derive(Clone)]
pub struct ToolInvocation {
    snapshot: mimir_tools::ToolCatalogSnapshot,
    definitions: Vec<types::ToolDefinition>,
    context: mimir_tools::ToolContext,
    invoke: Arc<Invoke>,
}

impl ToolInvocation {
    pub fn new<F, Fut>(
        snapshot: mimir_tools::ToolCatalogSnapshot,
        definitions: Vec<types::ToolDefinition>,
        context: mimir_tools::ToolContext,
        invoke: F,
    ) -> Self
    where
        F: Fn(mimir_tools::PinnedTool, types::JsonValue, mimir_tools::ToolContext) -> Fut
            + Send
            + Sync
            + 'static,
        Fut: Future<Output = Result<types::ToolResult, String>> + Send + 'static,
    {
        Self {
            snapshot,
            definitions,
            context,
            invoke: Arc::new(move |tool, input, context| Box::pin(invoke(tool, input, context))),
        }
    }
}
fn bounded_output(
    bytes: Vec<u8>,
    stream: mimir_tools::ShellOutputStream,
) -> Result<mimir_tools::ToolUpdate, String> {
    if bytes.len() > 64 * 1024 {
        return Err("tool output exceeds the 64 KiB update limit".into());
    }
    Ok(mimir_tools::ToolUpdate::Output { stream, bytes })
}

impl wit::Host for GuestStore {
    fn report(&mut self, context: CallContext, update: wit::Update) -> Result<(), String> {
        let call = self.call_context(&context)?;
        if !call.operation.allows_tool_updates() {
            return Err("tool updates are only available during tool execution callbacks".into());
        }
        if call.operation.is_cancelled() {
            return Err("tool update cancelled".into());
        }
        let tool_context = call
            .tool_context
            .as_ref()
            .ok_or("tool updates require an admitted tool execution context")?;
        if tool_context.cancel_token.is_cancelled()
            || tool_context
                .invocation_deadline
                .is_some_and(|deadline| deadline.remaining().is_zero())
        {
            return Err("tool update cancelled".into());
        }
        let update = match update {
            wit::Update::Progress(text) => {
                if text.len() > 16 * 1024 {
                    return Err("tool progress exceeds the 16 KiB update limit".into());
                }
                mimir_tools::ToolUpdate::Progress(text)
            }
            wit::Update::Stdout(bytes) => {
                bounded_output(bytes, mimir_tools::ShellOutputStream::Stdout)?
            }
            wit::Update::Stderr(bytes) => {
                bounded_output(bytes, mimir_tools::ShellOutputStream::Stderr)?
            }
        };
        tool_context.report(update);
        Ok(())
    }

    fn pinned_predecessor(
        &mut self,
        context: CallContext,
    ) -> Result<Option<Resource<wit::Predecessor>>, String> {
        let call = self.call_context(&context)?;
        let Some(tool_context) = &call.tool_context else {
            return Ok(None);
        };
        let Some(predecessor) = tool_context.extensions.get::<mimir_tools::PinnedTool>() else {
            return Ok(None);
        };
        let invocation = tool_context
            .extensions
            .get::<ToolInvocation>()
            .ok_or("tool invocation is unavailable in this callback")?;
        let rep = self.next_tool_predecessor_rep;
        self.next_tool_predecessor_rep =
            rep.checked_add(1).ok_or("predecessor identity exhausted")?;
        self.tool_predecessors.insert(
            rep,
            (context.rep(), (*predecessor).clone(), (*invocation).clone()),
        );
        Ok(Some(Resource::new_own(rep)))
    }
}

impl wit::HostWithStore<GuestStore> for HasSelf<GuestStore> {
    async fn acquire(
        accessor: &Accessor<GuestStore>,
        context: CallContext,
        target: Option<Resource<session_control::Session>>,
    ) -> Result<Resource<wit::Snapshot>, String> {
        let (operation, call, inherited, target, service) = accessor.with(|mut access| {
            let store = access.get();
            let call = store.call_context(&context)?;
            let inherited = target
                .is_none()
                .then(|| {
                    call.tool_context
                        .as_ref()
                        .and_then(|context| context.extensions.get::<ToolInvocation>())
                })
                .flatten();
            let target = target
                .as_ref()
                .map(|target| {
                    store
                        .session_handles
                        .get(&target.rep())
                        .cloned()
                        .ok_or("session attachment has been released")
                })
                .transpose()?;
            Ok::<_, String>((
                call.operation.clone(),
                call.operation.tool_call(call.tool_context.clone()),
                inherited,
                target,
                store.activation().session_control.clone(),
            ))
        })?;
        if operation.is_cancelled() {
            return Err("tool snapshot cancelled".into());
        }
        let invocation = if let Some(inherited) = inherited {
            (*inherited).clone()
        } else {
            let session = if let Some(target) = target {
                target
            } else {
                let id = operation
                    .snapshot()
                    .session_id
                    .ok_or("tool invocation needs a session; open one and pass it as the target")?;
                service
                    .ok_or("Session Control service is unavailable")?
                    .0
                    .current(&id)?
            };
            session.tools(call).await?
        };
        accessor.with(|mut access| {
            let store = access.get();
            store.call_context(&context)?;
            if operation.is_cancelled() {
                return Err("tool snapshot cancelled".into());
            }
            let rep = store.next_tool_snapshot_rep;
            store.next_tool_snapshot_rep =
                rep.checked_add(1).ok_or("snapshot identity exhausted")?;
            store
                .tool_snapshots
                .insert(rep, (context.rep(), invocation));
            Ok(Resource::new_own(rep))
        })
    }
}

impl wit::HostSnapshot for GuestStore {
    fn list(&mut self, snapshot: Resource<wit::Snapshot>) -> Vec<types::ToolDefinition> {
        self.tool_snapshots
            .get(&snapshot.rep())
            .map_or_else(Vec::new, |(_, snapshot)| snapshot.definitions.clone())
    }
    fn drop(&mut self, snapshot: Resource<wit::Snapshot>) -> wasmtime::Result<()> {
        self.tool_snapshots.remove(&snapshot.rep());
        Ok(())
    }
}
impl wit::HostPredecessor for GuestStore {
    fn drop(&mut self, predecessor: Resource<wit::Predecessor>) -> wasmtime::Result<()> {
        self.tool_predecessors.remove(&predecessor.rep());
        Ok(())
    }
}

impl wit::HostSnapshotWithStore<GuestStore> for HasSelf<GuestStore> {
    async fn invoke(
        accessor: &Accessor<GuestStore>,
        snapshot: Resource<wit::Snapshot>,
        name: String,
        input: types::JsonValue,
    ) -> Result<types::ToolResult, String> {
        let (tool, snapshot, operation) = accessor.with(|mut access| {
            let store = access.get();
            let (call, snapshot) = store
                .tool_snapshots
                .get(&snapshot.rep())
                .ok_or("unknown or expired tool snapshot")?;
            let tool = snapshot
                .snapshot
                .get(&name)
                .ok_or_else(|| format!("snapshot does not contain tool `{name}`"))?
                .clone();
            let operation = store
                .call_contexts
                .get(call)
                .ok_or("tool snapshot callback has ended")?
                .operation
                .clone();
            Ok::<_, String>((tool, snapshot.clone(), operation))
        })?;
        invoke(snapshot, tool, input, operation).await
    }
}
impl wit::HostPredecessorWithStore<GuestStore> for HasSelf<GuestStore> {
    async fn invoke(
        accessor: &Accessor<GuestStore>,
        predecessor: Resource<wit::Predecessor>,
        input: types::JsonValue,
    ) -> Result<types::ToolResult, String> {
        let (tool, snapshot, operation) = accessor.with(|mut access| {
            let store = access.get();
            let (call, tool, snapshot) = store
                .tool_predecessors
                .get(&predecessor.rep())
                .ok_or("unknown or expired predecessor")?;
            let operation = store
                .call_contexts
                .get(call)
                .ok_or("predecessor callback has ended")?
                .operation
                .clone();
            Ok::<_, String>((tool.clone(), snapshot.clone(), operation))
        })?;
        invoke(snapshot, tool, input, operation).await
    }
}

async fn invoke(
    snapshot: ToolInvocation,
    tool: mimir_tools::PinnedTool,
    input: types::JsonValue,
    operation: crate::foundation::OperationContext,
) -> Result<types::ToolResult, String> {
    if operation.is_cancelled() {
        return Err("tool invocation cancelled".into());
    }
    let mut context = snapshot.context;
    context.cancel_token = context.cancel_token.child_token();
    let cancel = context.cancel_token.clone();
    let _cancel_on_drop = cancel.clone().drop_guard();
    let invoke = (snapshot.invoke)(tool, input, context);
    tokio::pin!(invoke);
    tokio::select! {
        result = &mut invoke => result,
        () = operation.cancelled() => { cancel.cancel(); invoke.await }
    }
}

#[cfg(test)]
#[path = "tool_progress_tests.rs"]
mod tests;
