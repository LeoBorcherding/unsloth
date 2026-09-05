//! Tools host interface.

use super::{
    Arc, AtomicBool, Future, GuestAgentInterceptorCallback, GuestInterceptor, GuestStore, Mutex,
    Pin, Resource, ServiceKey, agent_types, bindings, tool_catalog,
};

impl bindings::mimir::plugin_runtime::tool_catalog::Host for GuestStore {
    fn suppress(&mut self, name: String) -> Result<(), String> {
        let activation = self.activation();
        if activation.publication.load(super::Ordering::Acquire) {
            return Err("tool suppression is only available during activation".into());
        }
        let catalog = activation
            .tool_catalog
            .as_ref()
            .ok_or_else(|| "Tool Catalog service is unavailable".to_string())?
            .catalog
            .clone();
        let owner = activation.tool_owner();
        let mut ledger = activation
            .recovery_ledger
            .lock()
            .map_err(|_| "guest recovery ledger is unavailable")?;
        let suppression = catalog
            .suppress(owner.clone(), name, Some(activation.publication.clone()))
            .map_err(|error| error.to_string())?;
        let generation = suppression.generation();
        ledger.push(
            format!("tool suppression {generation}"),
            move || async move {
                catalog
                    .withdraw_suppression(&owner, generation)
                    .await
                    .map_err(|error| error.to_string())
            },
        );
        Ok(())
    }

    fn inspect(&mut self, name: String) -> Option<tool_catalog::Inspection> {
        let activation = self.activation();
        let inspection = activation
            .tool_catalog
            .as_ref()
            .and_then(|service| service.catalog.inspect(&name));
        activation
            .tool_checks
            .lock()
            .expect("guest Tool Catalog checks are available")
            .push((
                name,
                inspection
                    .as_ref()
                    .map(mimir_tools::ToolInspection::generation),
            ));
        inspection.map(|inspection| tool_catalog::Inspection {
            generation: inspection.generation().get(),
        })
    }

    fn add(
        &mut self,
        callback: Resource<bindings::mimir::plugin_runtime::callback_handlers::AgentInterceptor>,
        descriptor: tool_catalog::Descriptor,
    ) -> Result<(), String> {
        self.agent_callback_id(&callback)?;
        self.require_interceptor_export(agent_types::Point::ToolExecution)?;
        self.stage_tool(
            GuestAgentInterceptorCallback(callback.rep()),
            descriptor,
            None,
            false,
        )
    }

    fn takeover(
        &mut self,
        expected_generation: u64,
        callback: Resource<bindings::mimir::plugin_runtime::callback_handlers::AgentInterceptor>,
        descriptor: tool_catalog::Descriptor,
        pin_predecessor: bool,
    ) -> Result<(), String> {
        self.agent_callback_id(&callback)?;
        self.require_interceptor_export(agent_types::Point::ToolExecution)?;
        self.stage_tool(
            GuestAgentInterceptorCallback(callback.rep()),
            descriptor,
            Some(mimir_tools::ToolGeneration::from_raw(expected_generation)),
            pin_predecessor,
        )
    }

    fn snapshot_current(
        &mut self,
        context: super::CallContext,
    ) -> Result<Resource<tool_catalog::Snapshot>, String> {
        let tool_context = self
            .call_context(&context)?
            .tool_context
            .clone()
            .ok_or_else(|| "Tool Catalog snapshots require a tool operation context".to_string())?;
        let snapshot = self
            .activation()
            .tool_catalog
            .as_ref()
            .ok_or_else(|| "Tool Catalog service is unavailable".to_string())?
            .catalog
            .view()
            .snapshot();
        let rep = self.next_tool_snapshot_rep;
        self.next_tool_snapshot_rep = rep
            .checked_add(1)
            .ok_or_else(|| "snapshot identity exhausted".to_string())?;
        self.tool_snapshots
            .insert(rep, (context.rep(), snapshot, tool_context));
        Ok(Resource::new_own(rep))
    }

    fn pinned_predecessor(
        &mut self,
        context: super::CallContext,
    ) -> Result<Option<Resource<tool_catalog::Predecessor>>, String> {
        let tool_context = self
            .call_context(&context)?
            .tool_context
            .clone()
            .ok_or_else(|| "predecessors require a tool operation context".to_string())?;
        let Some(predecessor) = tool_context.extensions.get::<mimir_tools::PinnedTool>() else {
            return Ok(None);
        };
        let rep = self.next_tool_predecessor_rep;
        self.next_tool_predecessor_rep = rep
            .checked_add(1)
            .ok_or_else(|| "predecessor identity exhausted".to_string())?;
        self.tool_predecessors
            .insert(rep, (context.rep(), (*predecessor).clone(), tool_context));
        Ok(Some(Resource::new_own(rep)))
    }
}

impl bindings::mimir::plugin_runtime::tool_catalog::HostSnapshot for GuestStore {
    fn drop(
        &mut self,
        snapshot: Resource<bindings::mimir::plugin_runtime::tool_catalog::Snapshot>,
    ) -> wasmtime::Result<()> {
        self.tool_snapshots.remove(&snapshot.rep());
        Ok(())
    }
}

impl bindings::mimir::plugin_runtime::tool_catalog::HostPredecessor for GuestStore {
    fn drop(
        &mut self,
        predecessor: Resource<bindings::mimir::plugin_runtime::tool_catalog::Predecessor>,
    ) -> wasmtime::Result<()> {
        self.tool_predecessors.remove(&predecessor.rep());
        Ok(())
    }
}

impl tool_catalog::HostSnapshotWithStore<GuestStore> for wasmtime::component::HasSelf<GuestStore> {
    async fn invoke(
        accessor: &wasmtime::component::Accessor<GuestStore>,
        snapshot: Resource<tool_catalog::Snapshot>,
        name: String,
        input: agent_types::JsonValue,
    ) -> Result<agent_types::ToolResult, String> {
        let (tool, context, invoke) = accessor.with(|mut access| {
            let store = access.get();
            let (_, snapshot, context) = store
                .tool_snapshots
                .get(&snapshot.rep())
                .ok_or_else(|| "unknown or expired tool snapshot".to_string())?;
            let tool = snapshot
                .get(&name)
                .ok_or_else(|| format!("snapshot does not contain tool `{name}`"))?;
            let invoke = store
                .activation()
                .tool_catalog
                .as_ref()
                .ok_or_else(|| "Tool Catalog service is unavailable".to_string())?
                .invoke
                .clone();
            Ok::<_, String>((tool.clone(), context.clone(), invoke))
        })?;
        invoke(tool, input, context).await
    }
}

impl tool_catalog::HostPredecessorWithStore<GuestStore>
    for wasmtime::component::HasSelf<GuestStore>
{
    async fn invoke(
        accessor: &wasmtime::component::Accessor<GuestStore>,
        predecessor: Resource<tool_catalog::Predecessor>,
        input: agent_types::JsonValue,
    ) -> Result<agent_types::ToolResult, String> {
        let (tool, context, invoke) = accessor.with(|mut access| {
            let store = access.get();
            let (_, tool, context) = store
                .tool_predecessors
                .get(&predecessor.rep())
                .ok_or_else(|| "unknown or expired predecessor".to_string())?;
            let invoke = store
                .activation()
                .tool_catalog
                .as_ref()
                .ok_or_else(|| "Tool Catalog service is unavailable".to_string())?
                .invoke
                .clone();
            Ok::<_, String>((tool.clone(), context.clone(), invoke))
        })?;
        invoke(tool, input, context).await
    }
}

/// Session service through which guest adapters become ordinary catalog Tools.
pub const TOOL_CATALOG_SERVICE: ServiceKey<ToolCatalogService> =
    ServiceKey::new("mimir.tools.catalog");

/// Carrier-neutral guest descriptor presented to the host Tool Catalog adapter.
#[derive(Clone)]
pub struct ToolCatalogDescriptor {
    pub name: String,
    pub summary: String,
    pub usage: String,
    pub input_schema: agent_types::JsonValue,
    pub examples: Vec<String>,
    pub recovery: String,
    pub permission_level: mimir_tools::PermissionLevel,
    pub use_scope: mimir_tools::ToolUseScope,
    pub presentation: agent_types::JsonValue,
}

pub struct ToolCatalogMutation {
    pub callback: GuestAgentInterceptorCallback,
    pub descriptor: ToolCatalogDescriptor,
    pub expected: Option<mimir_tools::ToolGeneration>,
    pub pin_predecessor: bool,
    pub predecessor: Arc<Mutex<Option<mimir_tools::PinnedTool>>>,
}

type ToolBuilder = Arc<
    dyn Fn(
            ToolCatalogMutation,
            GuestInterceptor,
            mimir_runtime::UseGate,
            Arc<AtomicBool>,
        ) -> Result<
            (
                Arc<dyn mimir_tools::Tool>,
                Arc<Mutex<Option<mimir_tools::PinnedTool>>>,
            ),
            String,
        > + Send
        + Sync,
>;
type ToolInvoker = Arc<
    dyn Fn(
            mimir_tools::PinnedTool,
            agent_types::JsonValue,
            mimir_tools::ToolContext,
        ) -> Pin<
            Box<dyn Future<Output = Result<agent_types::ToolResult, String>> + Send + 'static>,
        > + Send
        + Sync,
>;

#[derive(Clone)]
pub struct ToolCatalogService {
    catalog: mimir_tools::ToolCatalog,
    build: ToolBuilder,
    pub(super) invoke: ToolInvoker,
}

impl std::fmt::Debug for ToolCatalogService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ToolCatalogService")
            .finish_non_exhaustive()
    }
}

impl ToolCatalogService {
    #[must_use]
    pub fn new<B, I, Fut>(catalog: mimir_tools::ToolCatalog, build: B, invoke: I) -> Self
    where
        B: Fn(
                ToolCatalogMutation,
                GuestInterceptor,
                mimir_runtime::UseGate,
                Arc<AtomicBool>,
            ) -> Result<
                (
                    Arc<dyn mimir_tools::Tool>,
                    Arc<Mutex<Option<mimir_tools::PinnedTool>>>,
                ),
                String,
            > + Send
            + Sync
            + 'static,
        I: Fn(mimir_tools::PinnedTool, agent_types::JsonValue, mimir_tools::ToolContext) -> Fut
            + Send
            + Sync
            + 'static,
        Fut: Future<Output = Result<agent_types::ToolResult, String>> + Send + 'static,
    {
        Self {
            catalog,
            build: Arc::new(build),
            invoke: Arc::new(move |tool, input, context| Box::pin(invoke(tool, input, context))),
        }
    }

    #[expect(
        clippy::needless_pass_by_value,
        reason = "the admission boundary accepts owned service and publication snapshots that are cloned into independently retained registrations"
    )]
    pub(super) fn commit(
        &self,
        owner: mimir_tools::ToolOwner,
        mutations: Vec<ToolCatalogMutation>,

        checks: Vec<(String, Option<mimir_tools::ToolGeneration>)>,
        guest: GuestInterceptor,
        gate: mimir_runtime::UseGate,
        publication: Arc<AtomicBool>,
    ) -> Result<Vec<ToolCatalogRegistration>, String> {
        let mut batch = self.catalog.begin_batch(owner);

        for (name, expected) in checks {
            batch.check(name, expected);
        }
        let mut predecessors = Vec::with_capacity(mutations.len());
        for mutation in mutations {
            let expected = mutation.expected;
            let pin_predecessor = mutation.pin_predecessor;
            let (tool, predecessor) = (self.build)(
                mutation,
                guest.clone(),
                gate.clone(),
                Arc::clone(&publication),
            )?;
            match expected {
                Some(expected) => batch.takeover(expected, tool, pin_predecessor),
                None => batch.add(tool),
            }
            .map_err(|error| error.to_string())?;
            predecessors.push(predecessor);
        }
        let committed = batch.commit().map_err(|error| error.to_string())?;
        let mut registrations = Vec::with_capacity(committed.len());
        for (committed, predecessor) in committed.into_iter().zip(predecessors) {
            let (contribution, pin) = committed.into_parts();
            *predecessor
                .lock()
                .map_err(|_| "guest predecessor pin is unavailable".to_string())? = pin;
            registrations.push(ToolCatalogRegistration {
                catalog: self.catalog.clone(),
                contribution: Some(contribution),
            });
        }
        Ok(registrations)
    }
}

pub struct ToolCatalogRegistration {
    catalog: mimir_tools::ToolCatalog,
    contribution: Option<mimir_tools::ToolContribution>,
}

impl ToolCatalogRegistration {
    #[must_use]
    ///
    /// # Panics
    ///
    /// Panics if the live registration has already lost its contribution, indicating a registration lifecycle violation.
    pub fn generation(&self) -> u64 {
        self.contribution
            .as_ref()
            .expect("live tool registration has a contribution")
            .generation()
            .get()
    }

    pub(super) async fn retire(mut self) -> Result<(), String> {
        let contribution = self
            .contribution
            .take()
            .expect("tool registration retires exactly once");
        self.catalog
            .withdraw(contribution.owner(), contribution.generation())
            .await
            .map_err(|error| error.to_string())
    }
}
