//! Tools host interface.

use super::{
    Arc, AtomicBool, GuestAgentInterceptorCallback, GuestInterceptor, GuestStore, Mutex, Resource,
    ServiceKey, agent_types, bindings, tool_catalog,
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
}

/// Session service through which guest adapters become ordinary catalog Tools.
pub const TOOL_CATALOG_SERVICE: ServiceKey<ToolCatalogService> =
    ServiceKey::new("mimir.tools.catalog");

pub use tool_catalog::Descriptor as ToolCatalogDescriptor;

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
#[derive(Clone)]
pub struct ToolCatalogService {
    catalog: mimir_tools::ToolCatalog,
    build: ToolBuilder,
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
    pub fn new<B>(catalog: mimir_tools::ToolCatalog, build: B) -> Self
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
    {
        Self {
            catalog,
            build: Arc::new(build),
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
                contribution,
            });
        }
        Ok(registrations)
    }
}

pub struct ToolCatalogRegistration {
    catalog: mimir_tools::ToolCatalog,
    contribution: mimir_tools::ToolContribution,
}

impl ToolCatalogRegistration {
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.contribution.generation().get()
    }

    pub(super) async fn retire(self) -> Result<(), String> {
        let contribution = self.contribution;
        self.catalog
            .withdraw(contribution.owner(), contribution.generation())
            .await
            .map_err(|error| error.to_string())
    }
}
