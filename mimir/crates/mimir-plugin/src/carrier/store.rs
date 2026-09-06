use super::{
    AgentInterceptionService, AgentRuntimeService, AtomicBool, AtomicU64, DiagnosticsService,
    GuestInterceptor, GuestLazySkillCallback, GuestModelStreamNext, GuestPromptContributions,
    GuestRecoveryLedger, GuestToolExecutionNext, HumanCommandsService, McpRuntimeService,
    ModelRuntimeService, MountFailure, MountRevision, OwnedProcess, PluginStateService,
    StateCursor, StoreLimits, ToolCatalogService, TuiBrokerService,
};
use super::{
    AgentRun, Arc, GuestAgentInterceptorCallback, GuestHumanCommandCallback, GuestRegistration,
    HashMap, HashSet, HostSystemService, HostSystemState, HumanCommandArgument,
    HumanCommandDescriptor, MAX_CORE_INSTANCES, MAX_LINEAR_MEMORY_BYTES, MAX_MEMORIES,
    MAX_TABLE_ELEMENTS, MAX_TABLES, McpOperation, ModelInference, Mutex, OperationContext,
    OptionalExports, Ordering, Resource, StoreLimitsBuilder, ToolCatalogDescriptor,
    ToolCatalogMutation, agent_types, bindings, human_commands, tool_catalog, tui,
};

impl GuestStore {
    pub(super) fn begin_call(
        &mut self,
        operation: OperationContext,
        tool_context: Option<mimir_tools::ToolContext>,
        model_next: Option<GuestModelStreamNext>,
        tool_next: Option<GuestToolExecutionNext>,
        command_generation: Option<u64>,
    ) -> super::CallContext {
        let rep = self.next_call_context;
        self.next_call_context = rep.checked_add(1).expect("call context identity exhausted");
        self.call_contexts.insert(
            rep,
            GuestCallContext {
                operation,
                tool_context,
                model_next,
                tool_next,
                command_generation,
            },
        );
        Resource::new_borrow(rep)
    }

    pub(super) fn finish_call(&mut self, rep: u32) {
        self.call_contexts.remove(&rep);
        self.tool_snapshots.retain(|_, (owner, _, _)| *owner != rep);
        self.tool_predecessors
            .retain(|_, (owner, _, _)| *owner != rep);
    }

    pub(super) fn call_context(
        &self,
        context: &super::CallContext,
    ) -> Result<&GuestCallContext, String> {
        self.call_contexts
            .get(&context.rep())
            .ok_or_else(|| "call context has expired".into())
    }

    pub(super) fn register_command(
        &mut self,
        callback_resource: GuestHumanCommandCallback,
        descriptor: human_commands::Descriptor,
        expected_generation: Option<u64>,
    ) -> Result<u64, String> {
        let activation = self.activation().clone();
        if expected_generation.is_some_and(|expected| {
            activation
                .command_registrations
                .lock()
                .map_or(true, |registrations| {
                    !registrations
                        .iter()
                        .any(|entry| entry.generation == expected)
                })
        }) {
            return Err(
                "guest command replacement does not own the expected generation".to_string(),
            );
        }
        let descriptor = HumanCommandDescriptor {
            name: descriptor.name,
            description: descriptor.description,
            aliases: descriptor.aliases,
            argument: match descriptor.argument {
                human_commands::Argument::None => HumanCommandArgument::None,
                human_commands::Argument::Optional(hint) => HumanCommandArgument::Optional(hint),
            },
            order: descriptor.order,
        };
        let service = activation
            .human_commands
            .as_ref()
            .ok_or_else(|| "human-commands capability is unavailable".to_string())?
            .clone();
        let callback = activation.interceptor();
        let registration = (service.register)(
            self.plugin_id.clone(),
            activation.activation_id.clone(),
            callback_resource,
            descriptor,
            expected_generation,
            callback,
            activation.gate.clone(),
            Arc::clone(&activation.publication),
        )?;
        let generation = registration.generation();
        let recovery_id = activation
            .recovery_ledger
            .lock()
            .map_err(|_| "guest recovery ledger is unavailable".to_string())?
            .push(
                format!("guest command generation {generation}"),
                move || async move { registration.retire().await },
            );
        activation
            .command_registrations
            .lock()
            .map_err(|_| "guest command registrations are unavailable".to_string())?
            .push(GuestRegistration {
                generation,
                recovery_id,

                _callback_rep: callback_resource.0,
            });
        Ok(generation)
    }

    pub(super) fn stage_tool(
        &mut self,
        callback: GuestAgentInterceptorCallback,
        descriptor: tool_catalog::Descriptor,
        expected: Option<mimir_tools::ToolGeneration>,
        pin_predecessor: bool,
    ) -> Result<(), String> {
        let activation = self.activation();
        if activation.publication.load(Ordering::Acquire) {
            return Err("Tool Catalog mutations are only available during Activation".to_string());
        }
        let descriptor = ToolCatalogDescriptor {
            name: descriptor.name,
            summary: descriptor.summary,
            usage: descriptor.usage,
            input_schema: descriptor.input_schema,
            examples: descriptor.examples,
            recovery: descriptor.recovery,
            permission_level: match descriptor.permission_level {
                tool_catalog::PermissionLevel::None => mimir_tools::PermissionLevel::None,
                tool_catalog::PermissionLevel::ReadOnly => mimir_tools::PermissionLevel::ReadOnly,
                tool_catalog::PermissionLevel::Write => mimir_tools::PermissionLevel::Write,
                tool_catalog::PermissionLevel::Execute => mimir_tools::PermissionLevel::Execute,
            },
            use_scope: match descriptor.use_scope {
                tool_catalog::UseScope::AllModes => mimir_tools::ToolUseScope::AllModes,
                tool_catalog::UseScope::PlanOnly => mimir_tools::ToolUseScope::PlanOnly,
                tool_catalog::UseScope::GoalOnly => mimir_tools::ToolUseScope::GoalOnly,
            },
            presentation: descriptor.presentation,
        };
        let mut mutations = activation
            .tool_mutations
            .lock()
            .map_err(|_| "guest tool mutation set is unavailable".to_string())?;
        if mutations
            .iter()
            .any(|mutation| mutation.descriptor.name == descriptor.name)
        {
            return Err(format!(
                "Activation stages tool `{}` more than once",
                descriptor.name
            ));
        }
        mutations.push(ToolCatalogMutation {
            callback,
            descriptor,
            expected,
            pin_predecessor,
            predecessor: Arc::new(Mutex::new(None)),
        });
        Ok(())
    }
}

impl GuestStore {
    pub(super) fn new(
        plugin_id: String,
        configuration: String,
        activation: Option<GuestActivation>,
    ) -> Self {
        let host_system = activation
            .as_ref()
            .and_then(|activation| {
                activation
                    .host_system
                    .as_ref()
                    .map(|host| host.store_state(&activation.context))
            })
            .transpose()
            .expect("validated Host System configuration")
            .unwrap_or_else(HostSystemState::unavailable);

        Self {
            host_system,
            next_session_rep: 0,
            session_handles: HashMap::new(),
            dropped_sessions: tokio::task::JoinSet::new(),
            session_cleanup_errors: Vec::new(),
            next_service_rep: 0,
            services: HashMap::new(),
            dropped_services: Vec::new(),
            next_process_rep: 0,
            processes: HashMap::new(),
            dropped_processes: Vec::new(),
            next_callback_rep: 0,
            human_callbacks: HashSet::new(),
            tui_resources: tui::Resources::default(),
            lazy_skill_callbacks: HashSet::new(),
            agent_callbacks: HashMap::new(),
            callback_exports: HashSet::new(),

            next_model_inference_rep: 0,
            model_inferences: HashMap::new(),

            dropped_model_inferences: Vec::new(),

            next_mcp_operation_rep: 0,
            mcp_operations: HashMap::new(),
            dropped_mcp_operations: Vec::new(),

            next_agent_run_rep: 0,
            agent_runs: HashMap::new(),
            dropped_agent_runs: Vec::new(),

            next_state_cursor_rep: 0,
            state_cursors: HashMap::new(),

            next_tool_snapshot_rep: 0,
            tool_snapshots: HashMap::new(),
            next_tool_predecessor_rep: 0,
            tool_predecessors: HashMap::new(),
            limits: StoreLimitsBuilder::new()
                .memory_size(MAX_LINEAR_MEMORY_BYTES)
                .table_elements(MAX_TABLE_ELEMENTS)
                .instances(MAX_CORE_INSTANCES)
                .memories(MAX_MEMORIES)
                .tables(MAX_TABLES)
                .trap_on_grow_failure(true)
                .build(),
            plugin_id,
            configuration,
            next_call_context: 0,
            call_contexts: HashMap::new(),

            activation,
        }
    }
    pub(super) fn take_processes(&mut self) -> Vec<OwnedProcess> {
        let mut processes = std::mem::take(&mut self.dropped_processes);
        processes.extend(self.processes.drain().map(|(_, process)| process));
        processes
    }

    pub(super) fn require_interceptor_export(
        &self,
        point: agent_types::Point,
    ) -> Result<(), String> {
        let name = OptionalExports::interceptor_name(point);
        if self.callback_exports.contains(name) {
            Ok(())
        } else {
            Err(format!("registration requires callback export `{name}`"))
        }
    }

    pub(super) fn take_model_inferences(&mut self) -> Vec<ModelInference> {
        let mut inferences = std::mem::take(&mut self.dropped_model_inferences);
        inferences.extend(
            self.model_inferences
                .drain()
                .map(|(_, inference)| inference),
        );
        inferences
    }

    pub(super) fn take_mcp_operations(&mut self) -> Vec<McpOperation> {
        let mut operations = std::mem::take(&mut self.dropped_mcp_operations);
        operations.extend(self.mcp_operations.drain().map(|(_, operation)| operation));
        operations
    }

    pub(super) fn take_agent_runs(&mut self) -> Vec<AgentRun> {
        let mut runs = std::mem::take(&mut self.dropped_agent_runs);
        runs.extend(self.agent_runs.drain().map(|(_, run)| run));
        runs
    }

    pub(super) fn next_callback_rep(&mut self) -> u32 {
        let rep = self.next_callback_rep;
        self.next_callback_rep = self.next_callback_rep.wrapping_add(1);
        rep
    }

    pub(super) fn new_human_callback(
        &mut self,
    ) -> Resource<bindings::mimir::plugin_runtime::callback_handlers::HumanCommand> {
        let rep = self.next_callback_rep();
        self.human_callbacks.insert(rep);
        Resource::new_own(rep)
    }

    pub(super) fn new_lazy_skill_callback(
        &mut self,
    ) -> Resource<bindings::mimir::plugin_runtime::callback_handlers::LazySkill> {
        let rep = self.next_callback_rep();
        self.lazy_skill_callbacks.insert(rep);
        Resource::new_own(rep)
    }

    pub(super) fn new_agent_callback(
        &mut self,
        id: String,
    ) -> Resource<bindings::mimir::plugin_runtime::callback_handlers::AgentInterceptor> {
        let rep = self.next_callback_rep();
        self.agent_callbacks.insert(rep, id);
        Resource::new_own(rep)
    }

    pub(super) fn agent_callback_id(
        &self,
        callback: &Resource<bindings::mimir::plugin_runtime::callback_handlers::AgentInterceptor>,
    ) -> Result<&str, String> {
        self.agent_callbacks
            .get(&callback.rep())
            .map(String::as_str)
            .ok_or_else(|| "unknown Agent Interceptor callback resource".to_string())
    }

    pub(super) fn activation(&self) -> &GuestActivation {
        self.activation
            .as_ref()
            .expect("foundation imports are callable only during activation")
    }
}

pub(crate) struct GuestStore {
    pub(super) next_session_rep: u32,
    pub(super) session_handles: HashMap<u32, Arc<dyn crate::session_control::PluginSession>>,
    pub(super) dropped_sessions: tokio::task::JoinSet<Result<(), String>>,
    pub(super) session_cleanup_errors: Vec<String>,
    pub(super) next_service_rep: u32,
    pub(super) services: HashMap<u32, super::runtime::OwnedService>,
    pub(super) dropped_services: Vec<super::runtime::OwnedService>,
    pub(super) host_system: HostSystemState,
    pub(super) next_process_rep: u32,
    pub(super) processes: HashMap<u32, OwnedProcess>,
    pub(super) dropped_processes: Vec<OwnedProcess>,
    pub(super) next_callback_rep: u32,
    pub(super) human_callbacks: HashSet<u32>,
    pub(super) tui_resources: tui::Resources,
    pub(super) lazy_skill_callbacks: HashSet<u32>,
    pub(super) agent_callbacks: HashMap<u32, String>,
    pub(super) callback_exports: HashSet<&'static str>,

    pub(super) next_model_inference_rep: u32,
    pub(super) model_inferences: HashMap<u32, ModelInference>,

    pub(super) dropped_model_inferences: Vec<ModelInference>,

    pub(super) next_mcp_operation_rep: u32,
    pub(super) mcp_operations: HashMap<u32, McpOperation>,
    pub(super) dropped_mcp_operations: Vec<McpOperation>,

    pub(super) next_agent_run_rep: u32,
    pub(super) agent_runs: HashMap<u32, AgentRun>,
    pub(super) dropped_agent_runs: Vec<AgentRun>,

    pub(super) next_state_cursor_rep: u32,
    pub(super) state_cursors: HashMap<u32, StateCursor>,

    pub(super) next_tool_snapshot_rep: u32,
    pub(super) tool_snapshots: HashMap<
        u32,
        (
            u32,
            mimir_tools::ToolCatalogSnapshot,
            mimir_tools::ToolContext,
        ),
    >,
    pub(super) next_tool_predecessor_rep: u32,
    pub(super) tool_predecessors:
        HashMap<u32, (u32, mimir_tools::PinnedTool, mimir_tools::ToolContext)>,
    pub(super) limits: StoreLimits,
    pub(super) plugin_id: String,
    pub(super) configuration: String,
    pub(super) activation: Option<GuestActivation>,
    next_call_context: u32,
    pub(super) call_contexts: HashMap<u32, GuestCallContext>,
}

#[derive(Clone, Copy, Default)]
pub(super) struct GuestContributionHandlers {
    pub(super) lazy_skill: Option<GuestLazySkillCallback>,
    pub(super) human_command: Option<GuestHumanCommandCallback>,
}

type ToolChecks = Arc<Mutex<Vec<(String, Option<mimir_tools::ToolGeneration>)>>>;

#[derive(Clone)]
pub(super) struct GuestActivation {
    pub(super) prompt_owner: mimir_tools::prompt_context::PromptOwner,
    pub(super) context: OperationContext,
    pub(super) activation_id: String,
    pub(super) runtime: tokio::runtime::Handle,
    pub(super) gate: mimir_runtime::UseGate,
    pub(super) publication: Arc<AtomicBool>,
    pub(super) published: Arc<tokio::sync::Notify>,
    pub(super) service_work: tokio::sync::watch::Sender<usize>,
    pub(super) mount_failure: MountFailure,
    pub(super) revision: Arc<MountRevision>,

    pub(super) diagnostics: Option<DiagnosticsService>,
    pub(super) host_system: Option<HostSystemService>,
    pub(super) model_runtime: Option<ModelRuntimeService>,
    pub(super) session_control: Option<crate::session_control::SessionControlService>,

    pub(super) mcp_runtime: Option<McpRuntimeService>,
    pub(super) tui_broker: Option<TuiBrokerService>,

    pub(super) plugin_state: Option<PluginStateService>,
    pub(super) prompt_context: Option<mimir_tools::prompt_context::PromptContextRegistry>,
    pub(super) prompt_contributions: Arc<Mutex<GuestPromptContributions>>,

    pub(super) contribution_handlers: Arc<Mutex<GuestContributionHandlers>>,

    pub(super) agent_runtime: Option<AgentRuntimeService>,

    pub(super) interception: Option<AgentInterceptionService>,
    pub(super) instance: Arc<Mutex<Option<super::driver::Driver>>>,

    pub(super) next_operation: Arc<AtomicU64>,
    #[cfg(test)]
    pub(super) admitted_interceptions: Arc<super::AtomicUsize>,
    pub(super) recovery_ledger: Arc<Mutex<GuestRecoveryLedger>>,
    pub(super) registered_interception_handlers: Arc<Mutex<HashSet<GuestAgentInterceptorCallback>>>,

    pub(super) human_commands: Option<HumanCommandsService>,
    pub(super) command_registrations: Arc<Mutex<Vec<GuestRegistration>>>,

    pub(super) tool_catalog: Option<ToolCatalogService>,
    pub(super) tool_mutations: Arc<Mutex<Vec<ToolCatalogMutation>>>,

    pub(super) tool_checks: ToolChecks,
}

impl GuestActivation {
    pub(super) fn tool_owner(&self) -> mimir_tools::ToolOwner {
        mimir_tools::ToolOwner::new(format!(
            "mimir.plugin.{}.{}",
            self.context.plugin_id(),
            self.activation_id
        ))
    }

    pub(super) fn interceptor(&self) -> GuestInterceptor {
        GuestInterceptor {
            mount_failure: self.mount_failure.clone(),
            instance: Arc::clone(&self.instance),

            #[cfg(test)]
            admitted_calls: Arc::clone(&self.admitted_interceptions),
        }
    }
}

/// Authority belongs to one invocation, including its downstream continuations.
pub(super) struct GuestCallContext {
    pub(super) operation: OperationContext,
    pub(super) tool_context: Option<mimir_tools::ToolContext>,
    pub(super) model_next: Option<GuestModelStreamNext>,
    pub(super) tool_next: Option<GuestToolExecutionNext>,
    pub(super) command_generation: Option<u64>,
}
