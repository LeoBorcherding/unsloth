use super::{
    AGENT_RUNTIME_SERVICE, ActivationScope, AppliedEffect, Arc, AtomicBool, AtomicU64, AtomicUsize,
    BoxError, Component, ComponentResult, Effect, GuestActivation, GuestComponent,
    GuestContributionHandlers, GuestInstance, GuestLease, GuestPromptContributions,
    GuestRecoveryLedger, GuestRegistration, HOST_SYSTEM_SERVICE, HUMAN_COMMANDS_SERVICE, HashSet,
    HostImport, MCP_RUNTIME_SERVICE, MODEL_RUNTIME_SERVICE, Mutex, OperationContext, Ordering,
    PLUGIN_RUNTIME_SERVICE, PLUGIN_STATE_SERVICE, PROMPT_CONTEXT_SERVICE, TOOL_CATALOG_SERVICE,
    TUI_BROKER_SERVICE, ToolCatalogMutation, async_trait, requirements,
};

#[expect(
    clippy::too_many_lines,
    reason = "the component lifecycle keeps staged effects and their exact inverse recoveries in one activation operation"
)]
#[async_trait]
impl Component for GuestComponent {
    fn spec(&self) -> mimir_runtime::ComponentSpec {
        requirements(&self.imports)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let revision_activation = self.revision.begin_activation();
        let imported = |import| self.imports.contains(&import);
        let prompt_owner = mimir_tools::prompt_context::PromptOwner::guest(
            self.plugin_id.clone(),
            format!(
                "{}:{}:{}",
                self.plugin_id,
                scope.owner(),
                scope.generation()
            ),
        );
        let gate = scope.use_gate().await?;
        let deadline = self
            .activation_timeout
            .map(|timeout| tokio::time::Instant::now() + timeout);
        let needs_host_system = self.imports.iter().copied().any(HostImport::is_host_system);
        let host_system = if needs_host_system {
            Some((*scope.require(HOST_SYSTEM_SERVICE).await?).clone())
        } else {
            None
        };

        let needs_plugin_runtime = imported(HostImport::PluginRuntime);
        let plugin_runtime = if needs_plugin_runtime {
            Some((*scope.require(PLUGIN_RUNTIME_SERVICE).await?).clone())
        } else {
            None
        };
        let operation_context = plugin_runtime.as_ref().map_or_else(
            || {
                OperationContext::activation_identity(
                    &self.plugin_id,
                    scope.owner(),
                    scope.generation(),
                    gate.clone(),
                    deadline,
                )
            },
            |service| {
                service.activation(
                    &self.plugin_id,
                    scope.owner(),
                    scope.generation(),
                    gate.clone(),
                    deadline,
                )
            },
        );
        let diagnostics = needs_plugin_runtime.then(|| {
            plugin_runtime
                .as_ref()
                .expect("Plugin Runtime import has its semantic Service")
                .diagnostics()
        });
        let plugin_state = if imported(HostImport::PluginState) {
            Some((*scope.require(PLUGIN_STATE_SERVICE).await?).clone())
        } else {
            None
        };
        let prompt_context = if imported(HostImport::PromptContext) {
            Some((*scope.require(PROMPT_CONTEXT_SERVICE).await?).clone())
        } else {
            None
        };
        let human_commands = if imported(HostImport::HumanCommands) {
            Some((*scope.require(HUMAN_COMMANDS_SERVICE).await?).clone())
        } else {
            None
        };
        let needs_agent_runtime = imported(HostImport::AgentRuntime)
            || imported(HostImport::SessionObservation)
            || imported(HostImport::AgentInterception);
        let agent_runtime = if needs_agent_runtime {
            Some((*scope.require(AGENT_RUNTIME_SERVICE).await?).clone())
        } else {
            None
        };
        let observation_service = imported(HostImport::SessionObservation).then(|| {
            agent_runtime
                .as_ref()
                .expect("Agent Runtime import has its semantic Service")
                .observations
                .clone()
        });
        let interception_service = imported(HostImport::AgentInterception).then(|| {
            agent_runtime
                .as_ref()
                .expect("Agent Runtime import has its semantic Service")
                .interception
                .clone()
        });
        let tool_catalog = if imported(HostImport::ToolCatalog) {
            Some((*scope.require(TOOL_CATALOG_SERVICE).await?).clone())
        } else {
            None
        };
        let model_runtime = if imported(HostImport::ModelRuntime) {
            Some((*scope.require(MODEL_RUNTIME_SERVICE).await?).clone())
        } else {
            None
        };

        let mcp_runtime = if imported(HostImport::McpRuntime) {
            Some((*scope.require(MCP_RUNTIME_SERVICE).await?).clone())
        } else {
            None
        };

        let tui_broker = if imported(HostImport::TuiBroker) {
            Some((*scope.require(TUI_BROKER_SERVICE).await?).clone())
        } else {
            None
        };
        let activation_id = format!("{}:{}", scope.owner(), scope.generation());
        let recovery_ledger = Arc::new(Mutex::new(GuestRecoveryLedger::default()));
        let registered_interception_handlers = Arc::new(Mutex::new(HashSet::new()));
        let publication = Arc::new(AtomicBool::new(false));
        if let Some(registry) = &prompt_context {
            registry.begin_activation(prompt_owner.clone(), Arc::clone(&publication));
        }
        let current_model_response_stream_next = Arc::new(Mutex::new(None));
        let current_tool_execution_next = Arc::new(Mutex::new(None));
        let prompt_contributions = Arc::new(Mutex::new(GuestPromptContributions::default()));
        let command_registrations = Arc::new(Mutex::new(Vec::<GuestRegistration>::new()));
        let tool_mutations = Arc::new(Mutex::new(Vec::<ToolCatalogMutation>::new()));

        let tool_checks = Arc::new(Mutex::new(Vec::new()));
        if let Some(host_system) = host_system.as_ref() {
            host_system.emit_recovery_boundary(&operation_context);
        }

        let activation = Some(GuestActivation {
            prompt_owner: prompt_owner.clone(),
            context: operation_context,
            activation_id: activation_id.clone(),
            runtime: tokio::runtime::Handle::current(),
            gate: gate.clone(),
            publication: Arc::clone(&publication),
            mount_failure: self.mount_failure.clone(),
            revision: Arc::clone(&self.revision),

            current_observation: Arc::new(Mutex::new(None)),
            host_system,
            diagnostics,
            plugin_state,

            model_runtime,

            mcp_runtime,

            tui_broker,
            prompt_context: prompt_context.clone(),
            prompt_contributions,

            agent_runtime,

            interception: interception_service,
            instance: Arc::clone(&self.instance),
            admission: Arc::clone(&self.admission),

            actor_queue: Arc::clone(&self.actor_queue),
            next_operation: Arc::new(AtomicU64::new(1)),
            interrupt: self.interrupt.clone(),
            #[cfg(test)]
            admitted_interceptions: Arc::clone(&self.admitted_interceptions),
            recovery_ledger: Arc::clone(&recovery_ledger),
            registered_interception_handlers,
            current_model_response_stream_next,
            current_tool_execution_next,

            human_commands,

            contribution_handlers: Arc::new(Mutex::new(GuestContributionHandlers::default())),
            command_registrations: Arc::clone(&command_registrations),

            tool_catalog,
            tool_mutations: Arc::clone(&tool_mutations),

            tool_checks: Arc::clone(&tool_checks),
            current_tool_context: Arc::new(Mutex::new(None)),

            active_callbacks: Arc::new(AtomicUsize::new(0)),
        });

        let committed_activation = activation.clone();

        let instance = self.instance.clone();
        let factory = self.factory.clone();
        let configuration = self.configuration.clone();
        let interrupt = self.interrupt.clone();
        let guest = scope
            .install(Effect::new(move |_| async move {
                let instance_for_recovery = instance.clone();
                Ok(AppliedEffect::new(
                    GuestLease {
                        instance,
                        factory,
                        configuration,
                        interrupt,
                    },
                    move || async move {
                        let mut errors = Vec::new();

                        let model_inferences =
                            if let Ok(mut instance) = instance_for_recovery.lock() {
                                instance
                                    .as_mut()
                                    .map_or_else(Vec::new, GuestInstance::take_model_inferences)
                            } else {
                                errors.push("guest instance teardown is unavailable".to_string());
                                Vec::new()
                            };
                        for inference in &model_inferences {
                            inference.shutdown().await;
                        }
                        drop(model_inferences);

                        let mcp_operations = if let Ok(mut instance) = instance_for_recovery.lock()
                        {
                            instance
                                .as_mut()
                                .map_or_else(Vec::new, GuestInstance::take_mcp_operations)
                        } else {
                            errors.push("guest instance teardown is unavailable".to_string());
                            Vec::new()
                        };
                        for operation in &mcp_operations {
                            operation.shutdown().await;
                        }
                        drop(mcp_operations);

                        let agent_runs = if let Ok(mut instance) = instance_for_recovery.lock() {
                            instance
                                .as_mut()
                                .map_or_else(Vec::new, GuestInstance::take_agent_runs)
                        } else {
                            errors.push("guest instance teardown is unavailable".to_string());
                            Vec::new()
                        };
                        for run in &agent_runs {
                            if let Err(error) = run.shutdown().await {
                                errors.push(error);
                            }
                        }
                        drop(agent_runs);

                        let mut recoveries = if let Ok(mut ledger) = recovery_ledger.lock() {
                            std::mem::take(&mut ledger.entries)
                        } else {
                            errors.push("guest recovery ledger is unavailable".to_string());
                            Vec::new()
                        };
                        while let Some(recovery) = recoveries.pop() {
                            if let Err(error) = recovery.recover().await {
                                errors.push(error);
                            }
                        }

                        match instance_for_recovery.lock() {
                            Ok(mut instance) => {
                                if let Some(guest) = instance.as_mut() {
                                    errors.extend(guest.shutdown_host_resources());
                                }
                                instance.take();
                            }
                            Err(_) => {
                                errors.push("guest instance teardown is unavailable".to_string());
                            }
                        }

                        if errors.is_empty() {
                            Ok(())
                        } else {
                            Err(Box::new(std::io::Error::other(errors.join("; "))) as BoxError)
                        }
                    },
                ))
            }))
            .await?;
        let call = gate.acquire()?;
        guest.interrupt.prepare();
        let cancellation = guest.interrupt.clone();
        let mut execution = tokio::task::spawn_blocking(move || {
            let _call = call;
            guest.ensure_instance(activation.clone())?;
            if let Some(activation) = activation {
                guest.prepare(activation)?;
            }
            guest.activate()
        });
        let outcome = if let Some(deadline) = deadline {
            tokio::select! {
                biased;
                outcome = &mut execution => outcome,
                () = scope.cancelled() => {
                    cancellation.interrupt();
                    execution.await
                }
                () = tokio::time::sleep_until(deadline) => {
                    cancellation.interrupt();
                    let _ = execution.await;
                    Ok(Err(Box::new(std::io::Error::other(
                        "guest activation deadline exceeded",
                    )) as BoxError))
                }
            }
        } else {
            tokio::select! {
                biased;
                outcome = &mut execution => outcome,
                () = scope.cancelled() => {
                    cancellation.interrupt();
                    execution.await
                }
            }
        };
        let activation_outcome = match outcome {
            Ok(outcome) => outcome,
            Err(error) => Err(Box::new(std::io::Error::other(format!(
                "guest activation task failed: {error}"
            ))) as BoxError),
        };
        if let Some(registry) = &prompt_context {
            registry.end_activation(&prompt_owner);
        }

        activation_outcome?;

        if let Some(activation) = committed_activation
            && let Some(service) = &activation.tool_catalog
        {
            let mutations =
                std::mem::take(&mut *activation.tool_mutations.lock().map_err(|_| {
                    Box::new(std::io::Error::other(
                        "guest tool mutation set is unavailable",
                    )) as BoxError
                })?);

            let checks = std::mem::take(&mut *activation.tool_checks.lock().map_err(|_| {
                Box::new(std::io::Error::other(
                    "guest Tool Catalog checks are unavailable",
                )) as BoxError
            })?);
            let owner = mimir_tools::ToolOwner::new(format!(
                "mimir.plugin.{}.{}",
                self.plugin_id, activation.activation_id
            ));
            let registrations = service
                .commit(
                    owner,
                    mutations,
                    checks,
                    activation.interceptor(),
                    activation.gate.clone(),
                    Arc::clone(&activation.publication),
                )
                .map_err(|error| Box::new(std::io::Error::other(error)) as BoxError)?;
            let mut ledger = activation.recovery_ledger.lock().map_err(|_| {
                Box::new(std::io::Error::other(
                    "guest recovery ledger is unavailable",
                )) as BoxError
            })?;
            for registration in registrations {
                let generation = registration.generation();
                ledger.push(
                    format!("guest tool generation {generation}"),
                    move || async move { registration.retire().await },
                );
            }
        }

        if let Some(service) = observation_service {
            let plugin_id = self.plugin_id.clone();
            let activation = activation_id;
            let observer = self
                .observer
                .clone()
                .expect("observation capability has a guest observer");
            scope
                .install(Effect::new(move |_| async move {
                    let registration = service
                        .register(plugin_id, activation, observer)
                        .map_err(|error| Box::new(std::io::Error::other(error)) as BoxError)?;
                    Ok(AppliedEffect::new((), move || async move {
                        registration
                            .retire()
                            .await
                            .map_err(|error| Box::new(std::io::Error::other(error)) as BoxError)
                    }))
                }))
                .await?;
        }
        publication.store(true, Ordering::Release);

        revision_activation.succeed();

        Ok(())
    }
}
