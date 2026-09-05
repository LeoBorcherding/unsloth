use super::{
    Arc, GuestActivationGuard, GuestAgentInterceptorCallback, GuestCallCompletion, GuestCallGuard,
    GuestCallWorkerGuard, GuestCallbackGuard, GuestHumanCommandCallback, GuestInterceptor,
    GuestInvocation, GuestLazySkillCallback, GuestModelStreamNext, GuestStore,
    GuestToolExecutionNext, OptionalExports, Ordering, Resource, Store, agent_types, bindings,
    human_command_handler, prompt_context_handler,
};

impl GuestInterceptor {
    #[cfg(test)]
    pub(crate) fn admitted_call_count(&self) -> usize {
        self.admitted_calls.load(Ordering::SeqCst)
    }

    #[cfg(test)]
    pub(crate) fn available_actor_slots(&self) -> usize {
        self.actor_queue.available_permits()
    }

    /// Interrupts the currently admitted guest callback, if any.
    pub fn interrupt_call(&self) {
        self.interrupt.interrupt();
    }

    ///
    /// # Errors
    ///
    /// Returns an error if guest retirement cannot complete successfully.
    pub async fn retire(&self) -> Result<(), String> {
        let _admission = self.admission.lock().await;
        self.instance
            .lock()
            .map_err(|_| "guest instance is unavailable".to_string())?
            .take();
        Ok(())
    }

    pub(super) fn invoke<T>(
        &self,
        point: &'static str,
        model_next: Option<GuestModelStreamNext>,
        tool_next: Option<GuestToolExecutionNext>,
        tool_context: Option<mimir_tools::ToolContext>,
        call: impl FnOnce(
            &OptionalExports,
            &mut Store<GuestStore>,
        ) -> wasmtime::Result<Result<T, String>>,
    ) -> Result<GuestInvocation<T>, String> {
        let mut instance = self
            .instance
            .lock()
            .map_err(|_| "guest instance is unavailable".to_string())?;
        let instance = instance
            .as_mut()
            .ok_or_else(|| "guest instance has retired".to_string())?;
        let activation = instance
            .store
            .data()
            .activation
            .as_ref()
            .ok_or_else(|| "guest interceptor is not active".to_string())?;
        let model_slot = activation.current_model_response_stream_next.clone();
        let tool_slot = activation.current_tool_execution_next.clone();
        let context_slot = activation.current_tool_context.clone();

        let deadline = tool_context
            .as_ref()
            .and_then(|context| context.invocation_deadline)
            .map(mimir_tools::InvocationDeadline::instant);
        let identity = tool_context
            .as_ref()
            .and_then(|context| context.tool_call_id.as_deref());
        let operation = activation.context.call(
            point,
            self.next_operation.fetch_add(1, Ordering::Relaxed),
            identity,
            Arc::clone(&self.interrupt.interrupted),
            deadline,
        );

        let active_callbacks = Arc::clone(&activation.active_callbacks);
        *model_slot
            .lock()
            .map_err(|_| "guest model-stream downstream authority is unavailable".to_string())? =
            model_next;
        *tool_slot
            .lock()
            .map_err(|_| "guest tool downstream authority is unavailable".to_string())? = tool_next;
        *context_slot
            .lock()
            .map_err(|_| "guest tool invocation context is unavailable".to_string())? =
            tool_context;
        let _callback = GuestCallbackGuard::new(active_callbacks);

        instance.store.data_mut().call_context = Some(operation);

        let guest = &instance.bindings.callbacks;
        let (outcome, trap) = match call(guest, &mut instance.store) {
            Ok(outcome) => (
                outcome.map_err(|error| format!("guest {point} failed: {error}")),
                None,
            ),
            Err(error) => {
                let invocation = GuestInvocation::trapped(point, error);
                (invocation.outcome, invocation.trap)
            }
        };
        instance.store.data_mut().invalidate_tool_capabilities();

        instance.store.data_mut().call_context = None;

        let clear_model = model_slot
            .lock()
            .map_err(|_| "guest model-stream downstream authority is unavailable".to_string())
            .map(|mut slot| *slot = None);
        let clear_tool = tool_slot
            .lock()
            .map_err(|_| "guest tool downstream authority is unavailable".to_string())
            .map(|mut slot| *slot = None);
        let clear_context = context_slot
            .lock()
            .map_err(|_| "guest tool invocation context is unavailable".to_string())
            .map(|mut slot| *slot = None);
        let outcome = match outcome {
            Ok(value) => {
                clear_model?;
                clear_tool?;
                clear_context?;
                Ok(value)
            }
            Err(error) => {
                let _ = clear_model;
                let _ = clear_tool;
                let _ = clear_context;
                Err(error)
            }
        };
        Ok(GuestInvocation { outcome, trap })
    }

    pub(super) async fn invoke_async<T, F>(
        &self,
        point: &'static str,
        model_next: Option<GuestModelStreamNext>,
        tool_next: Option<GuestToolExecutionNext>,
        tool_context: Option<mimir_tools::ToolContext>,
        call: F,
    ) -> Result<T, String>
    where
        T: Send + 'static,
        F: FnOnce(&OptionalExports, &mut Store<GuestStore>) -> wasmtime::Result<Result<T, String>>
            + Send
            + 'static,
    {
        self.mount_failure.ensure_healthy()?;
        if GuestActivationGuard::is_active(&self.activation_id) {
            let message = "same-Activation synchronous re-entry is not allowed".to_string();
            self.mount_failure.report(message.clone());
            return Err(message);
        }

        let queue_slot = Arc::clone(&self.actor_queue)
            .acquire_owned()
            .await
            .map_err(|_| "guest activation actor queue is closed".to_string())?;

        let admission = Arc::clone(&self.admission).lock_owned().await;

        let use_lease = self.gate.acquire().map_err(|error| error.to_string())?;

        self.interrupt.prepare();
        let completion = Arc::new(GuestCallCompletion::new());
        let worker_completion = Arc::clone(&completion);
        let interceptor = self.clone();
        let task = tokio::task::spawn_blocking(move || {
            let _activation = GuestActivationGuard::enter(interceptor.activation_id.clone())?;
            let _admission = admission;

            let _queue_slot = queue_slot;

            let _use_lease = use_lease;

            #[cfg(test)]
            interceptor.admitted_calls.fetch_add(1, Ordering::SeqCst);
            let _worker = GuestCallWorkerGuard(worker_completion);
            interceptor.invoke(point, model_next, tool_next, tool_context, call)
        });
        let mut guard = GuestCallGuard {
            interrupt: self.interrupt.clone(),
            completion,
            armed: true,
        };
        let invocation = match task.await {
            Ok(Ok(invocation)) => invocation,
            Ok(Err(error)) => {
                guard.disarm();
                self.mount_failure
                    .report(format!("guest {point} carrier failed: {error}"));
                return Err(error);
            }
            Err(error) => {
                guard.disarm();
                let message = format!("guest {point} task failed: {error}");
                self.mount_failure.report(message.clone());
                return Err(message);
            }
        };
        guard.disarm();
        let trapped = invocation.trap.is_some();
        if let Some(trap) = invocation.trap {
            self.mount_failure.report(trap);
        }
        match invocation.outcome {
            Ok(value) => Ok(value),
            Err(error) => {
                if !trapped {
                    self.mount_failure
                        .report(format!("guest {point} handler failed: {error}"));
                }
                Err(error)
            }
        }
    }

    /// Loads a lazy skill through the registry-pinned owning Activation.
    pub(super) fn load_lazy_skill(
        &self,
        callback: GuestLazySkillCallback,
        request: prompt_context_handler::Request,
        context: mimir_tools::prompt_context::SkillLoadContext,
    ) -> Result<String, String> {
        self.mount_failure.ensure_healthy()?;
        if GuestActivationGuard::is_active(&self.activation_id) {
            return Err("same-Activation synchronous re-entry is not allowed".to_string());
        }

        let guest = self.clone();
        let runtime = self.runtime.clone();
        std::thread::spawn(move || {
            runtime.block_on(guest.load_lazy_skill_async(callback, request, context))
        })
        .join()
        .map_err(|_| "guest lazy-skill dispatch thread panicked".to_string())?
    }

    #[expect(
        clippy::too_many_lines,
        reason = "guest callbacks keep admission, worker ownership, and cancellation recovery in one operation"
    )]
    pub(super) async fn load_lazy_skill_async(
        &self,
        callback: GuestLazySkillCallback,
        request: prompt_context_handler::Request,
        context: mimir_tools::prompt_context::SkillLoadContext,
    ) -> Result<String, String> {
        self.mount_failure.ensure_healthy()?;
        let cancellation = context.cancellation().clone();
        let deadline = context.deadline();
        if deadline.is_some_and(|deadline| tokio::time::Instant::now() >= deadline) {
            return Err("guest lazy-skill deadline elapsed before actor admission".to_string());
        }
        if cancellation.is_cancelled() {
            return Err("guest lazy-skill cancelled before actor admission".to_string());
        }

        let acquire = Arc::clone(&self.actor_queue).acquire_owned();
        let queue_slot = if let Some(deadline) = deadline {
            tokio::select! {
                biased;
                result = acquire => result,
                () = cancellation.cancelled() => {
                    return Err("guest lazy-skill cancelled while awaiting actor admission".to_string());
                }
                () = tokio::time::sleep_until(deadline) => {
                    return Err("guest lazy-skill deadline elapsed while awaiting actor admission".to_string());
                }
            }
        } else {
            tokio::select! {
                biased;
                result = acquire => result,
                () = cancellation.cancelled() => {
                    return Err("guest lazy-skill cancelled while awaiting actor admission".to_string());
                }
            }
        }
        .map_err(|_| "guest activation actor queue is closed".to_string())?;

        let lock = Arc::clone(&self.admission).lock_owned();
        let admission = if let Some(deadline) = deadline {
            tokio::select! {
                biased;
                result = lock => result,
                () = cancellation.cancelled() => {
                    return Err("guest lazy-skill cancelled while awaiting execution".to_string());
                }
                () = tokio::time::sleep_until(deadline) => {
                    return Err("guest lazy-skill deadline elapsed while awaiting execution".to_string());
                }
            }
        } else {
            tokio::select! {
                biased;
                result = lock => result,
                () = cancellation.cancelled() => {
                    return Err("guest lazy-skill cancelled while awaiting execution".to_string());
                }
            }
        };

        let use_lease = self.gate.acquire().map_err(|error| error.to_string())?;
        self.interrupt.prepare();
        let completion = Arc::new(GuestCallCompletion::new());
        let worker_completion = Arc::clone(&completion);
        let interceptor = self.clone();
        let mut task = tokio::task::spawn_blocking(move || {
            let _activation = GuestActivationGuard::enter(interceptor.activation_id.clone())?;
            let _admission = admission;
            let _queue_slot = queue_slot;
            let _use_lease = use_lease;
            #[cfg(test)]
            interceptor.admitted_calls.fetch_add(1, Ordering::SeqCst);
            let _worker = GuestCallWorkerGuard(worker_completion);
            let mut instance = interceptor
                .instance
                .lock()
                .map_err(|_| "guest lazy-skill instance is unavailable".to_string())?;
            let instance = instance
                .as_mut()
                .ok_or_else(|| "guest lazy-skill instance has retired".to_string())?;
            let operation = instance.store.data().activation().context.call(
                "lazy-skill",
                interceptor.next_operation.fetch_add(1, Ordering::Relaxed),
                None,
                Arc::clone(&interceptor.interrupt.interrupted),
                deadline,
            );
            instance.store.data_mut().call_context = Some(operation);
            let _callback = GuestCallbackGuard::new(
                instance.store.data().activation().active_callbacks.clone(),
            );
            let invocation = match instance
                .bindings
                .callbacks
                .lazy_skill()
                .map_err(|error| error.to_string())?
                .call_load_skill(
                    &mut instance.store,
                    Resource::new_borrow(callback.0),
                    &request,
                ) {
                Ok(outcome) => GuestInvocation {
                    outcome: outcome.map_err(|error| format!("guest lazy-skill failed: {error}")),
                    trap: None,
                },
                Err(error) => GuestInvocation::trapped("lazy-skill", error),
            };
            instance.store.data_mut().call_context = None;
            Ok::<_, String>(invocation)
        });
        let mut guard = GuestCallGuard {
            interrupt: self.interrupt.clone(),
            completion,
            armed: true,
        };
        let task_result = if let Some(deadline) = deadline {
            tokio::select! {
                biased;
                result = &mut task => result,
                () = cancellation.cancelled() => {
                    drop(guard);
                    return Err("guest lazy-skill cancelled".to_string());
                }
                () = tokio::time::sleep_until(deadline) => {
                    drop(guard);
                    return Err("guest lazy-skill deadline exceeded".to_string());
                }
            }
        } else {
            tokio::select! {
                biased;
                result = &mut task => result,
                () = cancellation.cancelled() => {
                    drop(guard);
                    return Err("guest lazy-skill cancelled".to_string());
                }
            }
        };
        let invocation = match task_result {
            Ok(Ok(invocation)) => invocation,
            Ok(Err(error)) => {
                guard.disarm();
                self.mount_failure
                    .report(format!("guest lazy-skill carrier failed: {error}"));
                return Err(error);
            }
            Err(error) => {
                guard.disarm();
                let message = format!("guest lazy-skill task failed: {error}");
                self.mount_failure.report(message.clone());
                return Err(message);
            }
        };
        guard.disarm();
        if let Some(trap) = invocation.trap {
            self.mount_failure.report(trap);
        }
        invocation.outcome
    }

    ///
    /// # Errors
    ///
    /// Returns an error if the activation has retired, admission is cancelled, the deadline expires, or the guest callback traps or returns an error.
    #[expect(
        clippy::too_many_lines,
        reason = "command execution keeps accepted authority and fail-stop cleanup in one operation"
    )]
    pub async fn execute_accepted_command(
        &self,
        callback: GuestHumanCommandCallback,
        name: String,
        tail: String,
        deadline: Option<tokio::time::Instant>,
    ) -> Result<human_command_handler::Outcome, String> {
        self.mount_failure.ensure_healthy()?;
        if GuestActivationGuard::is_active(&self.activation_id) {
            return Err("same-Activation synchronous re-entry is not allowed".to_string());
        }

        let acquire = Arc::clone(&self.actor_queue).acquire_owned();
        let queue_slot = match deadline {
            Some(deadline) => tokio::time::timeout_at(deadline, acquire)
                .await
                .map_err(|_| {
                    "guest human-command deadline elapsed while awaiting actor admission"
                        .to_string()
                })?,
            None => acquire.await,
        }
        .map_err(|_| "guest activation actor queue is closed".to_string())?;

        let lock = Arc::clone(&self.admission).lock_owned();
        let admission = match deadline {
            Some(deadline) => tokio::time::timeout_at(deadline, lock).await.map_err(|_| {
                "guest human-command deadline elapsed while awaiting execution".to_string()
            })?,
            None => lock.await,
        };
        self.interrupt.prepare();
        let completion = Arc::new(GuestCallCompletion::new());
        let worker_completion = Arc::clone(&completion);
        let interceptor = self.clone();
        let mut task = tokio::task::spawn_blocking(move || {
            let _activation = GuestActivationGuard::enter(interceptor.activation_id.clone())?;
            let _admission = admission;

            let _queue_slot = queue_slot;
            #[cfg(test)]
            interceptor.admitted_calls.fetch_add(1, Ordering::SeqCst);
            let _worker = GuestCallWorkerGuard(worker_completion);
            let mut instance = interceptor
                .instance
                .lock()
                .map_err(|_| "guest command instance is unavailable".to_string())?;
            let instance = instance
                .as_mut()
                .ok_or_else(|| "guest command instance has retired".to_string())?;

            let operation = instance.store.data().activation().context.call(
                "human-command",
                interceptor.next_operation.fetch_add(1, Ordering::Relaxed),
                None,
                Arc::clone(&interceptor.interrupt.interrupted),
                deadline,
            );
            instance.store.data_mut().call_context = Some(operation);
            let _callback = GuestCallbackGuard::new(
                instance.store.data().activation().active_callbacks.clone(),
            );
            let request = human_command_handler::Request { name, tail };
            let invocation = match instance
                .bindings
                .callbacks
                .human_command()
                .map_err(|error| error.to_string())?
                .call_execute_command(
                    &mut instance.store,
                    Resource::new_borrow(callback.0),
                    &request,
                ) {
                Ok(outcome) => GuestInvocation {
                    outcome: outcome
                        .map_err(|error| format!("guest human-command failed: {error}")),
                    trap: None,
                },
                Err(error) => GuestInvocation::trapped("human-command", error),
            };
            instance.store.data_mut().call_context = None;
            Ok::<_, String>(invocation)
        });
        let mut guard = GuestCallGuard {
            interrupt: self.interrupt.clone(),
            completion,
            armed: true,
        };
        let task_result = match deadline {
            Some(deadline) => {
                if let Ok(result) = tokio::time::timeout_at(deadline, &mut task).await {
                    result
                } else {
                    drop(guard);
                    return Err("guest human-command deadline exceeded".to_string());
                }
            }
            None => task.await,
        };
        let invocation = match task_result {
            Ok(Ok(invocation)) => invocation,
            Ok(Err(error)) => {
                guard.disarm();
                self.mount_failure
                    .report(format!("guest human-command carrier failed: {error}"));
                return Err(error);
            }
            Err(error) => {
                guard.disarm();
                let message = format!("guest human-command task failed: {error}");
                self.mount_failure.report(message.clone());
                return Err(message);
            }
        };
        guard.disarm();
        if let Some(trap) = invocation.trap {
            self.mount_failure.report(trap);
        }
        invocation.outcome
    }

    ///
    /// # Errors
    ///
    /// Returns an error if the activation has retired, admission is cancelled, the deadline expires, or the guest callback traps or returns an error.
    pub async fn intercept_turn_input(
        &self,
        callback: GuestAgentInterceptorCallback,
        input: agent_types::TurnInput,
    ) -> Result<agent_types::TurnInputOutcome, String> {
        self.invoke_async("turn-input", None, None, None, move |guest, store| {
            guest.turn_input()?.call_intercept_turn_input(
                store,
                Resource::new_borrow(callback.0),
                &input,
            )
        })
        .await
    }

    ///
    /// # Errors
    ///
    /// Returns an error if the activation has retired, admission is cancelled, the deadline expires, or the guest callback traps or returns an error.
    pub async fn intercept_model_request(
        &self,
        callback: GuestAgentInterceptorCallback,
        input: agent_types::ModelRequest,
    ) -> Result<agent_types::ModelRequestOutcome, String> {
        self.invoke_async("model-request", None, None, None, move |guest, store| {
            guest.model_request()?.call_intercept_model_request(
                store,
                Resource::new_borrow(callback.0),
                &input,
            )
        })
        .await
    }

    ///
    /// # Errors
    ///
    /// Returns an error if the activation has retired, admission is cancelled, the deadline expires, or the guest callback traps or returns an error.
    pub async fn intercept_model_response_stream(
        &self,
        callback: GuestAgentInterceptorCallback,
        next: GuestModelStreamNext,
    ) -> Result<agent_types::ModelStreamPoll, String> {
        self.invoke_async(
            "model-response-stream",
            Some(next),
            None,
            None,
            move |guest, store| {
                guest
                    .model_response_stream()?
                    .call_intercept_model_response_stream(store, Resource::new_borrow(callback.0))
            },
        )
        .await
    }

    ///
    /// # Errors
    ///
    /// Returns an error if the activation has retired, admission is cancelled, the deadline expires, or the guest callback traps or returns an error.
    pub async fn intercept_tool_pre_execution(
        &self,
        callback: GuestAgentInterceptorCallback,
        input: agent_types::ToolPreExecution,
    ) -> Result<agent_types::ToolPreExecutionOutcome, String> {
        self.invoke_async(
            "tool-pre-execution",
            None,
            None,
            None,
            move |guest, store| {
                guest
                    .tool_pre_execution()?
                    .call_intercept_tool_pre_execution(
                        store,
                        Resource::new_borrow(callback.0),
                        &input,
                    )
            },
        )
        .await
    }

    ///
    /// # Errors
    ///
    /// Returns an error if the activation has retired, admission is cancelled, the deadline expires, or the guest callback traps or returns an error.
    pub async fn intercept_tool_execution(
        &self,
        callback: GuestAgentInterceptorCallback,
        input: agent_types::ToolExecution,
        next: GuestToolExecutionNext,
    ) -> Result<agent_types::ToolResult, String> {
        self.invoke_async(
            "tool-execution",
            None,
            Some(next),
            None,
            move |guest, store| {
                guest.tool_execution()?.call_intercept_tool_execution(
                    store,
                    Resource::new_borrow(callback.0),
                    &input,
                )
            },
        )
        .await
    }

    /// Executes one guest-contributed Tool callback with the host invocation
    /// context available to nested Tool Catalog imports.
    ///
    /// # Errors
    ///
    /// Returns an error if the activation has retired, admission is cancelled, the deadline expires, or the guest callback traps or returns an error.
    pub async fn execute_contributed_tool(
        &self,
        callback: GuestAgentInterceptorCallback,
        input: agent_types::ToolExecution,
        context: mimir_tools::ToolContext,
    ) -> Result<agent_types::ToolResult, String> {
        self.invoke_async(
            "contributed-tool",
            None,
            None,
            Some(context),
            move |guest, store| {
                guest.tool_execution()?.call_intercept_tool_execution(
                    store,
                    Resource::new_borrow(callback.0),
                    &input,
                )
            },
        )
        .await
    }

    ///
    /// # Errors
    ///
    /// Returns an error if the activation has retired, admission is cancelled, the deadline expires, or the guest callback traps or returns an error.
    pub async fn intercept_tool_post_execution(
        &self,
        callback: GuestAgentInterceptorCallback,
        input: agent_types::ToolPostExecution,
    ) -> Result<agent_types::ToolPostExecution, String> {
        self.invoke_async(
            "tool-post-execution",
            None,
            None,
            None,
            move |guest, store| {
                guest
                    .tool_post_execution()?
                    .call_intercept_tool_post_execution(
                        store,
                        Resource::new_borrow(callback.0),
                        &input,
                    )
            },
        )
        .await
    }

    ///
    /// # Errors
    ///
    /// Returns an error if the activation has retired, admission is cancelled, the deadline expires, or the guest callback traps or returns an error.
    pub async fn intercept_turn_stopping(
        &self,
        callback: GuestAgentInterceptorCallback,
        input: agent_types::TurnStopping,
    ) -> Result<agent_types::TurnStoppingOutcome, String> {
        self.invoke_async("turn-stopping", None, None, None, move |guest, store| {
            guest.turn_stopping()?.call_intercept_turn_stopping(
                store,
                Resource::new_borrow(callback.0),
                &input,
            )
        })
        .await
    }
}

impl bindings::mimir::plugin::callback_handlers::Host for GuestStore {}

impl bindings::mimir::plugin::callback_handlers::HostHumanCommand for GuestStore {
    fn new(&mut self) -> Resource<bindings::mimir::plugin::callback_handlers::HumanCommand> {
        self.new_human_callback()
    }

    fn drop(
        &mut self,
        callback: Resource<bindings::mimir::plugin::callback_handlers::HumanCommand>,
    ) -> wasmtime::Result<()> {
        self.human_callbacks
            .remove(&callback.rep())
            .then_some(())
            .ok_or_else(|| wasmtime::Error::msg("unknown Human Command callback resource"))
    }
}

impl bindings::mimir::plugin::callback_handlers::HostLazySkill for GuestStore {
    fn new(&mut self) -> Resource<bindings::mimir::plugin::callback_handlers::LazySkill> {
        self.new_lazy_skill_callback()
    }

    fn drop(
        &mut self,
        callback: Resource<bindings::mimir::plugin::callback_handlers::LazySkill>,
    ) -> wasmtime::Result<()> {
        self.lazy_skill_callbacks
            .remove(&callback.rep())
            .then_some(())
            .ok_or_else(|| wasmtime::Error::msg("unknown lazy-skill callback resource"))
    }
}

impl bindings::mimir::plugin::callback_handlers::HostAgentInterceptor for GuestStore {
    fn new(
        &mut self,
        id: String,
    ) -> Resource<bindings::mimir::plugin::callback_handlers::AgentInterceptor> {
        self.new_agent_callback(id)
    }

    fn id(
        &mut self,
        callback: Resource<bindings::mimir::plugin::callback_handlers::AgentInterceptor>,
    ) -> String {
        self.agent_callback_id(&callback)
            .expect("live Agent Interceptor callback resource")
            .to_string()
    }

    fn drop(
        &mut self,
        callback: Resource<bindings::mimir::plugin::callback_handlers::AgentInterceptor>,
    ) -> wasmtime::Result<()> {
        self.agent_callbacks
            .remove(&callback.rep())
            .map(|_| ())
            .ok_or_else(|| wasmtime::Error::msg("unknown Agent Interceptor callback resource"))
    }
}
