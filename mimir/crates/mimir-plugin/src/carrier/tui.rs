use super::*;
use crate::tui::{
    ContributionGeneration, InputDisposition, InputHandlerId, InputKey, InputModifiers,
    PointerAction, SceneCallback, TuiInput, TuiInputHandler,
};
pub use bindings::mimir::plugin::tui_broker as wit;

pub(super) mod callback {
    wasmtime::component::bindgen!({
        path: "wit",
        world: "tui-callback",
        with: { "mimir:plugin-runtime/tui-broker@1.0.0": super::wit },
    });
}

#[derive(Default)]
pub(super) struct Resources {
    pub has_handler_export: bool,
    callbacks: HashSet<u32>,
    surfaces: HashMap<u32, ContributionGeneration>,
    bound: bool,
}

impl GuestStore {
    fn tui_owner(&self) -> TuiOwner {
        TuiOwner::guest(
            self.plugin_id.clone(),
            self.activation().activation_id.clone(),
        )
    }

    fn tui_service(&self) -> Result<TuiBrokerService, String> {
        if !self.activation().gate.is_accepting() {
            return Err("TUI Activation is retiring".to_string());
        }
        self.activation()
            .tui_broker
            .clone()
            .ok_or_else(|| "TUI Broker unavailable".to_string())
    }

    fn tui_surface(
        &self,
        surface: &Resource<wit::SurfaceHandle>,
    ) -> Result<ContributionGeneration, String> {
        let generation = self
            .tui_resources
            .surfaces
            .get(&surface.rep())
            .copied()
            .ok_or_else(|| "unknown TUI surface resource".to_string())?;
        self.tui_service()?
            .check_current(&self.tui_owner(), generation)
            .map_err(|error| error.to_string())?;
        Ok(generation)
    }

    fn validate_tui_callbacks(&self, contributions: &[SurfaceContribution]) -> Result<(), String> {
        for contribution in contributions {
            for scene in std::iter::once(&contribution.scenes.wide)
                .chain(contribution.scenes.narrow.iter())
                .chain(contribution.scenes.tiny.iter())
            {
                if scene.callbacks.iter().any(|SceneCallback { handler, .. }| {
                    !self.tui_resources.callbacks.contains(&handler.0)
                }) {
                    let message = "TUI scene refers to a dropped handler resource".to_string();
                    self.activation().mount_failure.report(message.clone());
                    return Err(message);
                }
            }
        }
        Ok(())
    }

    fn bind_tui(&mut self) -> Result<(), String> {
        if self.tui_resources.bound {
            return Ok(());
        }
        let activation = self.activation().clone();
        let broker = self.tui_service()?;
        let owner = self.tui_owner();
        broker
            .bind_input_source(
                owner.clone(),
                activation.gate.clone(),
                Arc::new(activation.interceptor()),
            )
            .map_err(|error| error.to_string())?;
        activation
            .recovery_ledger
            .lock()
            .map_err(|_| "guest recovery ledger unavailable".to_string())?
            .push("TUI input and surfaces".to_string(), move || async move {
                broker
                    .retire_owner(&owner)
                    .map_err(|error| error.to_string())
            });
        self.tui_resources.bound = true;
        Ok(())
    }

    fn tui_handles(
        &mut self,
        registrations: Vec<crate::TuiRegistration>,
    ) -> Vec<Resource<wit::SurfaceHandle>> {
        registrations
            .into_iter()
            .map(|registration| {
                let rep = self.next_callback_rep();
                self.tui_resources
                    .surfaces
                    .insert(rep, registration.generation());
                Resource::new_own(rep)
            })
            .collect()
    }
}

impl wit::HostInputHandler for GuestStore {
    fn new(&mut self) -> Resource<wit::InputHandler> {
        if !self.tui_resources.has_handler_export {
            self.activation().mount_failure.report(
                "interactive TUI contribution requires the exact tui-input-handler export"
                    .to_string(),
            );
        }
        let rep = self.next_callback_rep();
        self.tui_resources.callbacks.insert(rep);
        Resource::new_own(rep)
    }

    fn drop(&mut self, handler: Resource<wit::InputHandler>) -> wasmtime::Result<()> {
        self.tui_resources.callbacks.remove(&handler.rep());
        if let Some(activation) = &self.activation
            && let Some(broker) = &activation.tui_broker
            && broker.references_handler(&self.tui_owner(), InputHandlerId(handler.rep()))
        {
            activation
                .mount_failure
                .report("TUI handler dropped while referenced by a current scene".to_string());
        }
        Ok(())
    }
}

impl wit::HostSurfaceHandle for GuestStore {
    fn drop(&mut self, surface: Resource<wit::SurfaceHandle>) -> wasmtime::Result<()> {
        if let Some(generation) = self.tui_resources.surfaces.remove(&surface.rep())
            && let Some(broker) = &self.activation().tui_broker
        {
            broker.withdraw_surface(&self.tui_owner(), generation)?;
        }
        Ok(())
    }
}

impl wit::Host for GuestStore {
    fn ask(&mut self, question: wit::Question) -> Result<wit::QuestionAnswer, String> {
        if !self.activation().publication.load(Ordering::Acquire) {
            return Err("questions require an admitted post-Activation operation".into());
        }
        self.bind_tui()?;
        let pending = self.tui_service()?.begin_question(
            self.tui_owner(),
            crate::tui::Question {
                prompt: question.prompt,
                choices: question
                    .choices
                    .into_iter()
                    .map(|choice| crate::tui::QuestionChoice {
                        label: choice.label,
                        description: choice.description,
                    })
                    .collect(),
            },
        )?;
        loop {
            if let Some(error) = self.process_interruption() {
                return Err(format!("question interrupted: {error:?}"));
            }
            if !self.activation().gate.is_accepting() {
                return Err("question Activation is retiring".into());
            }
            match pending.receive_timeout(Duration::from_millis(20)) {
                Ok(answer) => {
                    return Ok(match answer {
                        crate::tui::QuestionAnswer::Selected { index, label } => {
                            wit::QuestionAnswer::Selected(wit::SelectedAnswer { index, label })
                        }
                        crate::tui::QuestionAnswer::Custom(text) => {
                            wit::QuestionAnswer::Custom(text)
                        }
                        crate::tui::QuestionAnswer::Cancelled => wit::QuestionAnswer::Cancelled,
                    });
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    return Err("question surface retired".into());
                }
            }
        }
    }

    fn commit(
        &mut self,
        contributions: Vec<wit::Contribution>,
    ) -> Result<Vec<Resource<wit::SurfaceHandle>>, String> {
        let activation = self.activation().clone();
        if activation.publication.load(Ordering::Acquire) {
            return Err("TUI commit is only available during Activation".to_string());
        }
        let contributions = contributions
            .into_iter()
            .map(host_tui_contribution)
            .collect::<Vec<_>>();
        self.validate_tui_callbacks(&contributions)?;
        self.bind_tui()?;
        let registrations = self
            .tui_service()?
            .commit(self.tui_owner(), contributions, activation.publication)
            .map_err(|error| error.to_string())?;
        Ok(self.tui_handles(registrations))
    }

    fn refresh(
        &mut self,
        refreshes: Vec<wit::SceneRefresh>,
    ) -> Result<Vec<Resource<wit::SurfaceHandle>>, String> {
        if !self.activation().publication.load(Ordering::Acquire) {
            return Err("TUI refresh is only available after Activation".to_string());
        }
        let refreshes = refreshes
            .into_iter()
            .map(|refresh| {
                Ok(SurfaceRefresh {
                    expected: self.tui_surface(&refresh.surface)?,
                    contribution: host_tui_contribution(refresh.contribution),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        self.validate_tui_callbacks(
            &refreshes
                .iter()
                .map(|refresh| refresh.contribution.clone())
                .collect::<Vec<_>>(),
        )?;
        let registrations = self
            .tui_service()?
            .refresh(self.tui_owner(), refreshes)
            .map_err(|error| error.to_string())?;
        Ok(self.tui_handles(registrations))
    }

    fn invalidate(&mut self, surface: Resource<wit::SurfaceHandle>) -> Result<(), String> {
        let generation = self.tui_surface(&surface)?;
        self.tui_service()?
            .invalidate(&self.tui_owner(), generation)
            .map_err(|error| error.to_string())
    }

    fn activate_view(&mut self, surface: Resource<wit::SurfaceHandle>) -> Result<(), String> {
        let generation = self.tui_surface(&surface)?;
        self.tui_service()?
            .activate_view(&self.tui_owner(), generation)
            .map_err(|error| error.to_string())
    }

    fn focus(
        &mut self,
        surface: Resource<wit::SurfaceHandle>,
        handler: Resource<wit::InputHandler>,
    ) -> Result<(), String> {
        let generation = self.tui_surface(&surface)?;
        self.tui_service()?
            .focus(&self.tui_owner(), generation, InputHandlerId(handler.rep()))
            .map_err(|error| error.to_string())
    }

    fn present(&mut self, surface: Resource<wit::SurfaceHandle>) -> Result<(), String> {
        let generation = self.tui_surface(&surface)?;
        self.tui_service()?
            .present(&self.tui_owner(), generation)
            .map_err(|error| error.to_string())
    }

    fn dismiss(&mut self, surface: Resource<wit::SurfaceHandle>) -> Result<(), String> {
        let generation = self.tui_surface(&surface)?;
        // The source already knows it requested dismissal; do not re-enter its actor.
        self.tui_service()?
            .dismiss_from_source(&self.tui_owner(), generation)
            .map_err(|error| error.to_string())
    }
}

struct InputCancellation(Option<GuestInterrupt>);
impl Drop for InputCancellation {
    fn drop(&mut self) {
        if let Some(interrupt) = &self.0 {
            interrupt.interrupt();
        }
    }
}

#[async_trait]
impl TuiInputHandler for GuestInterceptor {
    async fn input(
        &self,
        generation: ContributionGeneration,
        handler: InputHandlerId,
        input: TuiInput,
    ) -> Result<InputDisposition, String> {
        self.mount_failure.ensure_healthy()?;
        if GuestActivationGuard::is_active(&self.activation_id) {
            return Err("same-Activation synchronous re-entry is not allowed".to_string());
        }
        let queue = tokio::select! {
            slot = Arc::clone(&self.actor_queue).acquire_owned() => slot.map_err(|_| "TUI actor queue closed".to_string())?,
            () = self.gate.closed() => return Err("TUI Activation is retiring".to_string()),
        };
        let admission = tokio::select! {
            admission = Arc::clone(&self.admission).lock_owned() => admission,
            () = self.gate.closed() => return Err("TUI Activation is retiring".to_string()),
        };
        let lease = self.gate.acquire().map_err(|error| error.to_string())?;
        self.interrupt.prepare();
        let mut cancellation = InputCancellation(Some(self.interrupt.clone()));
        let actor = self.clone();
        let task = tokio::task::spawn_blocking(move || {
            let _lease = lease;
            let _queue = queue;
            let _admission = admission;
            let _activation = GuestActivationGuard::enter(actor.activation_id.clone())?;
            actor.mount_failure.ensure_healthy()?;
            let mut slot = actor
                .instance
                .lock()
                .map_err(|_| "TUI instance unavailable".to_string())?;
            let instance = slot
                .as_mut()
                .ok_or_else(|| "TUI instance retired".to_string())?;
            let activation = instance.store.data().activation().clone();
            let broker = activation
                .tui_broker
                .as_ref()
                .ok_or_else(|| "TUI Broker unavailable".to_string())?;
            let owner = TuiOwner::guest(
                instance.store.data().plugin_id.clone(),
                actor.activation_id.clone(),
            );
            broker
                .check_current(&owner, generation)
                .map_err(|error| error.to_string())?;
            let surface_rep = instance
                .store
                .data()
                .tui_resources
                .surfaces
                .iter()
                .find_map(|(rep, current)| (*current == generation).then_some(*rep))
                .ok_or_else(|| "TUI surface resource dropped".to_string())?;
            if !instance
                .store
                .data()
                .tui_resources
                .callbacks
                .contains(&handler.0)
            {
                return Err("TUI handler resource dropped".to_string());
            }
            let callback = instance
                .tui_bindings
                .as_ref()
                .ok_or_else(|| "TUI input export missing".to_string())?;
            let context = activation.context.call(
                "tui-input",
                actor.next_operation.fetch_add(1, Ordering::Relaxed),
                None,
                Arc::clone(&actor.interrupt.interrupted),
                None,
            );
            instance.store.data_mut().call_context = Some(context);
            let _callback = GuestCallbackGuard::new(activation.active_callbacks.clone());
            #[cfg(test)]
            actor.admitted_calls.fetch_add(1, Ordering::SeqCst);
            let result = callback
                .mimir_plugin_runtime_tui_input_handler()
                .call_input(
                    &mut instance.store,
                    Resource::new_borrow(handler.0),
                    Resource::new_borrow(surface_rep),
                    &guest_input(input),
                );
            instance.store.data_mut().call_context = None;
            Ok::<_, String>(match result {
                Ok(outcome) => GuestInvocation {
                    outcome: outcome.map(|outcome| match outcome {
                        wit::Disposition::Consumed => InputDisposition::Consumed,
                        wit::Disposition::Pass => InputDisposition::Pass,
                    }),
                    trap: None,
                },
                Err(error) => GuestInvocation::trapped("tui-input", error),
            })
        });
        let result = tokio::select! {
            result = task => result,
            () = self.gate.closed() => return Err("TUI Activation is retiring".to_string()),
        };
        cancellation.0 = None;
        match result {
            Ok(Ok(invocation)) => {
                if let Some(trap) = invocation.trap {
                    self.mount_failure.report(trap);
                }
                invocation.outcome
            }
            Ok(Err(error)) => {
                self.mount_failure
                    .report(format!("TUI callback carrier failed: {error}"));
                Err(error)
            }
            Err(error) => {
                let message = format!("TUI callback task failed: {error}");
                self.mount_failure.report(message.clone());
                Err(message)
            }
        }
    }
}

fn modifiers(input: InputModifiers) -> wit::Modifiers {
    let mut flags = wit::Modifiers::empty();
    if input.control {
        flags |= wit::Modifiers::CONTROL;
    }
    if input.alt {
        flags |= wit::Modifiers::ALT;
    }
    if input.shift {
        flags |= wit::Modifiers::SHIFT;
    }
    if input.super_key {
        flags |= wit::Modifiers::SUPER_KEY;
    }
    flags
}

fn guest_input(input: TuiInput) -> wit::InputEvent {
    match input {
        TuiInput::Key {
            key,
            modifiers: flags,
        } => wit::InputEvent::Key(wit::Keyboard {
            key: match key {
                InputKey::Character(character) => wit::Key::Character(character),
                InputKey::Escape => wit::Key::Escape,
                InputKey::Tab => wit::Key::Tab,
                InputKey::BackTab => wit::Key::BackTab,
                InputKey::Enter => wit::Key::Enter,
                InputKey::Backspace => wit::Key::Backspace,
                InputKey::Delete => wit::Key::Delete,
                InputKey::Up => wit::Key::Up,
                InputKey::Down => wit::Key::Down,
                InputKey::Left => wit::Key::Left,
                InputKey::Right => wit::Key::Right,
                InputKey::Home => wit::Key::Home,
                InputKey::End => wit::Key::End,
                InputKey::PageUp => wit::Key::PageUp,
                InputKey::PageDown => wit::Key::PageDown,
                InputKey::Function(number) => wit::Key::Function(number),
            },
            modifiers: modifiers(flags),
        }),
        TuiInput::Pointer {
            x,
            y,
            action,
            button,
            modifiers: flags,
        } => wit::InputEvent::Pointer(wit::Pointer {
            x,
            y,
            action: match action {
                PointerAction::Down => wit::PointerAction::Down,
                PointerAction::Up => wit::PointerAction::Up,
                PointerAction::Drag => wit::PointerAction::Drag,
                PointerAction::Move => wit::PointerAction::Move,
                PointerAction::ScrollUp => wit::PointerAction::ScrollUp,
                PointerAction::ScrollDown => wit::PointerAction::ScrollDown,
            },
            button,
            modifiers: modifiers(flags),
        }),
        TuiInput::Paste(text) => wit::InputEvent::Paste(text),
        TuiInput::Dismiss => wit::InputEvent::Dismiss,
    }
}
