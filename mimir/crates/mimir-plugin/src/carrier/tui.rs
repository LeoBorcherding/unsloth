use super::{
    Arc, Emphasis, GuestInterceptor, GuestStore, HashMap, HashSet, HostSlot, Ordering, PanelRole,
    Resource, ResponsiveScenes, SceneBlock, SceneBounds, SceneLine, SceneSnapshot, SceneSpan,
    SurfaceContribution, SurfaceKind, SurfaceRefresh, Tone, TuiBrokerService, TuiOwner,
    async_trait, bindings,
};
use crate::tui::{
    ContributionGeneration, InputDisposition, InputHandlerId, InputKey, InputModifiers,
    PointerAction, SceneCallback, TuiInput, TuiInputHandler,
};
pub use bindings::mimir::plugin_runtime::tui_broker as wit;

pub(super) mod callback {
    wasmtime::component::bindgen!({
        path: "../mimir-plugin-sdk/wit",
        world: "tui-callback",
        exports: { default: async | store },
        with: { "mimir:plugin-runtime/tui-broker@2.0.0": super::wit, "mimir:plugin-runtime/plugin-runtime@2.0.0": super::super::bindings::mimir::plugin_runtime::plugin_runtime },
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

impl wit::HostWithStore<GuestStore> for wasmtime::component::HasSelf<GuestStore> {
    async fn ask(
        accessor: &wasmtime::component::Accessor<GuestStore>,
        question: wit::Question,
    ) -> Result<wit::QuestionAnswer, String> {
        let mut pending = accessor.with(|mut access| {
            let store = access.get();
            if !store.activation().publication.load(Ordering::Acquire) {
                return Err("questions require a published Activation".to_string());
            }
            store.bind_tui()?;
            store.tui_service()?.begin_question(
                store.tui_owner(),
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
            )
        })?;
        pending
            .receive()
            .await
            .map(|answer| match answer {
                crate::tui::QuestionAnswer::Selected { index, label } => {
                    wit::QuestionAnswer::Selected(wit::SelectedAnswer { index, label })
                }
                crate::tui::QuestionAnswer::Custom(text) => wit::QuestionAnswer::Custom(text),
                crate::tui::QuestionAnswer::Cancelled => wit::QuestionAnswer::Cancelled,
            })
            .map_err(|_| "question closed".to_string())
    }
}

impl wit::Host for GuestStore {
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

#[async_trait]
impl TuiInputHandler for GuestInterceptor {
    async fn input(
        &self,
        generation: ContributionGeneration,
        handler: InputHandlerId,
        input: TuiInput,
    ) -> Result<InputDisposition, String> {
        self.endpoint()?
            .call(
                super::driver::Invocation {
                    point: "tui-input",
                    ..Default::default()
                },
                move |bindings, accessor, context| {
                    Box::pin(async move {
                        let surface_rep = accessor.with(|mut access| -> Result<u32, String> {
                            let store = access.get();
                            let activation = store.activation();
                            let broker = activation
                                .tui_broker
                                .as_ref()
                                .ok_or_else(|| "TUI Broker unavailable".to_string())?;
                            let owner = TuiOwner::guest(
                                store.plugin_id.clone(),
                                activation.activation_id.clone(),
                            );
                            broker
                                .check_current(&owner, generation)
                                .map_err(|error| error.to_string())?;
                            if !store.tui_resources.callbacks.contains(&handler.0) {
                                return Err("TUI handler resource dropped".into());
                            }
                            store
                                .tui_resources
                                .surfaces
                                .iter()
                                .find_map(|(rep, current)| (*current == generation).then_some(*rep))
                                .ok_or_else(|| "TUI surface resource dropped".to_string())
                        });
                        let surface_rep = match surface_rep {
                            Ok(rep) => rep,
                            Err(error) => return Ok(Err(error)),
                        };
                        let callback = bindings
                            .tui
                            .as_ref()
                            .ok_or_else(|| wasmtime::format_err!("TUI input export missing"))?;
                        let outcome = callback
                            .mimir_plugin_runtime_tui_input_handler()
                            .call_input(
                                accessor,
                                Resource::new_borrow(handler.0),
                                context,
                                Resource::new_borrow(surface_rep),
                                guest_input(input),
                            )
                            .await?;
                        Ok(outcome.map(|outcome| match outcome {
                            wit::Disposition::Consumed => InputDisposition::Consumed,
                            wit::Disposition::Pass => InputDisposition::Pass,
                        }))
                    })
                },
            )
            .await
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

fn host_tui_span(span: bindings::mimir::plugin_runtime::tui_broker::Span) -> SceneSpan {
    use bindings::mimir::plugin_runtime::tui_broker as wit;
    SceneSpan {
        text: span.text,
        tone: match span.tone {
            wit::Tone::Normal => Tone::Normal,
            wit::Tone::Muted => Tone::Muted,
            wit::Tone::Accent => Tone::Accent,
            wit::Tone::Success => Tone::Success,
            wit::Tone::Warning => Tone::Warning,
            wit::Tone::Error => Tone::Error,
        },
        emphasis: match span.emphasis {
            wit::Emphasis::Plain => Emphasis::Plain,
            wit::Emphasis::Bold => Emphasis::Bold,
            wit::Emphasis::Dim => Emphasis::Dim,
        },
    }
}

fn host_tui_spans(spans: Vec<bindings::mimir::plugin_runtime::tui_broker::Span>) -> Vec<SceneSpan> {
    spans.into_iter().map(host_tui_span).collect()
}

fn host_tui_line(line: bindings::mimir::plugin_runtime::tui_broker::Line) -> SceneLine {
    SceneLine {
        spans: host_tui_spans(line.spans),
        callback: line
            .callback
            .map(|handler| crate::tui::InputHandlerId(handler.rep())),
    }
}

fn host_tui_scene(scene: bindings::mimir::plugin_runtime::tui_broker::Scene) -> SceneSnapshot {
    use bindings::mimir::plugin_runtime::tui_broker as wit;
    SceneSnapshot {
        bounds: SceneBounds {
            min_width: scene.bounds.min_width,
            preferred_width: scene.bounds.preferred_width,
            min_height: scene.bounds.min_height,
            max_height: scene.bounds.max_height,
        },
        callbacks: scene
            .callbacks
            .into_iter()
            .map(|callback| crate::tui::SceneCallback {
                handler: crate::tui::InputHandlerId(callback.handler.rep()),
                enabled: callback.enabled,
                focusable: callback.focusable,
            })
            .collect(),
        blocks: scene
            .blocks
            .into_iter()
            .map(|block| match block {
                wit::Block::Line(line) => SceneBlock::Line(host_tui_line(line)),
                wit::Block::Paragraph(spans) => SceneBlock::Paragraph(host_tui_spans(spans)),
                wit::Block::ItemList(lines) => {
                    SceneBlock::List(lines.into_iter().map(host_tui_line).collect())
                }
                wit::Block::KeyValue(pair) => SceneBlock::KeyValue {
                    key: host_tui_spans(pair.key),
                    value: host_tui_spans(pair.value),
                },
                wit::Block::Progress(progress) => SceneBlock::Progress {
                    label: host_tui_spans(progress.label),
                    current: progress.current,
                    total: progress.total,
                },
                wit::Block::Divider => SceneBlock::Divider,
                wit::Block::Spacer(rows) => SceneBlock::Spacer(rows),
            })
            .collect(),
    }
}

fn host_tui_contribution(
    contribution: bindings::mimir::plugin_runtime::tui_broker::Contribution,
) -> SurfaceContribution {
    use bindings::mimir::plugin_runtime::tui_broker as wit;
    let kind = match contribution.surface {
        wit::Surface::View(view) => SurfaceKind::View { title: view.title },
        wit::Surface::Panel(panel) => SurfaceKind::Panel {
            fill_height: panel.fill_height,
            role: match panel.role {
                wit::PanelRole::Navigation => PanelRole::Navigation,
                wit::PanelRole::Inspection => PanelRole::Inspection,
                wit::PanelRole::Activity => PanelRole::Activity,
            },
        },
        wit::Surface::HostSlot(child) => SurfaceKind::HostSlot {
            slot: match child.slot {
                wit::HostSlot::AboveTranscript => HostSlot::AboveTranscript,
                wit::HostSlot::BelowTranscript => HostSlot::BelowTranscript,
                wit::HostSlot::AboveComposer => HostSlot::AboveComposer,
            },
        },
        wit::Surface::Overlay(overlay) => SurfaceKind::Overlay {
            modal: overlay.modal,
        },
    };
    SurfaceContribution {
        stable_id: contribution.stable_id,
        author_order: contribution.author_order,
        kind,
        scenes: ResponsiveScenes {
            wide: host_tui_scene(contribution.scenes.wide),
            narrow: contribution.scenes.narrow.map(host_tui_scene),
            tiny: contribution.scenes.tiny.map(host_tui_scene),
        },
    }
}
