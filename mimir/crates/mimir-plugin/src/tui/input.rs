#[cfg(test)]
mod tests;

use super::{
    Arc, BTreeMap, BTreeSet, BrokerState, ContributionGeneration, Ordering, PreparedSurface,
    SceneBlock, SceneSnapshot, StoredContribution, SurfaceKind, TuiBrokerError, TuiBrokerService,
    TuiOwner, bump_revision,
};
use async_trait::async_trait;

/// An Activation-local typed handler resource, never a global callback name.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct InputHandlerId(pub(crate) u32);

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SceneCallback {
    pub handler: InputHandlerId,
    pub enabled: bool,
    pub focusable: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InputKey {
    Character(char),
    Escape,
    Tab,
    BackTab,
    Enter,
    Backspace,
    Delete,
    Up,
    Down,
    Left,
    Right,
    Home,
    End,
    PageUp,
    PageDown,
    Function(u8),
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "these flags represent independent capabilities or concurrent state, not mutually exclusive alternatives"
)]
pub struct InputModifiers {
    pub control: bool,
    pub alt: bool,
    pub shift: bool,
    pub super_key: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PointerAction {
    Down,
    Up,
    Drag,
    Move,
    ScrollUp,
    ScrollDown,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TuiInput {
    Key {
        key: InputKey,
        modifiers: InputModifiers,
    },
    Pointer {
        x: u16,
        y: u16,
        action: PointerAction,
        button: u8,
        modifiers: InputModifiers,
    },
    Paste(String),
    Dismiss,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InputDisposition {
    Consumed,
    Pass,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HostFocus {
    Composer,
    Overlay,
    UserRequest,
    PlanReview,
    PlanView,
    TranscriptExpansion,
    Goal,
}

/// Native eligibility is supplied by the frontend; priority and routing live here.
#[derive(Clone, Copy, Debug, Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "these flags represent independent capabilities or concurrent state, not mutually exclusive alternatives"
)]
pub struct HostInputState {
    pub overlay: bool,
    pub user_request: bool,
    pub plan_review: bool,
    pub plan_view: bool,
    pub transcript_expansion: bool,
    pub goal: bool,
}

impl HostInputState {
    fn focus(self) -> HostFocus {
        if self.overlay {
            HostFocus::Overlay
        } else if self.user_request {
            HostFocus::UserRequest
        } else if self.plan_review {
            HostFocus::PlanReview
        } else if self.plan_view {
            HostFocus::PlanView
        } else if self.transcript_expansion {
            HostFocus::TranscriptExpansion
        } else if self.goal {
            HostFocus::Goal
        } else {
            HostFocus::Composer
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FocusTarget {
    Host(HostFocus),
    Surface {
        owner: TuiOwner,
        generation: ContributionGeneration,
        handler: Option<InputHandlerId>,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InputOutcome {
    Consumed,
    Native(HostFocus),
    Reserved,
}

#[async_trait]
pub trait TuiInputHandler: Send + Sync {
    async fn input(
        &self,
        generation: ContributionGeneration,
        handler: InputHandlerId,
        input: TuiInput,
    ) -> Result<InputDisposition, String>;
}

#[derive(Clone)]
pub(super) struct InputSource {
    pub gate: mimir_runtime::UseGate,
    pub handler: Arc<dyn TuiInputHandler>,
}

#[derive(Default)]
pub(super) struct InteractionState {
    pub sources: BTreeMap<TuiOwner, InputSource>,
    pub dismissed: BTreeSet<ContributionGeneration>,
    pub prepared: Vec<PreparedSurface>,
    pub focus: Option<FocusTarget>,
    pub remembered: BTreeMap<Option<ContributionGeneration>, FocusTarget>,
    pub modal: Option<ContributionGeneration>,
    pub view: Option<ContributionGeneration>,
    pub host: HostInputState,
}

impl BrokerState {
    pub(super) fn live(&self, stored: &StoredContribution) -> bool {
        stored.publication.load(Ordering::Acquire)
            && !self.input.dismissed.contains(&stored.generation)
            && self
                .input
                .sources
                .get(&stored.owner)
                .is_none_or(|source| source.gate.is_accepting())
    }

    fn current_surface(&self, owner: &TuiOwner, generation: ContributionGeneration) -> bool {
        self.contributions
            .get(&generation)
            .is_some_and(|stored| &stored.owner == owner && self.live(stored))
    }

    fn targets(&self) -> Vec<FocusTarget> {
        if self.input.host.overlay && self.input.modal.is_none() {
            return vec![FocusTarget::Host(HostFocus::Overlay)];
        }
        let mut targets = Vec::new();
        for surface in &self.input.prepared {
            if !self.current_surface(&surface.owner, surface.generation)
                || self
                    .input
                    .modal
                    .is_some_and(|modal| surface.generation != modal)
            {
                continue;
            }
            let mut any = false;
            for (row, handler) in rows(&surface.scene) {
                if row >= surface.content_area().height {
                    continue;
                }
                if surface.scene.callbacks.iter().any(|callback| {
                    callback.handler == handler && callback.enabled && callback.focusable
                }) {
                    let target = FocusTarget::Surface {
                        owner: surface.owner.clone(),
                        generation: surface.generation,
                        handler: Some(handler),
                    };
                    if !targets.contains(&target) {
                        targets.push(target);
                    }
                    any = true;
                }
            }
            if !any
                && matches!(
                    surface.kind,
                    SurfaceKind::Overlay { .. } | SurfaceKind::View { .. }
                )
            {
                targets.push(FocusTarget::Surface {
                    owner: surface.owner.clone(),
                    generation: surface.generation,
                    handler: None,
                });
            }
        }
        if self.input.modal.is_none() {
            targets.push(FocusTarget::Host(self.input.host.focus()));
        }
        targets
    }

    pub(super) fn reconcile_input(&mut self) {
        self.input
            .prepared
            .retain(|surface| self.contributions.contains_key(&surface.generation));
        self.input
            .dismissed
            .retain(|generation| self.contributions.contains_key(generation));
        self.input.remembered.retain(|view, target| {
            view.is_none_or(|generation| self.contributions.contains_key(&generation))
                && match target {
                    FocusTarget::Host(_) => true,
                    FocusTarget::Surface { generation, .. } => {
                        self.contributions.contains_key(generation)
                    }
                }
        });
        let modal = self
            .input
            .prepared
            .iter()
            .rev()
            .find(|surface| {
                self.current_surface(&surface.owner, surface.generation)
                    && matches!(surface.kind, SurfaceKind::Overlay { modal: true })
            })
            .map(|surface| surface.generation);
        let changed_scope = self.input.modal != modal || self.input.view != self.selected_view;
        if changed_scope
            && self.input.modal.is_none()
            && let Some(focus) = self.input.focus.take()
        {
            self.input.remembered.insert(self.input.view, focus);
        }
        self.input.modal = modal;
        self.input.view = self.selected_view;
        let targets = self.targets();
        if changed_scope {
            self.input.focus = if modal.is_none() {
                self.input
                    .remembered
                    .get(&self.selected_view)
                    .filter(|target| targets.contains(target))
                    .cloned()
            } else {
                None
            };
        }
        if self
            .input
            .focus
            .as_ref()
            .is_none_or(|focus| !targets.contains(focus))
        {
            self.input.focus = if modal.is_none() && self.selected_view.is_none() {
                targets
                    .iter()
                    .find(|target| matches!(target, FocusTarget::Host(_)))
                    .cloned()
            } else {
                None
            }
            .or_else(|| targets.first().cloned());
        }
    }
}

fn rows(scene: &SceneSnapshot) -> Vec<(u16, InputHandlerId)> {
    let mut row = 0u16;
    let mut handlers = Vec::new();
    for block in &scene.blocks {
        match block {
            SceneBlock::Line(line) => {
                if let Some(handler) = line.callback {
                    handlers.push((row, handler));
                }
                row = row.saturating_add(1);
            }
            SceneBlock::List(lines) => {
                for line in lines {
                    if let Some(handler) = line.callback {
                        handlers.push((row, handler));
                    }
                    row = row.saturating_add(1);
                }
            }
            SceneBlock::Spacer(height) => row = row.saturating_add(*height),
            _ => row = row.saturating_add(1),
        }
    }
    handlers
}

impl TuiBrokerService {
    fn prepare_input(&self) {
        let preparation = self
            .inner
            .state
            .lock()
            .ok()
            .and_then(|state| state.preparation);
        if let Some((width, height, theme, host)) = preparation {
            self.prepare(width, height, theme, host);
        }
    }

    #[must_use]
    pub fn host_focus(&self) -> HostFocus {
        self.inner
            .state
            .lock()
            .map_or(HostFocus::Composer, |state| state.input.host.focus())
    }

    pub(crate) fn check_current(
        &self,
        owner: &TuiOwner,
        generation: ContributionGeneration,
    ) -> Result<(), TuiBrokerError> {
        let state = self
            .inner
            .state
            .lock()
            .map_err(|_| TuiBrokerError::Unavailable)?;
        if state
            .contributions
            .get(&generation)
            .is_some_and(|stored| &stored.owner == owner)
            && state
                .input
                .sources
                .get(owner)
                .is_none_or(|source| source.gate.is_accepting())
        {
            Ok(())
        } else {
            Err(TuiBrokerError::StaleGeneration(generation.get()))
        }
    }

    pub(crate) fn references_handler(&self, owner: &TuiOwner, handler: InputHandlerId) -> bool {
        self.inner.state.lock().is_ok_and(|state| {
            state.contributions.values().any(|stored| {
                &stored.owner == owner
                    && std::iter::once(&stored.contribution.scenes.wide)
                        .chain(stored.contribution.scenes.narrow.iter())
                        .chain(stored.contribution.scenes.tiny.iter())
                        .any(|scene| {
                            scene
                                .callbacks
                                .iter()
                                .any(|callback| callback.handler == handler)
                        })
            })
        })
    }

    ///
    /// # Errors
    ///
    /// Returns an error if this owner no longer owns the surface generation or broker state is unavailable.
    pub fn withdraw_surface(
        &self,
        owner: &TuiOwner,
        generation: ContributionGeneration,
    ) -> Result<(), TuiBrokerError> {
        self.withdraw(owner, generation)
    }

    ///
    /// # Errors
    ///
    /// Returns an error if this owner no longer owns the surface generation or broker state is unavailable.
    pub fn invalidate(
        &self,
        owner: &TuiOwner,
        generation: ContributionGeneration,
    ) -> Result<(), TuiBrokerError> {
        self.check_current(owner, generation)?;
        self.inner.changes.send_replace(self.revision());
        Ok(())
    }

    pub(crate) fn dismiss_from_source(
        &self,
        owner: &TuiOwner,
        generation: ContributionGeneration,
    ) -> Result<(), TuiBrokerError> {
        self.check_current(owner, generation)?;
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| TuiBrokerError::Unavailable)?;
        if !state
            .contributions
            .get(&generation)
            .is_some_and(|stored| matches!(stored.contribution.kind, SurfaceKind::Overlay { .. }))
        {
            return Err(TuiBrokerError::StaleGeneration(generation.get()));
        }
        if state.input.dismissed.insert(generation) {
            let revision = bump_revision(&mut state);
            drop(state);
            self.inner.changes.send_replace(revision);
        }
        Ok(())
    }

    pub(crate) fn bind_input_source(
        &self,
        owner: TuiOwner,
        gate: mimir_runtime::UseGate,
        handler: Arc<dyn TuiInputHandler>,
    ) -> Result<(), TuiBrokerError> {
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| TuiBrokerError::Unavailable)?;
        let closing = gate.clone();
        let inner = Arc::downgrade(&self.inner);
        tokio::spawn(async move {
            closing.closed().await;
            if let Some(inner) = inner.upgrade()
                && let Ok(mut state) = inner.state.lock()
            {
                let revision = bump_revision(&mut state);
                inner.changes.send_replace(revision);
            }
        });
        state
            .input
            .sources
            .insert(owner, InputSource { gate, handler });
        Ok(())
    }

    pub fn set_host_input(&self, host: HostInputState) {
        if let Ok(mut state) = self.inner.state.lock() {
            state.input.host = host;
            state.reconcile_input();
        }
    }

    #[must_use]
    pub fn focus_target(&self) -> Option<FocusTarget> {
        self.prepare_input();
        let mut state = self.inner.state.lock().ok()?;
        state.reconcile_input();
        state.input.focus.clone()
    }

    ///
    /// # Errors
    ///
    /// Returns an error for a stale/unpublished surface, an invalid handler, or unavailable broker state.
    pub fn focus(
        &self,
        owner: &TuiOwner,
        generation: ContributionGeneration,
        handler: InputHandlerId,
    ) -> Result<(), TuiBrokerError> {
        self.prepare_input();
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| TuiBrokerError::Unavailable)?;
        state.reconcile_input();
        let target = FocusTarget::Surface {
            owner: owner.clone(),
            generation,
            handler: Some(handler),
        };
        if !state.targets().contains(&target) {
            return Err(TuiBrokerError::StaleGeneration(generation.get()));
        }
        state.input.focus = Some(target);
        let revision = bump_revision(&mut state);
        drop(state);
        self.inner.changes.send_replace(revision);
        Ok(())
    }

    ///
    /// # Errors
    ///
    /// Returns an error if the generation is not a current view owned by this caller or broker state is unavailable.
    pub fn activate_view(
        &self,
        owner: &TuiOwner,
        generation: ContributionGeneration,
    ) -> Result<(), TuiBrokerError> {
        {
            let state = self
                .inner
                .state
                .lock()
                .map_err(|_| TuiBrokerError::Unavailable)?;
            if !state.current_surface(owner, generation) {
                return Err(TuiBrokerError::StaleGeneration(generation.get()));
            }
        }
        self.select_view(Some(generation))
    }

    ///
    /// # Errors
    ///
    /// Returns an error if the surface is stale, unpublished, or unavailable.
    pub fn present(
        &self,
        owner: &TuiOwner,
        generation: ContributionGeneration,
    ) -> Result<(), TuiBrokerError> {
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| TuiBrokerError::Unavailable)?;
        let stored = state
            .contributions
            .get(&generation)
            .ok_or(TuiBrokerError::StaleGeneration(generation.get()))?;
        if &stored.owner != owner
            || !matches!(stored.contribution.kind, SurfaceKind::Overlay { .. })
            || !stored.publication.load(Ordering::Acquire)
            || state
                .input
                .sources
                .get(owner)
                .is_some_and(|source| !source.gate.is_accepting())
        {
            return Err(TuiBrokerError::StaleGeneration(generation.get()));
        }
        state.input.dismissed.remove(&generation);
        let revision = bump_revision(&mut state);
        drop(state);
        self.inner.changes.send_replace(revision);
        Ok(())
    }

    /// Dismissal changes host state before delivery. Even a failed callback cannot reopen it.
    ///
    /// # Errors
    ///
    /// Returns an error if the surface cannot be resolved or its dismissal callback fails.
    pub async fn dismiss(
        &self,
        owner: &TuiOwner,
        generation: ContributionGeneration,
    ) -> Result<(), String> {
        self.prepare_input();
        let callback = {
            let mut state = self
                .inner
                .state
                .lock()
                .map_err(|_| "TUI Broker unavailable".to_string())?;
            let stored = state
                .contributions
                .get(&generation)
                .ok_or_else(|| "stale TUI surface".to_string())?;
            if &stored.owner != owner
                || !matches!(stored.contribution.kind, SurfaceKind::Overlay { .. })
            {
                return Err("stale TUI overlay".to_string());
            }
            if state.input.dismissed.contains(&generation) {
                return Ok(());
            }
            if !state.current_surface(owner, generation) {
                return Err("retiring TUI surface".to_string());
            }
            let handler = state
                .input
                .prepared
                .iter()
                .find(|surface| surface.generation == generation)
                .and_then(|surface| {
                    surface
                        .scene
                        .callbacks
                        .iter()
                        .find(|callback| callback.enabled)
                        .map(|callback| callback.handler)
                });
            let callback = state
                .input
                .sources
                .get(owner)
                .cloned()
                .zip(handler)
                .map(|(source, handler)| {
                    let borrow = source.gate.acquire().map_err(|error| error.to_string())?;
                    Ok::<_, String>((source, handler, borrow))
                })
                .transpose()?;
            state.input.dismissed.insert(generation);
            let revision = bump_revision(&mut state);
            state.reconcile_input();
            self.inner.changes.send_replace(revision);
            callback
        };
        if let Some((source, handler, _borrow)) = callback {
            source
                .handler
                .input(generation, handler, TuiInput::Dismiss)
                .await?;
        }
        Ok(())
    }

    /// One event has one address. Errors and stale completion are terminal, never Pass.
    ///
    /// # Errors
    ///
    /// Returns an error if input routing cannot resolve broker state or a guest input callback fails.
    #[expect(
        clippy::too_many_lines,
        reason = "input dispatch is an ordered state machine for focus, questions, overlays, and guest handlers"
    )]
    pub async fn route_input(&self, input: TuiInput) -> Result<InputOutcome, String> {
        self.prepare_input();
        if matches!(&input, TuiInput::Key { key: InputKey::Character('c' | 'C'), modifiers } if modifiers.control)
        {
            return Ok(InputOutcome::Reserved);
        }
        if self.route_question(&input)? {
            return Ok(InputOutcome::Consumed);
        }
        let dismissal = {
            let mut state = self
                .inner
                .state
                .lock()
                .map_err(|_| "TUI Broker unavailable".to_string())?;
            state.reconcile_input();
            if matches!(
                &input,
                TuiInput::Key {
                    key: InputKey::Escape,
                    ..
                }
            ) && !(state.input.host.overlay && state.input.modal.is_none())
            {
                state
                    .input
                    .prepared
                    .iter()
                    .rev()
                    .find(|surface| {
                        state.current_surface(&surface.owner, surface.generation)
                            && matches!(surface.kind, SurfaceKind::Overlay { .. })
                            && state
                                .input
                                .modal
                                .is_none_or(|modal| modal == surface.generation)
                    })
                    .filter(|surface| matches!(surface.owner, TuiOwner::Guest { .. }))
                    .map(|surface| (surface.owner.clone(), surface.generation))
            } else {
                None
            }
        };
        if let Some((owner, generation)) = dismissal {
            self.dismiss(&owner, generation).await?;
            return Ok(InputOutcome::Consumed);
        }
        let (source, generation, handler, borrow, target, view, modal) = {
            let mut state = self
                .inner
                .state
                .lock()
                .map_err(|_| "TUI Broker unavailable".to_string())?;
            state.reconcile_input();
            if state.input.host.overlay && state.input.modal.is_none() {
                return Ok(InputOutcome::Native(HostFocus::Overlay));
            }
            let target = if let TuiInput::Pointer { x, y, action, .. } = &input {
                let hit = state.input.prepared.iter().rev().find(|surface| {
                    state.current_surface(&surface.owner, surface.generation)
                        && state
                            .input
                            .modal
                            .is_none_or(|modal| modal == surface.generation)
                        && *x >= surface.area.x
                        && *y >= surface.area.y
                        && *x < surface.area.x.saturating_add(surface.area.width)
                        && *y < surface.area.y.saturating_add(surface.area.height)
                });
                if let Some(surface) = hit {
                    let content = surface.content_area();
                    let handler = rows(&surface.scene)
                        .into_iter()
                        .find(|(row, handler)| {
                            *x >= content.x
                                && *x < content.x.saturating_add(content.width)
                                && *row < content.height
                                && content.y.saturating_add(*row) == *y
                                && surface.scene.callbacks.iter().any(|callback| {
                                    callback.handler == *handler && callback.enabled
                                })
                        })
                        .map(|(_, handler)| handler);
                    let target = FocusTarget::Surface {
                        owner: surface.owner.clone(),
                        generation: surface.generation,
                        handler,
                    };
                    if *action == PointerAction::Down && state.targets().contains(&target) {
                        state.input.focus = Some(target.clone());
                    }
                    Some(target)
                } else if state.input.modal.is_some() {
                    None
                } else {
                    Some(FocusTarget::Host(state.input.host.focus()))
                }
            } else {
                state.input.focus.clone()
            };
            let Some(target) = target else {
                return Ok(InputOutcome::Consumed);
            };
            if let FocusTarget::Host(host) = target {
                if matches!(&input, TuiInput::Key { key: InputKey::Tab, modifiers } if modifiers.control)
                {
                    cycle_focus(&mut state, false);
                    return Ok(InputOutcome::Consumed);
                }
                return Ok(InputOutcome::Native(host));
            }
            let FocusTarget::Surface {
                ref owner,
                generation,
                handler,
            } = target
            else {
                unreachable!()
            };
            if matches!(owner, TuiOwner::Native(_)) {
                return Ok(InputOutcome::Native(state.input.host.focus()));
            }
            let Some(handler) = handler else {
                return Ok(InputOutcome::Consumed);
            };
            let source = state
                .input
                .sources
                .get(owner)
                .cloned()
                .ok_or_else(|| "TUI handler has no active source".to_string())?;
            let borrow = source.gate.acquire().map_err(|error| error.to_string())?;
            (
                source,
                generation,
                handler,
                borrow,
                target,
                state.selected_view,
                state.input.modal,
            )
        };
        let outcome = source
            .handler
            .input(generation, handler, input.clone())
            .await;
        drop(borrow);
        let outcome = outcome?;
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| "TUI Broker unavailable".to_string())?;
        state.reconcile_input();
        let FocusTarget::Surface { owner, .. } = &target else {
            unreachable!()
        };
        if !state.current_surface(owner, generation)
            || state.selected_view != view
            || state.input.modal != modal
        {
            return Ok(InputOutcome::Consumed);
        }
        Ok(match outcome {
            InputDisposition::Consumed => InputOutcome::Consumed,
            InputDisposition::Pass => fallback(&mut state, &input),
        })
    }
}

fn cycle_focus(state: &mut BrokerState, backwards: bool) {
    let targets = state.targets();
    if targets.is_empty() {
        return;
    }
    let index = state
        .input
        .focus
        .as_ref()
        .and_then(|focus| targets.iter().position(|target| target == focus))
        .unwrap_or(0);
    let index = if backwards {
        (index + targets.len() - 1) % targets.len()
    } else {
        (index + 1) % targets.len()
    };
    state.input.focus = Some(targets[index].clone());
}

fn fallback(state: &mut BrokerState, input: &TuiInput) -> InputOutcome {
    if let TuiInput::Key {
        key: InputKey::Tab | InputKey::BackTab,
        ..
    } = input
    {
        cycle_focus(
            state,
            matches!(
                input,
                TuiInput::Key {
                    key: InputKey::BackTab,
                    ..
                }
            ),
        );
        InputOutcome::Consumed
    } else if state.input.modal.is_some() {
        InputOutcome::Consumed
    } else {
        InputOutcome::Native(state.input.host.focus())
    }
}
