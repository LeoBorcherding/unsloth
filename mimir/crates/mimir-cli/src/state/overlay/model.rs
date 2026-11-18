use std::collections::HashMap;

use mimir_provider::registry::ProviderSpec;

use super::LoginOverlay;
use crate::state::{ListTop, TextEdit, TextEditor};

/// Keyboard target while browsing. Typing always edits the shared query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFocus {
    Providers,
    Models,
}

/// What the dialog body shows. Setup owns the provider's authentication state; Pending waits for
/// the transition that configures the selected model.
#[derive(Debug, Clone)]
pub enum ModelPhase {
    Browse,
    Setup(Box<LoginOverlay>),
    Pending { transition: u64 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelNotice {
    Info(String),
    Error(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderStatus {
    Configured,
    Unconfigured,
    Checking,
    Reachable,
    Unreachable,
    Plugin,
    /// A validated custom draft that is saved only when one of its models is selected.
    Staged,
}

impl ProviderStatus {
    pub const fn label(self, compact: bool) -> &'static str {
        match self {
            Self::Configured => "Configured",
            Self::Unconfigured if compact => "Setup",
            Self::Unconfigured => "Not configured",
            Self::Checking => "Checking",
            Self::Reachable => "Reachable",
            Self::Unreachable => "Unreachable",
            Self::Plugin => "Plugin",
            Self::Staged => "Not saved",
        }
    }
}

/// What F6 does for an already usable provider. Plugin-only and keyless native providers
/// have no saved setup to change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reconfigure {
    /// Reopen a saved custom provider's form under the same ID.
    Edit,
    /// Replace a native provider's saved key.
    Key,
    /// Repeat an OAuth sign-in.
    Reconnect,
}

impl Reconfigure {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Edit => "edit",
            Self::Key => "new key",
            Self::Reconnect => "reconnect",
        }
    }
}

/// One provider row of the inventory projection. `spec` is absent for plugin-only providers,
/// which have no native authentication.
#[derive(Debug, Clone)]
pub struct ProviderEntry {
    pub id: String,
    pub name: String,
    pub status: ProviderStatus,
    /// Whether provider-specific policy permits selecting this provider's models.
    pub eligible: bool,
    /// Listed only while the search query matches it, so catalog providers nobody set up
    /// do not bury the ones in use.
    pub search_only: bool,
    pub spec: Option<ProviderSpec>,
}

/// The model dialog's read-only view of runtime-owned catalogs, credentials and settings.
#[derive(Debug, Clone, Default)]
pub struct ModelInventory {
    pub providers: Vec<ProviderEntry>,
    pub models: Vec<ModelChoice>,
    pub hidden_models: HashMap<String, Vec<String>>,
    pub project_controls_visibility: bool,
    pub current: Option<(String, String)>,
    pub default: Option<(String, String)>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ProviderKey {
    Provider(String),
    Staged,
    Custom,
}

/// A provider row after applying the query and the hidden-row filter.
#[derive(Debug, Clone)]
pub struct ProviderRow<'a> {
    pub key: ProviderKey,
    pub name: &'a str,
    pub id: &'a str,
    pub status: Option<ProviderStatus>,
    pub eligible: bool,
    pub models: Vec<&'a ModelChoice>,
    pub visible: usize,
    pub hidden: usize,
}

impl ProviderRow<'_> {
    /// Why a provider row offers no models to select.
    pub fn empty_reason(&self) -> String {
        let name = self.name;
        if self.hidden > 0 {
            return "All models are hidden. F4 shows hidden models.".to_string();
        }
        if !self.eligible {
            return format!("{name} models need a credential saved through setup.");
        }
        match self.status {
            Some(ProviderStatus::Checking) => {
                format!("Still checking whether {name} is reachable.")
            }
            Some(ProviderStatus::Unreachable) => {
                format!("{name} is unreachable. Start it, then F5.")
            }
            Some(ProviderStatus::Plugin) => format!("{name} has no models in its plugin catalog."),
            _ => format!("No models are available from {name}. F5 refreshes."),
        }
    }
}

#[derive(Debug, Clone)]
struct StagedProvider {
    login: Box<LoginOverlay>,
    id: String,
    name: String,
    models: Vec<ModelChoice>,
}

/// What the dialog remembers about one provider's model list while it is open.
#[derive(Debug, Clone, Default)]
struct ProviderMemory {
    highlight: Option<String>,
    top: ListTop<String>,
}

const CUSTOM_PROVIDER_LABEL: &str = "+ Custom provider";

#[derive(Debug, Clone)]
pub struct ModelOverlay {
    pub query: TextEditor,
    pub focus: ModelFocus,
    pub phase: ModelPhase,
    pub show_hidden: bool,
    /// Scroll offset of the F3 details view when it is open.
    pub details: Option<u16>,
    pub notice: Option<ModelNotice>,
    /// Identity of this inventory for late reachability results.
    pub generation: u64,
    pub refresh_request: Option<u64>,
    inventory: ModelInventory,
    staged: Option<StagedProvider>,
    provider: ProviderKey,
    provider_top: ListTop<ProviderKey>,
    memory: HashMap<ProviderKey, ProviderMemory>,
}

impl ModelOverlay {
    pub fn new(inventory: ModelInventory, generation: u64) -> Self {
        let mut overlay = Self {
            query: TextEditor::new(),
            focus: ModelFocus::Providers,
            phase: ModelPhase::Browse,
            show_hidden: false,
            details: None,
            notice: None,
            generation,
            refresh_request: None,
            inventory,
            staged: None,
            provider: ProviderKey::Custom,
            provider_top: ListTop::default(),
            memory: HashMap::new(),
        };
        overlay.seed_highlight();
        overlay
    }

    /// Highlights the saved default when it is visible, otherwise the first visible model.
    fn seed_highlight(&mut self) {
        let visible = |choice: &&ModelChoice| !choice.is_hidden_in(&self.inventory.hidden_models);
        let default = self.inventory.default.clone();
        let target = default
            .as_ref()
            .and_then(|(provider, model)| {
                self.inventory
                    .models
                    .iter()
                    .filter(visible)
                    .find(|choice| &choice.provider_id == provider && &choice.model == model)
            })
            .or_else(|| {
                default.as_ref().and_then(|(provider, _)| {
                    self.inventory
                        .models
                        .iter()
                        .filter(visible)
                        .find(|choice| &choice.provider_id == provider)
                })
            })
            .or_else(|| self.inventory.models.iter().find(visible))
            .cloned();
        if let Some(choice) = target {
            self.provider = ProviderKey::Provider(choice.provider_id.clone());
            self.highlight_model(choice.model.clone());
            self.focus = ModelFocus::Models;
        } else if let Some(row) = self.provider_rows().first() {
            self.provider = row.key.clone();
        }
    }

    pub fn inventory(&self) -> &ModelInventory {
        &self.inventory
    }

    /// Whether an empty search leaves some providers out of the list.
    pub fn hides_providers(&self) -> bool {
        self.inventory
            .providers
            .iter()
            .any(|entry| entry.search_only)
    }

    pub fn query_text(&self) -> String {
        self.query.text().trim().to_lowercase()
    }

    pub fn provider_rows(&self) -> Vec<ProviderRow<'_>> {
        let query = self.query_text();
        let mut rows = Vec::new();
        for entry in &self.inventory.providers {
            if entry.search_only && query.is_empty() {
                continue;
            }
            let models = self
                .inventory
                .models
                .iter()
                .filter(|choice| choice.provider_id == entry.id);
            if let Some(row) = self.row(
                ProviderKey::Provider(entry.id.clone()),
                &entry.name,
                &entry.id,
                Some(entry.status),
                entry.eligible,
                models,
                &query,
            ) {
                rows.push(row);
            }
        }
        if let Some(staged) = &self.staged
            && let Some(row) = self.row(
                ProviderKey::Staged,
                &staged.name,
                &staged.id,
                Some(ProviderStatus::Staged),
                true,
                staged.models.iter(),
                &query,
            )
        {
            rows.push(row);
        }
        if query.is_empty() || "custom provider".contains(&query) {
            rows.push(ProviderRow {
                key: ProviderKey::Custom,
                name: CUSTOM_PROVIDER_LABEL,
                id: "",
                status: None,
                eligible: true,
                models: Vec::new(),
                visible: 0,
                hidden: 0,
            });
        }
        rows
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one provider row is assembled from its identity and filtered models"
    )]
    fn row<'a>(
        &'a self,
        key: ProviderKey,
        name: &'a str,
        id: &'a str,
        status: Option<ProviderStatus>,
        eligible: bool,
        models: impl Iterator<Item = &'a ModelChoice>,
        query: &str,
    ) -> Option<ProviderRow<'a>> {
        let provider_match = query.is_empty() || provider_matches(id, name, query);
        let matching = models
            .filter(|choice| provider_match || choice.matches(query))
            .collect::<Vec<_>>();
        let hidden = matching
            .iter()
            .filter(|choice| self.is_hidden(choice))
            .count();
        let visible = matching.len() - hidden;
        let models = matching
            .into_iter()
            .filter(|choice| self.show_hidden || !self.is_hidden(choice))
            .collect::<Vec<_>>();
        (provider_match || !models.is_empty()).then_some(ProviderRow {
            key,
            name,
            id,
            status,
            eligible,
            models,
            visible,
            hidden,
        })
    }

    /// Hidden models that match the query but are filtered out of every provider row.
    pub fn hidden_only_matches(&self) -> usize {
        if self.show_hidden {
            return 0;
        }
        let query = self.query_text();
        self.inventory
            .providers
            .iter()
            .map(|entry| (entry.id.as_str(), entry.name.as_str()))
            .chain(
                self.staged
                    .iter()
                    .map(|staged| (staged.id.as_str(), staged.name.as_str())),
            )
            .map(|(id, name)| {
                let provider_match = query.is_empty() || provider_matches(id, name, &query);
                self.models_of(id)
                    .filter(|choice| self.is_hidden(choice))
                    .filter(|choice| provider_match || choice.matches(&query))
                    .count()
            })
            .sum()
    }

    fn models_of<'a>(&'a self, provider_id: &'a str) -> impl Iterator<Item = &'a ModelChoice> {
        self.inventory
            .models
            .iter()
            .chain(self.staged.iter().flat_map(|staged| staged.models.iter()))
            .filter(move |choice| choice.provider_id == provider_id)
    }

    /// The previewed provider: the remembered one while it matches, otherwise the first match.
    pub fn selected_provider_index(&self, rows: &[ProviderRow<'_>]) -> Option<usize> {
        rows.iter()
            .position(|row| row.key == self.provider)
            .or_else(|| (!rows.is_empty()).then_some(0))
    }

    pub fn selected_model_index(&self, row: &ProviderRow<'_>) -> Option<usize> {
        let highlight = self
            .memory
            .get(&row.key)
            .and_then(|memory| memory.highlight.as_ref());
        row.models
            .iter()
            .position(|choice| Some(&choice.model) == highlight)
            .or_else(|| (!row.models.is_empty()).then_some(0))
    }

    pub fn selected_row(&self) -> Option<ProviderRow<'_>> {
        let mut rows = self.provider_rows();
        let index = self.selected_provider_index(&rows)?;
        Some(rows.swap_remove(index))
    }

    pub fn selected_model(&self) -> Option<ModelChoice> {
        let row = self.selected_row()?;
        let index = self.selected_model_index(&row)?;
        row.models.get(index).map(|choice| (*choice).clone())
    }

    /// The provider the rows preview, which every action on the highlighted row acts on.
    fn previewed_key(&self) -> Option<ProviderKey> {
        let rows = self.provider_rows();
        let index = self.selected_provider_index(&rows)?;
        Some(rows[index].key.clone())
    }

    pub fn selected_provider_entry(&self) -> Option<&ProviderEntry> {
        let Some(ProviderKey::Provider(id)) = self.previewed_key() else {
            return None;
        };
        self.inventory.providers.iter().find(|entry| entry.id == id)
    }

    /// The F6 action for the previewed provider.
    pub fn reconfiguration(&self) -> Option<Reconfigure> {
        let entry = self.selected_provider_entry()?;
        let spec = entry.spec.as_ref()?;
        if LoginOverlay::edits_custom(spec) {
            Some(Reconfigure::Edit)
        } else if entry.status != ProviderStatus::Configured {
            None
        } else if LoginOverlay::provider_uses_chatgpt_oauth(spec) {
            Some(Reconfigure::Reconnect)
        } else {
            Some(Reconfigure::Key)
        }
    }

    /// Starts the F6 setup for the previewed provider, reusing the native setup stages.
    pub fn begin_reconfiguration(&mut self) {
        let Some(action) = self.reconfiguration() else {
            return;
        };
        let Some(spec) = self
            .selected_provider_entry()
            .and_then(|entry| entry.spec.clone())
        else {
            return;
        };
        self.begin_setup(match action {
            Reconfigure::Edit => LoginOverlay::edit_custom(spec),
            Reconfigure::Key | Reconfigure::Reconnect => LoginOverlay::for_provider(spec),
        });
    }

    pub fn staged_is_selected(&self) -> bool {
        self.previewed_key() == Some(ProviderKey::Staged)
    }

    pub fn move_selection(&mut self, delta: isize) {
        let rows = self.provider_rows();
        match self.focus {
            ModelFocus::Providers => {
                let Some(index) = self.selected_provider_index(&rows) else {
                    return;
                };
                let next = step(index, rows.len(), delta);
                self.provider = rows[next].key.clone();
            }
            ModelFocus::Models => {
                let Some(index) = self.selected_provider_index(&rows) else {
                    return;
                };
                let row = &rows[index];
                let Some(model) = self.selected_model_index(row) else {
                    return;
                };
                let next = step(model, row.models.len(), delta);
                let key = row.key.clone();
                let model = row.models[next].model.clone();
                self.provider = key;
                self.highlight_model(model);
            }
        }
    }

    pub const fn toggle_focus(&mut self) {
        self.focus = match self.focus {
            ModelFocus::Providers => ModelFocus::Models,
            ModelFocus::Models => ModelFocus::Providers,
        };
    }

    fn reconcile_selection(&mut self) {
        let rows = self.provider_rows();
        let Some(index) = self.selected_provider_index(&rows) else {
            return;
        };
        let row = &rows[index];
        let key = row.key.clone();
        let highlight = self
            .selected_model_index(row)
            .map(|index| row.models[index].model.clone());
        self.provider = key.clone();
        if let Some(highlight) = highlight {
            self.memory.entry(key).or_default().highlight = Some(highlight);
        }
    }

    pub(crate) fn apply_query_edit(&mut self, edit: TextEdit) {
        self.query.apply_edit(edit);
        self.reconcile_selection();
    }

    pub fn clear_query(&mut self) {
        self.query.clear();
        self.reconcile_selection();
    }

    pub(super) fn insert_paste_text(&mut self, text: &str) -> bool {
        match &mut self.phase {
            ModelPhase::Setup(login) => login.insert_paste_text(text),
            ModelPhase::Pending { .. } => false,
            ModelPhase::Browse if self.details.is_some() => false,
            ModelPhase::Browse => {
                self.query.insert_str(text);
                self.reconcile_selection();
                true
            }
        }
    }

    pub fn toggle_show_hidden(&mut self) {
        self.show_hidden = !self.show_hidden;
        self.reconcile_selection();
    }

    pub fn is_hidden(&self, choice: &ModelChoice) -> bool {
        choice.is_hidden_in(&self.inventory.hidden_models)
    }

    pub fn is_current(&self, choice: &ModelChoice) -> bool {
        choice.is_identity(self.inventory.current.as_ref())
    }

    pub fn is_default(&self, choice: &ModelChoice) -> bool {
        choice.is_identity(self.inventory.default.as_ref())
    }

    /// The row that keeps the highlight when `choice` leaves the visible-only list: the next
    /// row, or the previous one at the end.
    pub fn visible_neighbor(&self, choice: &ModelChoice) -> Option<String> {
        let row = self.selected_row()?;
        let index = row
            .models
            .iter()
            .position(|candidate| candidate.same_identity(choice))?;
        row.models
            .get(index + 1)
            .or_else(|| {
                index
                    .checked_sub(1)
                    .and_then(|previous| row.models.get(previous))
            })
            .map(|neighbor| neighbor.model.clone())
    }

    pub fn highlight_model(&mut self, model: String) {
        let key = self
            .previewed_key()
            .unwrap_or_else(|| self.provider.clone());
        self.memory.entry(key).or_default().highlight = Some(model);
    }

    /// First visible row of the provider list, keeping the previewed provider in view.
    pub fn provider_start(&self, rows: &[ProviderRow<'_>], selected: usize, page: usize) -> usize {
        self.provider_top
            .start(rows.iter().map(|row| &row.key), selected, page)
    }

    /// First visible row of one provider's model list, which remembers its own position.
    pub fn model_start(&self, row: &ProviderRow<'_>, selected: usize, page: usize) -> usize {
        self.model_top(&row.key).start(
            row.models.iter().map(|choice| &choice.model),
            selected,
            page,
        )
    }

    fn model_top(&self, key: &ProviderKey) -> ListTop<String> {
        self.memory
            .get(key)
            .map(|memory| memory.top.clone())
            .unwrap_or_default()
    }

    /// Commits the windows that navigation just moved, for the provider list and the previewed
    /// provider's model list.
    pub fn reveal(&mut self, page: usize) {
        let rows = self.provider_rows();
        let Some(selected) = self.selected_provider_index(&rows) else {
            return;
        };
        let provider_top =
            self.provider_top
                .revealed(rows.iter().map(|row| &row.key), selected, page);
        let row = &rows[selected];
        let key = row.key.clone();
        let model_top = self.selected_model_index(row).map(|index| {
            self.model_top(&key).revealed(
                row.models.iter().map(|choice| &choice.model),
                index,
                page,
            )
        });
        self.provider_top = provider_top;
        if let Some(top) = model_top {
            self.memory.entry(key).or_default().top = top;
        }
    }

    pub fn focus_provider(&mut self, provider_id: &str) {
        self.provider = ProviderKey::Provider(provider_id.to_string());
        self.focus = ModelFocus::Models;
    }

    /// Replaces the projection while keeping reachability already known for the same endpoint.
    /// Returns the providers whose endpoint this dialog has not probed yet.
    pub fn replace_inventory(&mut self, mut inventory: ModelInventory) -> Vec<ProviderSpec> {
        let mut unprobed = Vec::new();
        for entry in &mut inventory.providers {
            if entry.status != ProviderStatus::Checking {
                continue;
            }
            let Some(spec) = &entry.spec else {
                continue;
            };
            match self.provider_at_endpoint(spec) {
                Some(previous) => entry.status = previous.status,
                None => unprobed.push(spec.clone()),
            }
        }
        self.inventory = inventory;
        self.reconcile_selection();
        unprobed
    }

    pub fn provider_at_endpoint(&self, queried: &ProviderSpec) -> Option<&ProviderEntry> {
        self.inventory.providers.iter().find(|entry| {
            entry
                .spec
                .as_ref()
                .is_some_and(|spec| crate::config::same_provider_endpoint(spec, queried))
        })
    }

    pub fn set_current(&mut self, current: Option<(String, String)>) {
        self.inventory.current = current;
    }

    pub fn replace_hidden_models(
        &mut self,
        hidden_models: HashMap<String, Vec<String>>,
        project_controls_visibility: bool,
    ) {
        self.inventory.hidden_models = hidden_models;
        self.inventory.project_controls_visibility = project_controls_visibility;
        self.reconcile_selection();
    }

    /// Starts a new reachability round. Probes from earlier rounds no longer apply, and every
    /// endpoint that needs no credential is checked again. Returns the endpoints to probe.
    pub fn restart_reachability(&mut self, generation: u64) -> Vec<ProviderSpec> {
        self.generation = generation;
        self.inventory
            .providers
            .iter_mut()
            .filter(|entry| {
                matches!(
                    entry.status,
                    ProviderStatus::Checking
                        | ProviderStatus::Reachable
                        | ProviderStatus::Unreachable
                )
            })
            .filter_map(|entry| {
                entry.status = ProviderStatus::Checking;
                entry.spec.clone()
            })
            .collect()
    }

    /// Accepts a probe only for this dialog and the exact endpoint it queried.
    pub fn update_reachability(
        &mut self,
        generation: u64,
        queried: &ProviderSpec,
        reachable: bool,
    ) -> bool {
        if generation != self.generation {
            return false;
        }
        let Some(entry) = self.inventory.providers.iter_mut().find(|entry| {
            entry
                .spec
                .as_ref()
                .is_some_and(|spec| crate::config::same_provider_endpoint(spec, queried))
        }) else {
            return false;
        };
        if !matches!(
            entry.status,
            ProviderStatus::Checking | ProviderStatus::Reachable | ProviderStatus::Unreachable
        ) {
            return false;
        }
        entry.status = if reachable {
            ProviderStatus::Reachable
        } else {
            ProviderStatus::Unreachable
        };
        true
    }

    pub fn info(&mut self, message: impl Into<String>) {
        self.notice = Some(ModelNotice::Info(message.into()));
    }

    pub fn error(&mut self, message: impl Into<String>) {
        self.notice = Some(ModelNotice::Error(message.into()));
    }

    pub fn begin_setup(&mut self, login: LoginOverlay) {
        self.details = None;
        self.notice = None;
        self.phase = ModelPhase::Setup(Box::new(login));
    }

    /// Setup for the highlighted custom row: the staged draft when one exists, so its fields can
    /// be revised, otherwise a blank form.
    pub fn custom_setup(&self) -> LoginOverlay {
        self.staged
            .as_ref()
            .map_or_else(LoginOverlay::custom, |staged| {
                let mut login = (*staged.login).clone();
                login.open_custom_connection();
                login
            })
    }

    pub fn leave_setup(&mut self) {
        self.phase = ModelPhase::Browse;
    }

    pub fn setup_mut(&mut self) -> Option<&mut LoginOverlay> {
        match &mut self.phase {
            ModelPhase::Setup(login) => Some(login),
            ModelPhase::Browse | ModelPhase::Pending { .. } => None,
        }
    }

    /// Keeps a validated custom draft browsable without saving it.
    pub fn stage_custom(&mut self, login: LoginOverlay) {
        let id = login
            .custom_provider_id()
            .unwrap_or_else(|_| "custom".to_string());
        let name = login.provider_name();
        let models = login
            .models
            .iter()
            .map(|model| ModelChoice::new(id.clone(), name.clone(), model.id.clone()))
            .collect();
        self.staged = Some(StagedProvider {
            login: Box::new(login),
            id,
            name,
            models,
        });
        self.provider = ProviderKey::Staged;
        self.focus = ModelFocus::Models;
        self.phase = ModelPhase::Browse;
    }

    pub fn staged_login(&self) -> Option<&LoginOverlay> {
        self.staged.as_ref().map(|staged| &*staged.login)
    }

    pub fn clear_staged(&mut self) {
        self.staged = None;
    }

    pub fn begin_pending(&mut self, transition: u64) {
        self.details = None;
        self.phase = ModelPhase::Pending { transition };
    }

    pub const fn is_pending(&self, transition: u64) -> bool {
        matches!(self.phase, ModelPhase::Pending { transition: pending } if pending == transition)
    }

    pub fn fail_pending(&mut self, error: impl Into<String>) {
        self.phase = ModelPhase::Browse;
        self.error(error);
    }
}

fn step(index: usize, len: usize, delta: isize) -> usize {
    if len == 0 {
        return 0;
    }
    let last = len - 1;
    if delta < 0 {
        index.saturating_sub(delta.unsigned_abs())
    } else {
        index.saturating_add(delta.unsigned_abs()).min(last)
    }
}

fn provider_matches(id: &str, name: &str, query: &str) -> bool {
    id.to_lowercase().contains(query)
        || name.to_lowercase().contains(query)
        || (id == "chatgpt" && "openai".contains(query))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelChoice {
    pub provider_id: String,
    pub provider_name: String,
    pub model: String,
    pub model_name: Option<String>,
}

impl ModelChoice {
    pub fn new(provider_id: String, provider_name: String, model: String) -> Self {
        Self {
            provider_id,
            provider_name,
            model,
            model_name: None,
        }
    }

    pub fn with_name(
        provider_id: String,
        provider_name: String,
        model: String,
        model_name: Option<String>,
    ) -> Self {
        Self {
            provider_id,
            provider_name,
            model,
            model_name,
        }
    }

    pub fn display_name(&self) -> &str {
        self.model_name.as_deref().unwrap_or(&self.model)
    }

    pub fn display_label(&self) -> String {
        format!("{}/{}", self.provider_name, self.display_name())
    }

    pub fn qualified_id(&self) -> String {
        format!("{}/{}", self.provider_id, self.model)
    }

    pub fn same_identity(&self, other: &Self) -> bool {
        self.provider_id == other.provider_id && self.model == other.model
    }

    fn is_identity(&self, identity: Option<&(String, String)>) -> bool {
        identity
            .is_some_and(|(provider, model)| provider == &self.provider_id && model == &self.model)
    }

    fn matches(&self, query: &str) -> bool {
        self.model.to_lowercase().contains(query)
            || self
                .model_name
                .as_ref()
                .is_some_and(|name| name.to_lowercase().contains(query))
    }

    fn is_hidden_in(&self, hidden_models: &HashMap<String, Vec<String>>) -> bool {
        hidden_models
            .get(&self.provider_id)
            .is_some_and(|models| models.iter().any(|model| model == &self.model))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn choice(provider: &str, model: &str) -> ModelChoice {
        ModelChoice::with_name(
            provider.to_string(),
            provider.to_uppercase(),
            model.to_string(),
            None,
        )
    }

    fn entry(id: &str, status: ProviderStatus) -> ProviderEntry {
        ProviderEntry {
            id: id.to_string(),
            name: id.to_uppercase(),
            status,
            eligible: true,
            search_only: false,
            spec: None,
        }
    }

    fn inventory() -> ModelInventory {
        ModelInventory {
            providers: vec![
                entry("alpha", ProviderStatus::Configured),
                entry("beta", ProviderStatus::Configured),
                entry("gamma", ProviderStatus::Unconfigured),
            ],
            models: vec![
                choice("alpha", "a-one"),
                choice("alpha", "a-two"),
                choice("alpha", "shared"),
                choice("beta", "b-one"),
                choice("beta", "shared"),
            ],
            hidden_models: HashMap::from([("beta".to_string(), vec!["shared".to_string()])]),
            project_controls_visibility: false,
            current: Some(("alpha".to_string(), "a-one".to_string())),
            default: Some(("beta".to_string(), "b-one".to_string())),
        }
    }

    fn type_query(overlay: &mut ModelOverlay, text: &str) {
        for character in text.chars() {
            overlay.apply_query_edit(TextEdit::plain_char(character));
        }
    }

    fn names(overlay: &ModelOverlay) -> Vec<(String, Vec<String>)> {
        overlay
            .provider_rows()
            .iter()
            .map(|row| {
                (
                    row.name.to_string(),
                    row.models
                        .iter()
                        .map(|choice| choice.model.clone())
                        .collect(),
                )
            })
            .collect()
    }

    #[test]
    fn open_highlights_the_saved_default_and_focuses_models() {
        let overlay = ModelOverlay::new(inventory(), 1);

        assert_eq!(overlay.focus, ModelFocus::Models);
        assert_eq!(overlay.selected_model(), Some(choice("beta", "b-one")));
        assert!(overlay.is_default(&choice("beta", "b-one")));
        assert!(overlay.is_current(&choice("alpha", "a-one")));
    }

    #[test]
    fn hidden_default_is_not_highlighted_and_stays_the_default() {
        let mut inventory = inventory();
        inventory.default = Some(("beta".to_string(), "shared".to_string()));

        let overlay = ModelOverlay::new(inventory, 1);

        assert_eq!(overlay.selected_model(), Some(choice("beta", "b-one")));
        assert!(overlay.is_default(&choice("beta", "shared")));
    }

    #[test]
    fn query_matches_provider_names_or_individual_models() {
        let mut overlay = ModelOverlay::new(inventory(), 1);

        type_query(&mut overlay, "ALPHA");
        assert_eq!(
            names(&overlay),
            vec![(
                "ALPHA".to_string(),
                vec![
                    "a-one".to_string(),
                    "a-two".to_string(),
                    "shared".to_string()
                ]
            )]
        );

        overlay.clear_query();
        type_query(&mut overlay, "shared");
        assert_eq!(
            names(&overlay),
            vec![("ALPHA".to_string(), vec!["shared".to_string()])]
        );
        assert_eq!(overlay.hidden_only_matches(), 1);

        overlay.toggle_show_hidden();
        assert_eq!(
            names(&overlay),
            vec![
                ("ALPHA".to_string(), vec!["shared".to_string()]),
                ("BETA".to_string(), vec!["shared".to_string()]),
            ]
        );
        assert_eq!(overlay.query.text(), "shared");
    }

    #[test]
    fn clearing_search_keeps_the_previewed_provider_and_model() {
        let mut overlay = ModelOverlay::new(inventory(), 1);
        overlay.move_selection(1);
        assert_eq!(overlay.selected_model(), Some(choice("beta", "b-one")));

        type_query(&mut overlay, "a-t");
        assert_eq!(overlay.selected_model(), Some(choice("alpha", "a-two")));

        overlay.clear_query();
        assert_eq!(overlay.selected_model(), Some(choice("alpha", "a-two")));
    }

    #[test]
    fn search_only_providers_appear_only_while_the_search_matches_them() {
        let mut with_catalog = inventory();
        with_catalog.providers.push(ProviderEntry {
            search_only: true,
            ..entry("catalog", ProviderStatus::Unconfigured)
        });
        let mut overlay = ModelOverlay::new(with_catalog, 1);
        let listed = |overlay: &ModelOverlay| {
            overlay
                .provider_rows()
                .iter()
                .map(|row| row.id.to_string())
                .collect::<Vec<_>>()
        };

        assert!(overlay.hides_providers());
        assert!(!listed(&overlay).contains(&"catalog".to_string()));
        type_query(&mut overlay, "cata");
        assert_eq!(listed(&overlay), ["catalog"]);
        overlay.clear_query();
        assert!(!listed(&overlay).contains(&"catalog".to_string()));
        assert!(!ModelOverlay::new(inventory(), 1).hides_providers());
    }

    #[test]
    fn space_and_letters_never_trigger_actions_while_unconfigured_rows_match_by_name() {
        let mut overlay = ModelOverlay::new(inventory(), 1);
        type_query(&mut overlay, "gam ");

        assert_eq!(names(&overlay), vec![("GAMMA".to_string(), Vec::new())]);
        assert_eq!(overlay.selected_model(), None);
    }

    #[test]
    fn hiding_moves_to_the_next_visible_row_or_previous_at_the_end() {
        let mut overlay = ModelOverlay::new(inventory(), 1);
        overlay.focus_provider("alpha");
        overlay.highlight_model("a-two".to_string());

        assert_eq!(
            overlay.visible_neighbor(&choice("alpha", "a-two")),
            Some("shared".to_string())
        );
        assert_eq!(
            overlay.visible_neighbor(&choice("alpha", "shared")),
            Some("a-two".to_string())
        );
    }

    fn spec_entry(spec: ProviderSpec, status: ProviderStatus) -> ProviderEntry {
        ProviderEntry {
            id: spec.id.clone(),
            name: spec.name.clone(),
            status,
            eligible: true,
            search_only: false,
            spec: Some(spec),
        }
    }

    fn builtin(id: &str) -> ProviderSpec {
        mimir_provider::registry::ProviderRegistry::builtin()
            .provider(id)
            .expect("builtin provider")
            .clone()
    }

    fn reconfiguration_of(entry: ProviderEntry) -> (Option<Reconfigure>, ModelOverlay) {
        let id = entry.id.clone();
        let mut overlay = ModelOverlay::new(
            ModelInventory {
                providers: vec![entry],
                ..ModelInventory::default()
            },
            1,
        );
        overlay.focus_provider(&id);
        overlay.toggle_focus();
        (overlay.reconfiguration(), overlay)
    }

    #[test]
    fn f6_offers_only_the_setup_each_provider_can_change() {
        let mut custom = builtin("openrouter");
        custom.id = "custom-local".to_string();
        custom.name = "Local".to_string();
        custom.api_format = mimir_provider::registry::ApiFormat::OpenAiChatCompletions;
        let cases = [
            (
                spec_entry(custom, ProviderStatus::Reachable),
                Some(Reconfigure::Edit),
            ),
            (
                spec_entry(builtin("openrouter"), ProviderStatus::Configured),
                Some(Reconfigure::Key),
            ),
            (
                spec_entry(builtin("chatgpt"), ProviderStatus::Configured),
                Some(Reconfigure::Reconnect),
            ),
            (
                spec_entry(builtin("openrouter"), ProviderStatus::Unconfigured),
                None,
            ),
            (entry("acme-plugin", ProviderStatus::Plugin), None),
        ];
        for (entry, expected) in cases {
            let id = entry.id.clone();
            assert_eq!(reconfiguration_of(entry).0, expected, "{id}");
        }
        assert_eq!(
            [Reconfigure::Edit, Reconfigure::Key, Reconfigure::Reconnect].map(Reconfigure::label),
            ["edit", "new key", "reconnect"]
        );
    }

    #[test]
    fn reconnect_and_key_replacement_reuse_the_native_setup_stages() {
        let (_, mut chatgpt) =
            reconfiguration_of(spec_entry(builtin("chatgpt"), ProviderStatus::Configured));
        chatgpt.begin_reconfiguration();
        let ModelPhase::Setup(login) = &chatgpt.phase else {
            panic!("F6 starts setup");
        };
        assert_eq!(login.stage, crate::state::LoginStage::OAuthMethod);

        let (_, mut keyed) = reconfiguration_of(spec_entry(
            builtin("openrouter"),
            ProviderStatus::Configured,
        ));
        keyed.begin_reconfiguration();
        let ModelPhase::Setup(login) = &keyed.phase else {
            panic!("F6 starts setup");
        };
        assert_eq!(login.stage, crate::state::LoginStage::ProviderApiKey);
        assert_eq!(login.api_key.text(), "");
        assert!(login.editing.is_none());
    }

    fn local_entry(spec: &ProviderSpec) -> ProviderEntry {
        ProviderEntry {
            id: spec.id.clone(),
            name: spec.name.clone(),
            status: ProviderStatus::Checking,
            eligible: true,
            search_only: false,
            spec: Some(spec.clone()),
        }
    }

    fn status_of(overlay: &ModelOverlay, id: &str) -> Option<ProviderStatus> {
        overlay
            .inventory()
            .providers
            .iter()
            .find(|entry| entry.id == id)
            .map(|entry| entry.status)
    }

    #[test]
    fn reachability_requires_this_generation_and_the_queried_endpoint() {
        let spec = mimir_provider::registry::ProviderRegistry::builtin()
            .providers()
            .iter()
            .find(|provider| !provider.requires_auth())
            .expect("a builtin provider without required auth")
            .clone();
        let mut moved = spec.clone();
        moved.base_url = "http://127.0.0.1:1/v1".to_string();
        let mut with_local = inventory();
        with_local.providers.push(local_entry(&spec));
        let mut overlay = ModelOverlay::new(with_local, 7);

        assert!(!overlay.update_reachability(6, &spec, true), "older dialog");
        assert!(
            !overlay.update_reachability(7, &moved, true),
            "other endpoint"
        );
        assert_eq!(
            status_of(&overlay, &spec.id),
            Some(ProviderStatus::Checking)
        );
        assert!(overlay.update_reachability(7, &spec, false));
        assert_eq!(
            status_of(&overlay, &spec.id),
            Some(ProviderStatus::Unreachable)
        );

        let mut same = inventory();
        same.providers.push(local_entry(&spec));
        assert!(
            overlay.replace_inventory(same).is_empty(),
            "same endpoint stays settled"
        );
        assert_eq!(
            status_of(&overlay, &spec.id),
            Some(ProviderStatus::Unreachable)
        );

        let mut changed = inventory();
        changed.providers.push(local_entry(&moved));
        let unprobed = overlay.replace_inventory(changed);
        assert_eq!(
            status_of(&overlay, &spec.id),
            Some(ProviderStatus::Checking)
        );
        assert_eq!(
            unprobed,
            vec![moved.clone()],
            "only the new endpoint needs a probe"
        );
        assert!(
            !overlay.update_reachability(7, &spec, true),
            "old endpoint result"
        );
        assert_eq!(
            status_of(&overlay, &spec.id),
            Some(ProviderStatus::Checking)
        );
        assert!(overlay.update_reachability(7, &moved, true));
        assert_eq!(
            status_of(&overlay, &spec.id),
            Some(ProviderStatus::Reachable)
        );
    }
}
