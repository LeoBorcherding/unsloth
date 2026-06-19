use std::collections::HashMap;

use crate::state::PromptEditor;
use crate::state::prompt::TextEdit;
use crate::state::selection;

#[derive(Debug, Clone)]
pub struct ModelOverlay {
    pub filter: PromptEditor,
    pub mode: ModelOverlayMode,
    pub selected: usize,
    pub choices: Vec<ModelChoice>,
    pub hidden_models: HashMap<String, Vec<String>>,
    pub default_provider: Option<String>,
    pub default_model: Option<String>,
    pub errors: Vec<String>,
    pub message: Option<String>,
}

impl ModelOverlay {
    pub fn new(
        choices: Vec<ModelChoice>,
        hidden_models: HashMap<String, Vec<String>>,
        selected_provider: Option<&str>,
        selected_model: Option<&str>,
    ) -> Self {
        let visible_count = choices
            .iter()
            .filter(|choice| !choice.is_hidden_in(&hidden_models))
            .count();
        let selected = choices
            .iter()
            .filter(|choice| !choice.is_hidden_in(&hidden_models))
            .position(|choice| {
                Some(choice.provider_id.as_str()) == selected_provider
                    && Some(choice.model.as_str()) == selected_model
            })
            .map_or_else(
                || usize::from(visible_count > 0),
                |index| index.saturating_add(1),
            );
        Self {
            filter: PromptEditor::new(),
            mode: ModelOverlayMode::Select,
            selected,
            choices,
            hidden_models,
            default_provider: selected_provider.map(str::to_string),
            default_model: selected_model.map(str::to_string),
            errors: Vec::new(),
            message: None,
        }
    }

    pub fn visible_choices(&self) -> Vec<ModelChoice> {
        self.filtered_choices(false)
    }

    pub fn managed_choices(&self) -> Vec<ModelChoice> {
        self.filtered_choices(true)
    }

    pub fn selected_action(&self) -> ModelOverlayAction {
        match self.mode {
            ModelOverlayMode::Select => {
                if self.selected == 0 {
                    return ModelOverlayAction::ConnectProvider;
                }
                if self.choices.is_empty() {
                    return ModelOverlayAction::None;
                }
                let choices = self.visible_choices();
                if self.selected == choices.len().saturating_add(1) {
                    ModelOverlayAction::ManageModels
                } else {
                    choices
                        .get(self.selected.saturating_sub(1))
                        .cloned()
                        .map_or(ModelOverlayAction::None, ModelOverlayAction::SelectModel)
                }
            }
            ModelOverlayMode::Manage => self
                .managed_choices()
                .get(self.selected)
                .cloned()
                .map_or(ModelOverlayAction::None, ModelOverlayAction::ToggleModel),
        }
    }

    pub fn selectable_count(&self) -> usize {
        match self.mode {
            ModelOverlayMode::Select if self.choices.is_empty() => 1,
            ModelOverlayMode::Select => self.visible_choices().len().saturating_add(2),
            ModelOverlayMode::Manage => self.managed_choices().len(),
        }
    }

    pub fn show_manage(&mut self) {
        self.mode = ModelOverlayMode::Manage;
        self.selected = 0;
        self.clamp_selection();
    }

    pub fn show_selector(&mut self) {
        self.mode = ModelOverlayMode::Select;
        self.selected = 0;
        self.clamp_selection();
    }

    pub fn is_default(&self, choice: &ModelChoice) -> bool {
        self.default_provider.as_deref() == Some(choice.provider_id.as_str())
            && self.default_model.as_deref() == Some(choice.model.as_str())
    }

    pub fn is_hidden(&self, choice: &ModelChoice) -> bool {
        choice.is_hidden_in(&self.hidden_models)
    }

    pub fn set_hidden(&mut self, choice: &ModelChoice, hidden: bool) {
        let models = self
            .hidden_models
            .entry(choice.provider_id.clone())
            .or_default();
        if hidden {
            if !models.iter().any(|model| model == &choice.model) {
                models.push(choice.model.clone());
                models.sort();
            }
        } else {
            models.retain(|model| model != &choice.model);
        }
        if models.is_empty() {
            self.hidden_models.remove(&choice.provider_id);
        }
        self.clamp_selection();
    }

    fn filtered_choices(&self, include_hidden: bool) -> Vec<ModelChoice> {
        let filter = self.filter.text();
        let filter = filter.trim();
        self.choices
            .iter()
            .filter(|choice| include_hidden || !self.is_hidden(choice))
            .filter(|choice| filter.is_empty() || choice.matches(filter))
            .cloned()
            .collect()
    }

    pub fn select_previous(&mut self) {
        self.selected = selection::previous_index(self.selected, self.selectable_count());
    }

    pub fn select_next(&mut self) {
        self.selected = selection::next_index(self.selected, self.selectable_count());
    }

    pub(crate) fn apply_filter_edit(&mut self, edit: TextEdit) {
        self.filter.apply_edit(edit);
        self.clamp_selection();
    }

    pub fn clamp_selection(&mut self) {
        self.selected = selection::clamp_index(self.selected, self.selectable_count());
    }

    pub fn add_error(&mut self, error: String) {
        self.message = None;
        self.errors.push(error);
    }

    pub(super) fn insert_paste_text(&mut self, text: &str) -> bool {
        self.filter.insert_str(text);
        self.clamp_selection();
        true
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelOverlayMode {
    Select,
    Manage,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelOverlayAction {
    None,
    ConnectProvider,
    SelectModel(ModelChoice),
    ManageModels,
    ToggleModel(ModelChoice),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelChoice {
    pub provider_id: String,
    pub provider_name: String,
    pub model: String,
    pub model_name: Option<String>,
    pub context_window_tokens: Option<u64>,
}

impl ModelChoice {
    pub fn new(provider_id: String, provider_name: String, model: String) -> Self {
        Self {
            provider_id,
            provider_name,
            model,
            model_name: None,
            context_window_tokens: None,
        }
    }

    pub fn with_name(
        provider_id: String,
        provider_name: String,
        model: String,
        model_name: Option<String>,
        context_window_tokens: Option<u64>,
    ) -> Self {
        Self {
            provider_id,
            provider_name,
            model,
            model_name,
            context_window_tokens,
        }
    }

    pub fn display_label(&self) -> String {
        let model = self.model_name.as_deref().unwrap_or(&self.model);
        format!("{}/{model}", self.provider_name)
    }

    fn matches(&self, filter: &str) -> bool {
        let filter = filter.to_lowercase();
        self.provider_id.to_lowercase().contains(&filter)
            || self.provider_name.to_lowercase().contains(&filter)
            || self.model.to_lowercase().contains(&filter)
            || self
                .model_name
                .as_ref()
                .is_some_and(|name| name.to_lowercase().contains(&filter))
    }

    fn is_hidden_in(&self, hidden_models: &HashMap<String, Vec<String>>) -> bool {
        hidden_models
            .get(&self.provider_id)
            .is_some_and(|models| models.iter().any(|model| model == &self.model))
    }
}
