//! State for the `/agents` run, catalog, and widget dialog.

use crate::{
    config::{AgentWidgetMode, SubagentSettings},
    state::{TextEdit, TextEditor},
    subagents::runs::{SubagentSnapshot, SubagentStatus, SubagentType},
};

// These bounded choices cover useful interactive values without turning a compact modal into a
// numeric form. Values loaded from disk advance to the next larger choice before wrapping.
const CONCURRENCY_CHOICES: [usize; 5] = [1, 2, 4, 8, 16];
const TIMEOUT_CHOICES: [u64; 5] = [300, 600, 1_200, 1_800, 3_600];

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum AgentsSection {
    #[default]
    Runs,
    Subagents,
    Settings,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RunActionChoice {
    Steer,
    Stop,
}

impl RunActionChoice {
    pub(crate) const fn index(self) -> usize {
        match self {
            Self::Steer => 0,
            Self::Stop => 1,
        }
    }

    const fn toggled(self) -> Self {
        match self {
            Self::Steer => Self::Stop,
            Self::Stop => Self::Steer,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum AgentsRunMode {
    List,
    Actions {
        run_id: String,
        selected: RunActionChoice,
        can_steer: bool,
    },
    Steering {
        run_id: String,
        message: Box<TextEditor>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SubagentSetting {
    Widget,
    MaxConcurrent,
    DefaultTimeout,
}

impl SubagentSetting {
    pub(crate) const fn from_index(index: usize) -> Self {
        match index {
            1 => Self::MaxConcurrent,
            2 => Self::DefaultTimeout,
            _ => Self::Widget,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum AgentsAction {
    None,
    Stop(String),
    Steer {
        run_id: String,
        message: String,
    },
    Refresh,
    SetSettings {
        settings: SubagentSettings,
        changed: SubagentSetting,
    },
}

#[derive(Debug, Clone)]
pub struct AgentsOverlay {
    pub(crate) section: AgentsSection,
    pub(crate) selected: usize,
    pub(crate) runs: Vec<SubagentSnapshot>,
    pub(crate) definitions: Vec<SubagentType>,
    pub(crate) catalog_warnings: Vec<String>,
    pub(crate) settings: SubagentSettings,
    pub(crate) run_mode: AgentsRunMode,
}

impl AgentsOverlay {
    pub(crate) fn new(
        runs: Vec<SubagentSnapshot>,
        definitions: Vec<SubagentType>,
        catalog_warnings: Vec<String>,
        settings: SubagentSettings,
    ) -> Self {
        Self {
            section: AgentsSection::Runs,
            selected: 0,
            runs,
            definitions,
            catalog_warnings,
            settings,
            run_mode: AgentsRunMode::List,
        }
    }

    pub(crate) fn refresh(
        &mut self,
        runs: Vec<SubagentSnapshot>,
        definitions: Vec<SubagentType>,
        catalog_warnings: Vec<String>,
    ) -> bool {
        let changed = self.runs != runs
            || self.definitions != definitions
            || self.catalog_warnings != catalog_warnings;
        self.runs = runs;
        self.definitions = definitions;
        self.catalog_warnings = catalog_warnings;
        if self
            .run_mode_id()
            .is_some_and(|run_id| !self.is_active_run(run_id))
        {
            self.run_mode = AgentsRunMode::List;
        }
        self.clamp_selection();
        changed
    }

    pub(crate) fn select_previous(&mut self) {
        match &mut self.run_mode {
            AgentsRunMode::Actions {
                selected,
                can_steer,
                ..
            } if *can_steer => *selected = selected.toggled(),
            AgentsRunMode::Actions { .. } | AgentsRunMode::Steering { .. } => {}
            AgentsRunMode::List => {
                let count = self.row_count();
                if count > 0 {
                    self.selected = self.selected.checked_sub(1).unwrap_or(count - 1);
                }
            }
        }
    }

    pub(crate) fn select_next(&mut self) {
        match &mut self.run_mode {
            AgentsRunMode::Actions {
                selected,
                can_steer,
                ..
            } if *can_steer => *selected = selected.toggled(),
            AgentsRunMode::Actions { .. } | AgentsRunMode::Steering { .. } => {}
            AgentsRunMode::List => {
                let count = self.row_count();
                if count > 0 {
                    self.selected = (self.selected + 1) % count;
                }
            }
        }
    }

    pub(crate) fn previous_section(&mut self) {
        if !matches!(&self.run_mode, AgentsRunMode::List) {
            return;
        }
        self.section = match self.section {
            AgentsSection::Runs => AgentsSection::Settings,
            AgentsSection::Subagents => AgentsSection::Runs,
            AgentsSection::Settings => AgentsSection::Subagents,
        };
        self.selected = 0;
    }

    pub(crate) fn next_section(&mut self) {
        if !matches!(&self.run_mode, AgentsRunMode::List) {
            return;
        }
        self.section = match self.section {
            AgentsSection::Runs => AgentsSection::Subagents,
            AgentsSection::Subagents => AgentsSection::Settings,
            AgentsSection::Settings => AgentsSection::Runs,
        };
        self.selected = 0;
    }

    pub(crate) fn back(&mut self) -> bool {
        match &self.run_mode {
            AgentsRunMode::Steering { run_id, .. } => {
                self.run_mode = AgentsRunMode::Actions {
                    run_id: run_id.clone(),
                    selected: RunActionChoice::Steer,
                    can_steer: true,
                };
                true
            }
            AgentsRunMode::Actions { .. } => {
                self.run_mode = AgentsRunMode::List;
                true
            }
            AgentsRunMode::List => false,
        }
    }

    pub(crate) fn activate(&mut self) -> AgentsAction {
        match &self.run_mode {
            AgentsRunMode::Actions {
                run_id,
                selected,
                can_steer,
            } => {
                let run_id = run_id.clone();
                match selected {
                    RunActionChoice::Steer if *can_steer => {
                        self.run_mode = AgentsRunMode::Steering {
                            run_id,
                            message: Box::new(TextEditor::new()),
                        };
                        AgentsAction::None
                    }
                    RunActionChoice::Steer | RunActionChoice::Stop => {
                        self.run_mode = AgentsRunMode::List;
                        AgentsAction::Stop(run_id)
                    }
                }
            }
            AgentsRunMode::Steering { run_id, message } => {
                let text = message.text();
                let text = text.trim();
                if text.is_empty() {
                    return AgentsAction::None;
                }
                let action = AgentsAction::Steer {
                    run_id: run_id.clone(),
                    message: text.to_string(),
                };
                self.run_mode = AgentsRunMode::List;
                action
            }
            AgentsRunMode::List => self.activate_list(),
        }
    }

    pub(crate) fn apply_message_edit(&mut self, edit: TextEdit) -> bool {
        let AgentsRunMode::Steering { message, .. } = &mut self.run_mode else {
            return false;
        };
        message.apply_edit(edit)
    }

    pub(crate) const fn is_steering(&self) -> bool {
        matches!(&self.run_mode, AgentsRunMode::Steering { .. })
    }

    pub(crate) fn insert_paste_text(&mut self, text: &str) -> bool {
        let AgentsRunMode::Steering { message, .. } = &mut self.run_mode else {
            return false;
        };
        message.insert_str(text);
        true
    }

    pub(crate) fn selected_definition(&self) -> Option<&SubagentType> {
        if self.section != AgentsSection::Subagents {
            return None;
        }
        self.definitions.get(self.selected)
    }

    pub(crate) fn selected_catalog_warning(&self) -> Option<&str> {
        if self.section != AgentsSection::Subagents {
            return None;
        }
        self.selected
            .checked_sub(self.definitions.len())
            .and_then(|index| self.catalog_warnings.get(index))
            .map(String::as_str)
    }

    pub(crate) fn increase_selected_setting(&mut self) -> AgentsAction {
        self.change_selected_setting(true)
    }

    pub(crate) fn decrease_selected_setting(&mut self) -> AgentsAction {
        self.change_selected_setting(false)
    }

    fn activate_list(&mut self) -> AgentsAction {
        match self.section {
            AgentsSection::Runs => {
                if let Some((run_id, can_steer)) = self
                    .runs
                    .get(self.selected)
                    .filter(|run| !run.status.is_terminal())
                    .map(|run| (run.id.clone(), run.status == SubagentStatus::Running))
                {
                    self.run_mode = AgentsRunMode::Actions {
                        run_id,
                        selected: if can_steer {
                            RunActionChoice::Steer
                        } else {
                            RunActionChoice::Stop
                        },
                        can_steer,
                    };
                }
                AgentsAction::None
            }
            AgentsSection::Subagents => AgentsAction::Refresh,
            AgentsSection::Settings => self.increase_selected_setting(),
        }
    }

    fn change_selected_setting(&mut self, increase: bool) -> AgentsAction {
        let changed = SubagentSetting::from_index(self.selected);
        match changed {
            SubagentSetting::Widget => {
                self.settings.widget_mode = match (self.settings.widget_mode, increase) {
                    (AgentWidgetMode::Background, true) | (AgentWidgetMode::Off, false) => {
                        AgentWidgetMode::All
                    }
                    (AgentWidgetMode::All, true) | (AgentWidgetMode::Background, false) => {
                        AgentWidgetMode::Off
                    }
                    (AgentWidgetMode::Off, true) | (AgentWidgetMode::All, false) => {
                        AgentWidgetMode::Background
                    }
                };
            }
            SubagentSetting::MaxConcurrent => {
                self.settings.max_concurrent = if increase {
                    next_choice(self.settings.max_concurrent, &CONCURRENCY_CHOICES)
                } else {
                    previous_choice(self.settings.max_concurrent, &CONCURRENCY_CHOICES)
                };
            }
            SubagentSetting::DefaultTimeout => {
                self.settings.default_timeout_seconds = if increase {
                    next_choice(self.settings.default_timeout_seconds, &TIMEOUT_CHOICES)
                } else {
                    previous_choice(self.settings.default_timeout_seconds, &TIMEOUT_CHOICES)
                };
            }
        }
        AgentsAction::SetSettings {
            settings: self.settings.clone(),
            changed,
        }
    }

    fn run_mode_id(&self) -> Option<&str> {
        match &self.run_mode {
            AgentsRunMode::Actions { run_id, .. } | AgentsRunMode::Steering { run_id, .. } => {
                Some(run_id)
            }
            AgentsRunMode::List => None,
        }
    }

    fn is_active_run(&self, run_id: &str) -> bool {
        self.runs
            .iter()
            .any(|run| run.id == run_id && !run.status.is_terminal())
    }

    fn row_count(&self) -> usize {
        match self.section {
            AgentsSection::Runs => self.runs.len(),
            AgentsSection::Subagents => self
                .definitions
                .len()
                .saturating_add(self.catalog_warnings.len())
                .max(1),
            AgentsSection::Settings => 3,
        }
    }

    fn clamp_selection(&mut self) {
        self.selected = self.selected.min(self.row_count().saturating_sub(1));
    }
}

fn next_choice<T: Copy + Ord>(current: T, choices: &[T]) -> T {
    choices
        .iter()
        .copied()
        .find(|choice| *choice > current)
        .unwrap_or_else(|| {
            choices
                .first()
                .copied()
                .expect("setting choices must not be empty")
        })
}

fn previous_choice<T: Copy + Ord>(current: T, choices: &[T]) -> T {
    choices
        .iter()
        .copied()
        .rev()
        .find(|choice| *choice < current)
        .unwrap_or_else(|| {
            choices
                .last()
                .copied()
                .expect("setting choices must not be empty")
        })
}

// Rust guideline compliant 2026-02-21
