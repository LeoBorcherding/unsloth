use crate::state::{PromptEditor, selection};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandId {
    Login,
    Sessions,
    Codebase,
    Plan,
    Help,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommandItem {
    pub id: CommandId,
    pub name: &'static str,
    pub description: &'static str,
}

const COMMANDS: &[CommandItem] = &[
    CommandItem {
        id: CommandId::Login,
        name: "/login",
        description: "Connect model",
    },
    CommandItem {
        id: CommandId::Sessions,
        name: "/sessions",
        description: "Switch session",
    },
    CommandItem {
        id: CommandId::Codebase,
        name: "/codebase",
        description: "Codebase Mode settings",
    },
    CommandItem {
        id: CommandId::Plan,
        name: "/plan",
        description: "Toggle Plan Mode",
    },
    CommandItem {
        id: CommandId::Help,
        name: "/help",
        description: "Show keyboard shortcuts",
    },
];

#[derive(Debug, Clone)]
pub struct CommandPalette {
    pub filter: PromptEditor,
    pub selected: usize,
}

impl CommandPalette {
    pub fn new() -> Self {
        Self {
            filter: PromptEditor::new(),
            selected: 0,
        }
    }

    pub fn inline() -> Self {
        let mut filter = PromptEditor::new();
        filter.insert_str("/");
        Self {
            filter,
            selected: 0,
        }
    }

    pub fn dialog() -> Self {
        Self::new()
    }

    pub fn filter_text(&self) -> String {
        self.filter.text().trim_start_matches('/').to_lowercase()
    }

    pub fn is_bare_slash(&self) -> bool {
        self.filter.text() == "/"
    }

    pub fn filtered_commands(&self) -> Vec<CommandItem> {
        filtered_commands(&self.filter_text())
    }

    pub fn selected_command(&self) -> Option<CommandItem> {
        self.filtered_commands().get(self.selected).copied()
    }

    pub fn select_previous(&mut self) {
        let len = self.filtered_commands().len();
        self.selected = selection::previous_index(self.selected, len);
    }

    pub fn select_next(&mut self) {
        let len = self.filtered_commands().len();
        self.selected = selection::next_index(self.selected, len);
    }

    pub fn clamp_selection(&mut self) {
        let len = self.filtered_commands().len();
        self.selected = selection::clamp_index(self.selected, len);
    }
}

impl Default for CommandPalette {
    fn default() -> Self {
        Self::new()
    }
}

pub fn filtered_commands(filter: &str) -> Vec<CommandItem> {
    if filter.trim().is_empty() {
        return COMMANDS.to_vec();
    }

    let needle = filter.trim_start_matches('/').to_lowercase();
    COMMANDS
        .iter()
        .copied()
        .filter(|command| {
            command
                .name
                .trim_start_matches('/')
                .to_lowercase()
                .contains(&needle)
                || command.description.to_lowercase().contains(&needle)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_commands_without_slash() {
        let commands = filtered_commands("log");

        assert_eq!(commands.len(), 1);
        assert_eq!(commands[0].id, CommandId::Login);
    }

    #[test]
    fn filters_commands_with_slash() {
        let commands = filtered_commands("/help");

        assert_eq!(commands.len(), 1);
        assert_eq!(commands[0].id, CommandId::Help);
    }

    #[test]
    fn includes_sessions_command() {
        let commands = filtered_commands("sess");

        assert_eq!(commands.len(), 1);
        assert_eq!(commands[0].id, CommandId::Sessions);
    }

    #[test]
    fn includes_codebase_command() {
        let commands = filtered_commands("code");

        assert_eq!(commands.len(), 1);
        assert_eq!(commands[0].id, CommandId::Codebase);
    }
}
