use crate::state::PromptEditor;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandId {
    Login,
    Sessions,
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
        description: "connect model provider",
    },
    CommandItem {
        id: CommandId::Sessions,
        name: "/sessions",
        description: "browse saved sessions",
    },
    CommandItem {
        id: CommandId::Help,
        name: "/help",
        description: "show keyboard shortcuts",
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

    pub fn filter_text(&self) -> String {
        self.filter.text().trim_start_matches('/').to_lowercase()
    }

    pub fn filtered_commands(&self) -> Vec<CommandItem> {
        filtered_commands(&self.filter_text())
    }

    pub fn selected_command(&self) -> Option<CommandItem> {
        self.filtered_commands().get(self.selected).copied()
    }

    pub fn select_previous(&mut self) {
        let len = self.filtered_commands().len();
        if len == 0 {
            self.selected = 0;
        } else if self.selected == 0 {
            self.selected = len - 1;
        } else {
            self.selected -= 1;
        }
    }

    pub fn select_next(&mut self) {
        let len = self.filtered_commands().len();
        if len == 0 {
            self.selected = 0;
        } else {
            self.selected = (self.selected + 1) % len;
        }
    }

    pub fn clamp_selection(&mut self) {
        let len = self.filtered_commands().len();
        self.selected = self.selected.min(len.saturating_sub(1));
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
}
