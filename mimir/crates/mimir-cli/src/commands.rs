use crate::state::{TextEditor, clamp_choice_index, next_choice_index, previous_choice_index};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandId {
    Model,
    Settings,
    Sessions,
    Agents,
    New,
    Tree,
    Init,
    Plan,
    Compress,

    Effort,

    Memory,
    Mcp,
    Quit,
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
        id: CommandId::Model,
        name: "/model",
        description: "Select model",
    },
    CommandItem {
        id: CommandId::Sessions,
        name: "/sessions",
        description: "Switch session",
    },
    CommandItem {
        id: CommandId::Agents,
        name: "/agents",
        description: "Manage subagents",
    },
    CommandItem {
        id: CommandId::Settings,
        name: "/settings",
        description: "Adjust model settings",
    },
    CommandItem {
        id: CommandId::New,
        name: "/new",
        description: "Start fresh session",
    },
    CommandItem {
        id: CommandId::Tree,
        name: "/tree",
        description: "Browse session tree",
    },
    CommandItem {
        id: CommandId::Init,
        name: "/init",
        description: "Create project AGENTS.md",
    },
    CommandItem {
        id: CommandId::Plan,
        name: "/plan",
        description: "Toggle Plan Mode",
    },
    CommandItem {
        id: CommandId::Memory,
        name: "/memory",
        description: "[stats|search] Inspect durable memory diagnostics",
    },
    CommandItem {
        id: CommandId::Mcp,
        name: "/mcp",
        description: "[reload|reconnect [server]] Inspect MCP servers",
    },
    CommandItem {
        id: CommandId::Compress,
        name: "/compress",
        description: "Compress context before the next task; may discard information",
    },
    CommandItem {
        id: CommandId::Effort,
        name: "/effort",
        description: "[off|minimal|low|medium|high|xhigh|max] Set thinking effort",
    },
    CommandItem {
        id: CommandId::Quit,
        name: "/quit",
        description: "Quit Mimir",
    },
    CommandItem {
        id: CommandId::Help,
        name: "/help",
        description: "Show keyboard shortcuts",
    },
];
const DESCRIPTION_MATCH_RANK: u8 = 3;

#[derive(Debug, Clone)]
pub struct CommandPalette {
    pub filter: TextEditor,
    pub selected: usize,
}

impl CommandPalette {
    pub fn new() -> Self {
        Self {
            filter: TextEditor::new(),
            selected: 0,
        }
    }

    pub fn inline() -> Self {
        let mut filter = TextEditor::new();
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
        self.selected = previous_choice_index(self.selected, len);
    }

    pub fn select_next(&mut self) {
        let len = self.filtered_commands().len();
        self.selected = next_choice_index(self.selected, len);
    }

    pub fn clamp_selection(&mut self) {
        let len = self.filtered_commands().len();
        self.selected = clamp_choice_index(self.selected, len);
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

    let filter = filter.trim().trim_start_matches('/');
    let raw_needle = filter.split_whitespace().next().unwrap_or_default();
    let command_prefix_match = COMMANDS
        .iter()
        .any(|command| command_name_matches_filter(*command, raw_needle));
    let has_argument_tail = command_prefix_match
        && filter
            .get(raw_needle.len()..)
            .is_some_and(|tail| tail.chars().next().is_some_and(char::is_whitespace));
    let needle = if has_argument_tail {
        raw_needle.to_lowercase()
    } else {
        filter.to_lowercase()
    };
    let mut matches = COMMANDS
        .iter()
        .copied()
        .filter_map(|command| {
            if has_argument_tail && !command_accepts_arguments(command.id) {
                return None;
            }
            command_match_rank(command, &needle).map(|rank| (rank, command))
        })
        .collect::<Vec<_>>();
    if matches
        .iter()
        .any(|(rank, _)| *rank < DESCRIPTION_MATCH_RANK)
    {
        matches.retain(|(rank, _)| *rank < DESCRIPTION_MATCH_RANK);
    }
    matches.sort_by_key(|(rank, _)| *rank);
    matches.into_iter().map(|(_, command)| command).collect()
}

const COMMAND_ALIASES: &[(CommandId, &str)] = &[
    (CommandId::Quit, "/exit"),
    (CommandId::Sessions, "/resume"),
    (CommandId::New, "/clear"),
];

fn command_names(command: CommandId, canonical_name: &str) -> impl Iterator<Item = &str> {
    std::iter::once(canonical_name).chain(
        COMMAND_ALIASES
            .iter()
            .filter(move |(alias_id, _)| *alias_id == command)
            .map(|(_, alias)| *alias),
    )
}

fn command_accepts_arguments(command: CommandId) -> bool {
    matches!(
        command,
        CommandId::Init | CommandId::Plan | CommandId::Memory | CommandId::Mcp | CommandId::Effort
    )
}

pub fn inline_command_id(text: &str) -> Option<CommandId> {
    let trimmed = text.trim();
    COMMANDS
        .iter()
        .copied()
        .filter(|command| command_is_inline(command.id))
        .find_map(|command| {
            let tail = slash_command_tail_for_id(trimmed, command.id)?;
            if command_accepts_arguments(command.id)
                || command.id == CommandId::Compress
                || tail.is_empty()
            {
                Some(command.id)
            } else {
                None
            }
        })
}

pub fn slash_command_tail_for_id(text: &str, command_id: CommandId) -> Option<&str> {
    let command = COMMANDS.iter().find(|command| command.id == command_id)?;
    command_names(command.id, command.name).find_map(|name| slash_command_tail(text, name))
}

fn command_is_inline(command: CommandId) -> bool {
    matches!(
        command,
        CommandId::New
            | CommandId::Sessions
            | CommandId::Agents
            | CommandId::Tree
            | CommandId::Init
            | CommandId::Plan
            | CommandId::Compress
            | CommandId::Memory
            | CommandId::Mcp
            | CommandId::Quit
            | CommandId::Effort
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum McpCommand {
    Status,
    Reload,
    Reconnect(Option<String>),
}

pub fn parse_mcp_command(tail: &str) -> Result<McpCommand, &'static str> {
    let mut parts = tail.split_whitespace();
    match (parts.next(), parts.next(), parts.next()) {
        (None, None, None) => Ok(McpCommand::Status),
        (Some("reload"), None, None) => Ok(McpCommand::Reload),
        (Some("reconnect"), server, None) => Ok(McpCommand::Reconnect(server.map(str::to_string))),
        _ => Err("Usage: /mcp [reload|reconnect [server]]"),
    }
}

fn command_name_matches_filter(command: CommandItem, filter: &str) -> bool {
    command_names(command.id, command.name).any(|name| {
        name.trim_start_matches('/')
            .to_lowercase()
            .starts_with(&filter.to_lowercase())
    })
}

pub fn slash_command_tail<'a>(text: &'a str, command: &str) -> Option<&'a str> {
    let rest = text.trim().strip_prefix(command)?;
    if rest.is_empty() {
        return Some("");
    }
    if !rest.chars().next().is_some_and(char::is_whitespace) {
        return None;
    }
    Some(rest.trim())
}

fn command_match_rank(command: CommandItem, needle: &str) -> Option<u8> {
    let description = command.description.to_lowercase();
    let names = command_names(command.id, command.name)
        .map(|name| name.trim_start_matches('/').to_lowercase())
        .collect::<Vec<_>>();

    if names.iter().any(|name| name == needle) {
        Some(0)
    } else if names.iter().any(|name| name.starts_with(needle)) {
        Some(1)
    } else if description.contains(needle) {
        Some(DESCRIPTION_MATCH_RANK)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_commands_without_slash() {
        let commands = filtered_commands("model");

        assert_eq!(commands.len(), 1);
        assert_eq!(commands[0].id, CommandId::Model);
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

        assert_eq!(commands[0].id, CommandId::Sessions);
    }

    #[test]
    fn includes_settings_command() {
        let commands = filtered_commands("settings");

        assert_eq!(commands.len(), 1);
        assert_eq!(commands[0].id, CommandId::Settings);
    }

    #[test]
    fn compress_is_canonical() {
        let canonical = filtered_commands("compress");

        assert_eq!(canonical.len(), 1);
        assert_eq!(canonical[0].id, CommandId::Compress);
        assert_eq!(canonical[0].name, "/compress");
        assert_eq!(inline_command_id("/compress"), Some(CommandId::Compress));
    }

    #[test]
    fn memory_command_advertises_subcommands() {
        let commands = filtered_commands("memory");

        assert_eq!(commands.len(), 1);
        assert_eq!(commands[0].id, CommandId::Memory);
        assert!(commands[0].description.contains("[stats|search]"));
    }

    #[test]
    fn mcp_command_advertises_and_parses_subcommands() {
        let commands = filtered_commands("mcp");

        assert_eq!(commands.len(), 1);
        assert_eq!(commands[0].id, CommandId::Mcp);
        assert!(
            commands[0]
                .description
                .contains("[reload|reconnect [server]]")
        );
        assert_eq!(inline_command_id("/mcp"), Some(CommandId::Mcp));
        assert_eq!(parse_mcp_command(""), Ok(McpCommand::Status));
        assert_eq!(parse_mcp_command("reload"), Ok(McpCommand::Reload));
        assert_eq!(
            parse_mcp_command("reconnect github"),
            Ok(McpCommand::Reconnect(Some("github".to_string())))
        );
        assert_eq!(
            parse_mcp_command("reconnect"),
            Ok(McpCommand::Reconnect(None))
        );
        assert!(parse_mcp_command("reload github").is_err());
        assert!(parse_mcp_command("unknown").is_err());
    }

    #[test]
    fn effort_command_advertises_levels() {
        let commands = filtered_commands("effort");

        assert_eq!(commands.len(), 1);
        assert_eq!(commands[0].id, CommandId::Effort);
        assert!(
            commands[0]
                .description
                .contains("[off|minimal|low|medium|high|xhigh|max]")
        );
    }

    #[test]
    fn includes_quit_command() {
        let commands = filtered_commands("quit");

        assert_eq!(commands.len(), 1);
        assert_eq!(commands[0].id, CommandId::Quit);
    }

    #[test]
    fn command_aliases_filter_and_resolve_inline_ids() {
        assert_eq!(filtered_commands("exit")[0].id, CommandId::Quit);
        assert_eq!(filtered_commands("resume")[0].id, CommandId::Sessions);
        assert_eq!(filtered_commands("clear")[0].id, CommandId::New);
        assert_eq!(filtered_commands("effort")[0].id, CommandId::Effort);

        assert_eq!(inline_command_id("/exit"), Some(CommandId::Quit));

        assert_eq!(inline_command_id("/resume"), Some(CommandId::Sessions));
        assert_eq!(inline_command_id("/clear"), Some(CommandId::New));
        assert_eq!(inline_command_id("/effort"), Some(CommandId::Effort));
        assert_eq!(inline_command_id("/effort high"), Some(CommandId::Effort));
    }

    #[test]
    fn includes_new_and_tree_commands() {
        let new_commands = filtered_commands("new");
        let tree_commands = filtered_commands("tree");

        assert_eq!(new_commands.len(), 1);
        assert_eq!(new_commands[0].id, CommandId::New);
        assert_eq!(tree_commands.len(), 1);
        assert_eq!(tree_commands[0].id, CommandId::Tree);
    }

    #[test]
    fn includes_init_command() {
        let commands = filtered_commands("/in");

        assert_eq!(commands.len(), 1);
        assert_eq!(commands[0].id, CommandId::Init);
    }

    #[test]
    fn filters_by_command_name_before_arguments() {
        let init_commands = filtered_commands("/init ttttest");
        let plan_commands = filtered_commands("/plan refactor");
        let unknown_commands = filtered_commands("/unknown custom summary");
        let effort_commands = filtered_commands("/effort high");

        assert_eq!(init_commands.len(), 1);
        assert_eq!(init_commands[0].id, CommandId::Init);
        assert_eq!(plan_commands.len(), 1);
        assert_eq!(plan_commands[0].id, CommandId::Plan);
        assert!(unknown_commands.is_empty());
        assert_eq!(
            inline_command_id("/compress custom summary"),
            Some(CommandId::Compress)
        );
        assert_eq!(effort_commands.len(), 1);
        assert_eq!(effort_commands[0].id, CommandId::Effort);
    }

    #[test]
    fn hides_commands_that_do_not_accept_arguments() {
        assert!(filtered_commands("/model claude").is_empty());
        assert!(filtered_commands("/help shortcuts").is_empty());
    }

    #[test]
    fn multi_word_description_filter_is_not_treated_as_arguments() {
        let commands = filtered_commands("select model");

        assert_eq!(commands.len(), 1);
        assert_eq!(commands[0].id, CommandId::Model);
    }

    #[test]
    fn slash_command_tail_matches_exact_command() {
        assert_eq!(slash_command_tail("/init", "/init"), Some(""));
        assert_eq!(
            slash_command_tail("/init api docs", "/init"),
            Some("api docs")
        );
        assert_eq!(
            slash_command_tail("/plan refactor", "/plan"),
            Some("refactor")
        );
        assert_eq!(slash_command_tail("/initx", "/init"), None);
        assert_eq!(slash_command_tail("/initialize", "/init"), None);
    }

    #[test]
    fn login_command_is_hidden() {
        assert!(filtered_commands("login").is_empty());
        assert!(filtered_commands("/login").is_empty());
    }
}
