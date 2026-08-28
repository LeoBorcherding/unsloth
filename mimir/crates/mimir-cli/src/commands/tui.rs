use crate::state::{TextEditor, clamp_choice_index, next_choice_index, previous_choice_index};

use super::core::{
    SESSION_COMMAND_SPECS, SessionCommand, SessionCommandArgument, SessionCommandId,
    SessionCommandSpec, parse_session_command,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandId {
    Model,
    Settings,
    Sessions,
    Agents,
    New,
    Tree,

    Stats,
    Init,
    Plan,

    Goal,
    Compress,
    Effort,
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

const TUI_COMMANDS: &[CommandItem] = &[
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
        id: CommandId::Stats,
        name: "/stats",
        description: "View usage statistics",
    },
    CommandItem {
        id: CommandId::Mcp,
        name: "/mcp",
        description: "[reload|reconnect [server]] Manage servers",
    },
    CommandItem {
        id: CommandId::Effort,
        name: "/effort",
        description: "[off|minimal|low|medium|high|xhigh|max] Set effort",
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

impl From<&SessionCommandSpec> for CommandItem {
    fn from(spec: &SessionCommandSpec) -> Self {
        let id = match spec.id {
            SessionCommandId::Plan => CommandId::Plan,

            SessionCommandId::Goal => CommandId::Goal,
            SessionCommandId::Compress => CommandId::Compress,
            SessionCommandId::Init => CommandId::Init,
        };
        Self {
            id,
            name: spec.name,
            description: spec.description,
        }
    }
}

impl CommandItem {
    pub fn display_name(&self) -> String {
        format!("/{}", self.name.trim_start_matches('/'))
    }
}

fn commands() -> impl Iterator<Item = CommandItem> {
    TUI_COMMANDS[..7]
        .iter()
        .copied()
        .chain(SESSION_COMMAND_SPECS.iter().map(CommandItem::from))
        .chain(TUI_COMMANDS[7..].iter().copied())
}

const COMMAND_ALIASES: &[(CommandId, &str)] = &[
    (CommandId::Quit, "/exit"),
    (CommandId::Sessions, "/resume"),
    (CommandId::New, "/clear"),
];
const DESCRIPTION_MATCH_RANK: u8 = 3;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum McpCommand {
    Status,
    Reload,
    Reconnect(Option<String>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TuiCommand {
    Session(SessionCommand),
    New,
    Sessions,
    Agents,
    Tree,

    Stats,
    Mcp(McpCommand),
    Effort(Option<String>),
    Quit,
}

pub fn parse_inline_command(text: &str) -> Option<Result<TuiCommand, String>> {
    if let Some(parsed) = parse_session_command(text) {
        return Some(
            parsed
                .map(TuiCommand::Session)
                .map_err(|error| error.to_string()),
        );
    }
    let text = text.trim();
    for (id, canonical) in [
        (CommandId::New, "/new"),
        (CommandId::Sessions, "/sessions"),
        (CommandId::Agents, "/agents"),
        (CommandId::Tree, "/tree"),
        (CommandId::Stats, "/stats"),
        (CommandId::Mcp, "/mcp"),
        (CommandId::Effort, "/effort"),
        (CommandId::Quit, "/quit"),
    ] {
        let Some(tail) =
            command_names(id, canonical).find_map(|name| slash_command_tail(text, name))
        else {
            continue;
        };
        return Some(match id {
            CommandId::New if tail.is_empty() => Ok(TuiCommand::New),
            CommandId::Sessions if tail.is_empty() => Ok(TuiCommand::Sessions),
            CommandId::Agents if tail.is_empty() => Ok(TuiCommand::Agents),
            CommandId::Tree if tail.is_empty() => Ok(TuiCommand::Tree),

            CommandId::Stats if tail.is_empty() => Ok(TuiCommand::Stats),
            CommandId::Quit if tail.is_empty() => Ok(TuiCommand::Quit),
            CommandId::Mcp => parse_mcp_command(tail)
                .map(TuiCommand::Mcp)
                .map_err(str::to_string),
            CommandId::Effort => Ok(TuiCommand::Effort(
                (!tail.is_empty()).then(|| tail.to_string()),
            )),
            _ => return None,
        });
    }
    None
}

pub fn command_for_item(item: CommandItem) -> Option<TuiCommand> {
    match item.id {
        CommandId::Init => Some(TuiCommand::Session(SessionCommand::Init { focus: None })),
        CommandId::Plan => Some(TuiCommand::Session(SessionCommand::Plan { task: None })),

        CommandId::Goal => None,
        CommandId::Compress => Some(TuiCommand::Session(SessionCommand::Compress)),
        CommandId::New => Some(TuiCommand::New),
        CommandId::Sessions => Some(TuiCommand::Sessions),
        CommandId::Agents => Some(TuiCommand::Agents),
        CommandId::Tree => Some(TuiCommand::Tree),

        CommandId::Stats => Some(TuiCommand::Stats),
        CommandId::Mcp => Some(TuiCommand::Mcp(McpCommand::Status)),
        CommandId::Effort => Some(TuiCommand::Effort(None)),
        CommandId::Quit => Some(TuiCommand::Quit),
        CommandId::Model | CommandId::Settings | CommandId::Help => None,
    }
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

    pub fn prompt_handoff(&self) -> Option<(String, usize)> {
        let text = self.filter.text();
        let cursor = self.filter.cursor_byte_offset()?;
        let name = text.strip_prefix('/')?.split_whitespace().next()?;
        SESSION_COMMAND_SPECS
            .iter()
            .any(|spec| {
                spec.name == name
                    && matches!(spec.argument, SessionCommandArgument::Optional { .. })
            })
            .then_some((text, cursor))
    }
    pub fn filtered_commands(&self) -> Vec<CommandItem> {
        filtered_commands(&self.filter_text())
    }
    pub fn selected_command(&self) -> Option<CommandItem> {
        self.filtered_commands().get(self.selected).copied()
    }
    pub fn select_previous(&mut self) {
        self.selected = previous_choice_index(self.selected, self.filtered_commands().len());
    }
    pub fn select_next(&mut self) {
        self.selected = next_choice_index(self.selected, self.filtered_commands().len());
    }
    pub fn clamp_selection(&mut self) {
        self.selected = clamp_choice_index(self.selected, self.filtered_commands().len());
    }
}
impl Default for CommandPalette {
    fn default() -> Self {
        Self::new()
    }
}

pub fn filtered_commands(filter: &str) -> Vec<CommandItem> {
    if filter.trim().is_empty() {
        return commands().collect();
    }
    let filter = filter.trim().trim_start_matches('/');
    let raw_needle = filter.split_whitespace().next().unwrap_or_default();
    let command_prefix_match =
        commands().any(|command| command_name_matches_filter(command, raw_needle));
    let has_argument_tail = command_prefix_match
        && filter
            .get(raw_needle.len()..)
            .is_some_and(|tail| tail.chars().next().is_some_and(char::is_whitespace));
    let needle = if has_argument_tail {
        raw_needle.to_lowercase()
    } else {
        filter.to_lowercase()
    };
    let mut matches = commands()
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

fn command_names(
    command: CommandId,
    canonical_name: &'static str,
) -> impl Iterator<Item = &'static str> {
    std::iter::once(canonical_name).chain(
        COMMAND_ALIASES
            .iter()
            .filter(move |(id, _)| *id == command)
            .map(|(_, alias)| *alias),
    )
}
fn command_accepts_arguments(command: CommandId) -> bool {
    matches!(
        command,
        CommandId::Init | CommandId::Plan | CommandId::Goal | CommandId::Mcp | CommandId::Effort
    )
}
fn command_name_matches_filter(command: CommandItem, filter: &str) -> bool {
    command_names(command.id, command.name).any(|name| {
        name.trim_start_matches('/')
            .to_lowercase()
            .starts_with(&filter.to_lowercase())
    })
}
fn command_match_rank(command: CommandItem, needle: &str) -> Option<u8> {
    let names = command_names(command.id, command.name)
        .map(|name| name.trim_start_matches('/').to_lowercase())
        .collect::<Vec<_>>();
    if names.iter().any(|name| name == needle) {
        Some(0)
    } else if names.iter().any(|name| name.starts_with(needle)) {
        Some(1)
    } else if command.description.to_lowercase().contains(needle) {
        Some(DESCRIPTION_MATCH_RANK)
    } else {
        None
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palette_composes_shared_and_tui_specs_without_duplicate_names() {
        for spec in SESSION_COMMAND_SPECS {
            let item = CommandItem::from(spec);
            assert_eq!(item.name, spec.name);
            assert_eq!(item.description, spec.description);
        }
        let items = filtered_commands("");
        let names = items
            .iter()
            .map(|item| item.name)
            .collect::<std::collections::HashSet<_>>();
        assert_eq!(names.len(), items.len());
        assert_eq!(filtered_commands("plan")[0].id, CommandId::Plan);
        assert_eq!(filtered_commands("exit")[0].id, CommandId::Quit);
    }
    #[test]
    fn prompt_handoff_uses_session_command_argument_metadata() {
        for text in ["/init", "/plan task", "/goal 30m objective"] {
            let mut palette = CommandPalette::inline();
            palette.filter.insert_str(text.trim_start_matches('/'));
            assert_eq!(
                palette.prompt_handoff(),
                Some((text.to_string(), text.len()))
            );
        }
        for text in ["/pla", "/planx", "/compress", "/effort high"] {
            let mut palette = CommandPalette::inline();
            palette.filter.insert_str(text.trim_start_matches('/'));
            assert_eq!(palette.prompt_handoff(), None, "{text}");
        }
    }

    #[test]
    fn aliases_are_tui_only_and_inline_parsing_is_typed() {
        assert_eq!(parse_inline_command("/exit"), Some(Ok(TuiCommand::Quit)));
        assert_eq!(
            parse_inline_command("/plan task"),
            Some(Ok(TuiCommand::Session(SessionCommand::Plan {
                task: Some("task".into())
            })))
        );
        assert!(parse_inline_command("/compress no").unwrap().is_err());
        assert!(parse_inline_command("/unknown").is_none());
    }
}
