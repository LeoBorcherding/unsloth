use crate::state::{
    ListTop, TextEditor, clamp_choice_index, next_choice_index, previous_choice_index,
};

use super::{
    AcceptedCommand, CommandArgument, CommandAvailability, CommandDescriptor, CommandGeneration,
    CommandOutcome, CommandOwner, CommandRegistryError, CommandSnapshot, HumanCommandRegistry,
    SessionCommand, core::parse_goal_command,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandItem {
    generation: CommandGeneration,
    pub name: String,
    pub description: String,
    aliases: Vec<String>,
    argument: CommandArgument,
}

impl CommandItem {
    fn new(generation: CommandGeneration, descriptor: &CommandDescriptor) -> Self {
        Self {
            generation,
            name: descriptor.name.clone(),
            description: descriptor.description.clone(),
            aliases: descriptor.aliases.clone(),
            argument: descriptor.argument.clone(),
        }
    }

    pub fn display_name(&self) -> String {
        format!("/{}", self.name)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum McpCommand {
    Reload,
    Reconnect(Option<String>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TuiCommand {
    Session(SessionCommand),
    Model,
    Settings,
    New,
    Sessions,
    Agents,
    Tree,
    Stats,
    Extensions,
    Mcp(McpCommand),
    Ps,
    Warnings,
    Effort(Option<String>),
    Quit,
}

type NativeCommand = (CommandDescriptor, fn(String) -> Result<TuiCommand, String>);

fn session_commands() -> Vec<NativeCommand> {
    vec![
        native_command(
            "init",
            "Create project AGENTS.md",
            CommandArgument::prompt("focus"),
            10,
            [],
            |tail| {
                Ok(TuiCommand::Session(SessionCommand::Init {
                    focus: (!tail.is_empty()).then_some(tail),
                }))
            },
        ),
        native_command(
            "plan",
            "Plan a task",
            CommandArgument::prompt("task"),
            7,
            [],
            |tail| {
                Ok(TuiCommand::Session(SessionCommand::Plan {
                    task: (!tail.is_empty()).then_some(tail),
                }))
            },
        ),
        native_command(
            "goal",
            "Run an autonomous objective",
            CommandArgument::prompt(
                "[duration] objective|resume [duration]|edit objective|pause|clear",
            ),
            8,
            [],
            |tail| {
                parse_goal_command(&tail)
                    .map(|command| TuiCommand::Session(SessionCommand::Goal(command)))
                    .map_err(|error| error.to_string())
            },
        ),
        native_command(
            "compress",
            "Compress context (may discard some information)",
            CommandArgument::None,
            9,
            ["compact"],
            |_| Ok(TuiCommand::Session(SessionCommand::Compress)),
        ),
        (
            // While work runs, the reload waits for the session to become idle.
            CommandDescriptor::new(
                "plugins",
                "Reload installed plugins",
                CommandArgument::optional("reload"),
                11,
            )
            .availability(CommandAvailability::Any),
            |tail| match tail.as_str() {
                "reload" => Ok(TuiCommand::Session(SessionCommand::PluginsReload)),
                _ => Err("Usage: /plugins reload".into()),
            },
        ),
    ]
}

#[expect(
    clippy::too_many_lines,
    reason = "the TUI command table is declarative data"
)]
pub(crate) fn tui_commands() -> Vec<NativeCommand> {
    [
        native_command(
            "model",
            "Select model",
            CommandArgument::None,
            0,
            [],
            |_| Ok(TuiCommand::Model),
        ),
        native_command(
            "sessions",
            "Switch session",
            CommandArgument::None,
            1,
            ["resume"],
            |_| Ok(TuiCommand::Sessions),
        ),
        (
            // Background children keep the parent request open; their runs must stay
            // inspectable, steerable and stoppable. The dialog gates its own idle-only
            // catalog and settings changes.
            CommandDescriptor::new("agents", "Manage subagents", CommandArgument::None, 2)
                .availability(CommandAvailability::Any),
            |_| Ok(TuiCommand::Agents),
        ),
        native_command(
            "settings",
            "Adjust model settings",
            CommandArgument::None,
            3,
            [],
            |_| Ok(TuiCommand::Settings),
        ),
        native_command(
            "new",
            "Start fresh session",
            CommandArgument::None,
            4,
            ["clear"],
            |_| Ok(TuiCommand::New),
        ),
        native_command(
            "tree",
            "Browse session tree",
            CommandArgument::None,
            5,
            [],
            |_| Ok(TuiCommand::Tree),
        ),
        (
            CommandDescriptor::new("stats", "View usage statistics", CommandArgument::None, 6)
                .availability(CommandAvailability::Any),
            |_| Ok(TuiCommand::Stats),
        ),
        (
            CommandDescriptor::new(
                "extensions",
                "Manage hooks, plugins, skills and MCP servers",
                CommandArgument::None,
                7,
            )
            .availability(CommandAvailability::Any),
            |_| Ok(TuiCommand::Extensions),
        ),
        native_command(
            "mcp",
            "Reload or reconnect MCP servers",
            CommandArgument::optional("reload|reconnect [server|all]"),
            11,
            [],
            |tail| match tail.split_whitespace().collect::<Vec<_>>().as_slice() {
                ["reload"] => Ok(TuiCommand::Mcp(McpCommand::Reload)),
                ["reconnect"] | ["reconnect", "all"] => {
                    Ok(TuiCommand::Mcp(McpCommand::Reconnect(None)))
                }
                ["reconnect", server] => Ok(TuiCommand::Mcp(McpCommand::Reconnect(Some(
                    (*server).into(),
                )))),
                _ => Err("Usage: /mcp reload | /mcp reconnect [server|all]".into()),
            },
        ),
        native_command(
            "effort",
            "Set effort",
            CommandArgument::optional("off|minimal|low|medium|high|xhigh|max"),
            12,
            [],
            |tail| Ok(TuiCommand::Effort((!tail.is_empty()).then_some(tail))),
        ),
        native_command(
            "ps",
            "Show running terminals and recent output",
            CommandArgument::None,
            14,
            [],
            |_| Ok(TuiCommand::Ps),
        ),
        (
            CommandDescriptor::new(
                "warnings",
                "View startup and runtime warnings",
                CommandArgument::None,
                15,
            )
            .availability(CommandAvailability::Any),
            |_| Ok(TuiCommand::Warnings),
        ),
        (
            CommandDescriptor::new("quit", "Quit Mimir", CommandArgument::None, 13)
                .aliases(["exit"])
                .explicit_while_busy(),
            |_| Ok(TuiCommand::Quit),
        ),
    ]
    .into_iter()
    .map(|(descriptor, parse)| (descriptor.terminal_only(), parse))
    .collect()
}

pub(crate) fn register_session_commands(
    registry: &HumanCommandRegistry,
) -> Result<(), CommandRegistryError> {
    let owner = CommandOwner::native("mimir.session-commands");
    for (descriptor, parse) in session_commands() {
        registry.add(owner.clone(), descriptor, move |tail| {
            let result = parse(tail).map(CommandOutcome::Native);
            async move { result }
        })?;
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn register_test_tui_commands(registry: &HumanCommandRegistry) {
    register_session_commands(registry).unwrap();
    for (descriptor, parse) in tui_commands() {
        registry
            .add(
                CommandOwner::native("mimir.tui-commands"),
                descriptor,
                move |tail| {
                    let result = parse(tail).map(CommandOutcome::Native);
                    async move { result }
                },
            )
            .unwrap();
    }
}

#[cfg(test)]
pub(crate) fn test_command_snapshot() -> CommandSnapshot {
    let registry = HumanCommandRegistry::new();
    register_test_tui_commands(&registry);
    registry.snapshot()
}

fn native_command<const N: usize>(
    name: &str,
    description: &str,
    argument: CommandArgument,
    order: i32,
    aliases: [&str; N],
    parse: fn(String) -> Result<TuiCommand, String>,
) -> NativeCommand {
    (
        CommandDescriptor::new(name, description, argument, order).aliases(aliases),
        parse,
    )
}

const DESCRIPTION_MATCH_RANK: u8 = 3;

#[derive(Debug, Clone)]
pub struct CommandPalette {
    snapshot: CommandSnapshot,
    busy: bool,
    pub filter: TextEditor,
    pub selected: usize,
    /// The highlighted command while availability withdraws it. No row is highlighted until
    /// the user moves or edits, so Enter cannot run a command they never chose.
    withdrawn: Option<CommandGeneration>,
    top: ListTop<String>,
}

impl CommandPalette {
    pub fn inline(snapshot: CommandSnapshot) -> Self {
        let mut filter = TextEditor::new();
        filter.insert_str("/");
        Self {
            snapshot,
            busy: false,
            filter,
            selected: 0,
            withdrawn: None,
            top: ListTop::default(),
        }
    }

    pub fn dialog(snapshot: CommandSnapshot) -> Self {
        Self {
            snapshot,
            busy: false,
            filter: TextEditor::new(),
            selected: 0,
            withdrawn: None,
            top: ListTop::default(),
        }
    }

    /// Keeps the highlighted command, not its row: rows shift when availability
    /// changes, and Enter must activate what was shown. A command withdrawn while
    /// busy leaves no row highlighted and is highlighted again when it returns.
    pub fn set_busy(&mut self, busy: bool) -> bool {
        if self.busy == busy {
            return false;
        }
        let highlighted = self
            .withdrawn
            .take()
            .or_else(|| self.selected_command().map(|command| command.generation));
        self.busy = busy;
        let row = highlighted.and_then(|generation| {
            self.filtered_commands()
                .iter()
                .position(|command| command.generation == generation)
        });
        self.selected = row.unwrap_or(0);
        self.withdrawn = highlighted.filter(|_| row.is_none());
        true
    }

    pub fn is_bare_slash(&self) -> bool {
        self.filter.text() == "/"
    }

    pub fn prompt_handoff(&self) -> Option<(String, usize)> {
        let text = self.filter.text();
        let cursor = self.filter.cursor_byte_offset()?;
        let name = text.strip_prefix('/')?.split_whitespace().next()?;
        self.snapshot
            .descriptors()
            .any(|descriptor| {
                (descriptor.name == name || descriptor.aliases.iter().any(|alias| alias == name))
                    && matches!(
                        descriptor.argument,
                        CommandArgument::Optional {
                            handoff_to_prompt: true,
                            ..
                        }
                    )
            })
            .then_some((text, cursor))
    }

    pub(crate) fn argument_hint(&self) -> Option<&str> {
        self.snapshot.argument_hint(&self.filter.text())
    }

    pub fn accept_filter(&self) -> Option<Result<AcceptedCommand, CommandRegistryError>> {
        self.snapshot.accept(&self.filter.text())
    }

    pub fn accept_selected(&self) -> Option<Result<AcceptedCommand, CommandRegistryError>> {
        let command = self.selected_command()?;
        Some(self.snapshot.accept_generation(command.generation, ""))
    }

    pub fn filtered_commands(&self) -> Vec<CommandItem> {
        filtered_commands(&self.snapshot, &self.filter.text(), self.busy)
    }

    pub fn selected_command(&self) -> Option<CommandItem> {
        if self.withdrawn.is_some() {
            return None;
        }
        self.filtered_commands().get(self.selected).cloned()
    }

    /// The row to highlight in a list of `count` filtered commands.
    pub fn highlighted_row(&self, count: usize) -> Option<usize> {
        (self.withdrawn.is_none() && count > 0).then_some(self.selected)
    }

    pub fn select_previous(&mut self) {
        self.withdrawn = None;
        self.selected = previous_choice_index(self.selected, self.filtered_commands().len());
    }

    /// With no row highlighted, highlights the top row.
    pub fn select_next(&mut self) {
        if self.withdrawn.take().is_some() {
            return;
        }
        self.selected = next_choice_index(self.selected, self.filtered_commands().len());
    }

    pub fn clamp_selection(&mut self) {
        self.withdrawn = None;
        self.selected = clamp_choice_index(self.selected, self.filtered_commands().len());
    }

    /// Moves by a page without wrapping.
    pub fn move_selection(&mut self, delta: isize) {
        self.withdrawn = None;
        let len = self.filtered_commands().len();
        if len == 0 {
            return;
        }
        self.selected = if delta < 0 {
            self.selected.saturating_sub(delta.unsigned_abs())
        } else {
            self.selected
                .saturating_add(delta.unsigned_abs())
                .min(len - 1)
        };
    }

    /// First visible row of a `rows`-high list over `filtered` that keeps the highlight in view.
    pub fn list_start(&self, filtered: &[CommandItem], rows: usize) -> usize {
        self.top.start(
            filtered.iter().map(|command| &command.name),
            self.selected,
            rows,
        )
    }

    pub fn reveal(&mut self, rows: usize) {
        let filtered = self.filtered_commands();
        self.top = self.top.revealed(
            filtered.iter().map(|command| &command.name),
            self.selected,
            rows,
        );
    }

    /// Commands available before any query, which sizes the dialog so typing never resizes it.
    pub fn available_count(&self) -> usize {
        filtered_commands(&self.snapshot, "", self.busy).len()
    }
}

fn filtered_commands(snapshot: &CommandSnapshot, filter: &str, busy: bool) -> Vec<CommandItem> {
    let commands = || {
        snapshot
            .tui_menu_commands(busy)
            .map(|(generation, descriptor)| CommandItem::new(generation, descriptor))
    };
    let filter = filter.trim().trim_start_matches('/');
    if filter.is_empty() {
        return commands().collect();
    }
    let raw_needle = filter.split_whitespace().next().unwrap_or_default();
    let command_prefix_match =
        commands().any(|command| command_name_matches_filter(&command, raw_needle));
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
            if has_argument_tail && matches!(command.argument, CommandArgument::None) {
                return None;
            }
            command_match_rank(&command, &needle).map(|rank| (rank, command))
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

fn command_name_matches_filter(command: &CommandItem, filter: &str) -> bool {
    command_names(command).any(|name| name.to_lowercase().starts_with(&filter.to_lowercase()))
}

fn command_names(command: &CommandItem) -> impl Iterator<Item = &str> {
    std::iter::once(command.name.as_str())
        .chain(command.aliases.iter().map(String::as_str))
        .flat_map(|name| [name, name.split_once(':').map_or(name, |(_, local)| local)])
}

fn command_match_rank(command: &CommandItem, needle: &str) -> Option<u8> {
    let names = command_names(command)
        .map(str::to_lowercase)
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

#[cfg(test)]
mod tests {
    use super::*;

    fn tui_registry() -> HumanCommandRegistry {
        let registry = HumanCommandRegistry::new();
        register_test_tui_commands(&registry);
        registry
    }

    #[test]
    fn mcp_is_an_idle_action_command_not_an_extensions_redirect() {
        let (descriptor, parse) = tui_commands()
            .into_iter()
            .find(|(descriptor, _)| descriptor.name == "mcp")
            .unwrap();
        assert_eq!(descriptor.availability, CommandAvailability::IdleOnly);
        for arguments in ["", "status", "reload extra", "reconnect one two"] {
            assert_eq!(
                parse(arguments.into()).unwrap_err(),
                "Usage: /mcp reload | /mcp reconnect [server|all]"
            );
        }
        assert_eq!(
            parse("reload".into()).unwrap(),
            TuiCommand::Mcp(McpCommand::Reload)
        );
        for arguments in ["reconnect", "reconnect all"] {
            assert_eq!(
                parse(arguments.into()).unwrap(),
                TuiCommand::Mcp(McpCommand::Reconnect(None))
            );
        }
        assert_eq!(
            parse("reconnect local".into()).unwrap(),
            TuiCommand::Mcp(McpCommand::Reconnect(Some("local".into())))
        );
    }

    #[test]
    fn busy_palette_uses_declared_availability_and_keeps_quit_explicit() {
        let registry = tui_registry();
        registry
            .add(
                CommandOwner::guest("test.commands", "activation"),
                CommandDescriptor::new("stats", "guest stats", CommandArgument::None, 0)
                    .aliases(["quit"]),
                |_| async { Ok(CommandOutcome::Handled) },
            )
            .unwrap();
        let snapshot = registry.snapshot();
        let mut palette = CommandPalette::dialog(snapshot.clone());
        let select = |palette: &mut CommandPalette, name: &str| {
            palette.selected = palette
                .filtered_commands()
                .iter()
                .position(|command| command.name == name)
                .unwrap();
        };
        let selected = |palette: &CommandPalette| palette.selected_command().unwrap().name;
        // A command withdrawn while busy leaves nothing highlighted until it returns.
        select(&mut palette, "model");
        assert!(palette.set_busy(true));
        assert!(palette.selected_command().is_none());
        assert!(palette.accept_selected().is_none());
        assert_eq!(
            palette.highlighted_row(palette.filtered_commands().len()),
            None
        );
        assert!(palette.set_busy(false));
        assert_eq!(selected(&palette), "model");
        // Rows shift between busy and idle lists; the highlighted command does not.
        select(&mut palette, "warnings");
        assert!(palette.set_busy(true));
        assert_eq!(selected(&palette), "warnings");
        assert!(palette.set_busy(false));
        assert_eq!(selected(&palette), "warnings");
        assert!(palette.set_busy(true));
        assert_eq!(
            palette
                .filtered_commands()
                .iter()
                .map(|item| item.name.as_str())
                .collect::<Vec<_>>(),
            ["agents", "stats", "extensions", "plugins", "warnings"]
        );
        for text in [
            "/agents",
            "/stats",
            "/extensions",
            "/plugins reload",
            "/quit",
            "/exit",
        ] {
            assert!(snapshot.accept(text).unwrap().unwrap().is_available(true));
        }
        for text in [
            "/test.commands:stats",
            "/test.commands:quit",
            "/ps",
            "/mcp reload",
        ] {
            let command = snapshot.accept(text).unwrap().unwrap();
            assert!(!command.is_available(true));
            assert!(command.is_available(false));
        }
    }

    #[test]
    fn unfinished_help_is_not_registered_or_aliased() {
        let registry = tui_registry();
        let snapshot = registry.snapshot();
        assert!(filtered_commands(&snapshot, "help", false).is_empty());
        assert!(filtered_commands(&snapshot, "?", false).is_empty());
        assert!(tui_commands().iter().all(|(descriptor, _)| {
            descriptor.name != "help"
                && !descriptor
                    .aliases
                    .iter()
                    .any(|alias| alias == "help" || alias == "?")
        }));
    }

    #[tokio::test]
    async fn extensions_is_one_no_argument_command_available_while_busy() {
        let registry = tui_registry();
        let snapshot = registry.snapshot();
        assert!(
            snapshot
                .accept("/extensions")
                .unwrap()
                .unwrap()
                .is_available(true)
        );
        assert_eq!(
            snapshot
                .accept("/extensions plugins")
                .unwrap()
                .unwrap()
                .dispatch()
                .await
                .unwrap_err(),
            "Usage: /extensions (this command takes no arguments)"
        );
        let (descriptor, parse) = tui_commands()
            .into_iter()
            .find(|(descriptor, _)| descriptor.name == "extensions")
            .unwrap();
        assert_eq!(descriptor.argument, CommandArgument::None);
        assert_eq!(parse(String::new()).unwrap(), TuiCommand::Extensions);
    }

    #[test]
    fn ps_is_a_native_no_argument_command() {
        let registry = tui_registry();
        assert_eq!(
            filtered_commands(&registry.snapshot(), "/ps", false)[0].name,
            "ps"
        );
        let (descriptor, parse) = tui_commands()
            .into_iter()
            .find(|(descriptor, _)| descriptor.name == "ps")
            .unwrap();
        assert_eq!(descriptor.argument, CommandArgument::None);
        assert_eq!(parse(String::new()).unwrap(), TuiCommand::Ps);
    }

    #[test]
    fn palette_is_a_projection_of_the_live_registry() {
        let registry = tui_registry();
        let palette = CommandPalette::dialog(registry.snapshot());
        let items = palette.filtered_commands();
        let names = items
            .iter()
            .map(|item| item.name.as_str())
            .collect::<std::collections::HashSet<_>>();
        assert_eq!(names.len(), items.len());
        assert_eq!(
            filtered_commands(&registry.snapshot(), "plan", false)[0].name,
            "plan"
        );
        assert_eq!(
            filtered_commands(&registry.snapshot(), "exit", false)[0].name,
            "quit"
        );
    }

    #[tokio::test]
    async fn palette_uses_short_names_and_disambiguates_plugin_collisions() {
        let registry = tui_registry();
        for plugin in ["com.example.alpha", "com.example.beta"] {
            registry.add(
                CommandOwner::guest(plugin, "activation-1"),
                CommandDescriptor::new("remote", "Open browser", CommandArgument::optional("port"), 20)
                    .aliases(["connect"]),
                move |tail| async move { Ok(CommandOutcome::Display(format!("{plugin}:{tail}"))) },
            ).unwrap();
            let snapshot = registry.snapshot();
            let items = filtered_commands(&snapshot, "/rem", false);
            if plugin == "com.example.alpha" {
                assert_eq!(items.len(), 1);
                assert_eq!(items[0].display_name(), "/remote");
                assert_eq!(
                    filtered_commands(&snapshot, "/connect", false)[0].name,
                    "remote"
                );
            } else {
                assert_eq!(
                    items
                        .iter()
                        .map(|item| item.name.as_str())
                        .collect::<Vec<_>>(),
                    ["com.example.alpha:remote", "com.example.beta:remote"]
                );
                assert_eq!(filtered_commands(&snapshot, "/remote 8080", false).len(), 2);
                let mut palette = CommandPalette::inline(snapshot);
                palette.filter.insert_str("remote");
                assert!(matches!(
                    palette.accept_filter(),
                    Some(Err(CommandRegistryError::Ambiguous { .. }))
                ));
                assert_eq!(
                    palette
                        .accept_selected()
                        .unwrap()
                        .unwrap()
                        .dispatch()
                        .await
                        .unwrap(),
                    CommandOutcome::Display("com.example.alpha:".to_string())
                );
            }
        }
    }

    #[test]
    fn prompt_handoff_uses_descriptor_argument_metadata() {
        let registry = tui_registry();
        for text in ["/init", "/plan task", "/goal 30m objective"] {
            let mut palette = CommandPalette::inline(registry.snapshot());
            palette.filter.insert_str(text.trim_start_matches('/'));
            assert_eq!(
                palette.prompt_handoff(),
                Some((text.to_string(), text.len()))
            );
        }
        for text in ["/pla", "/planx", "/compress", "/effort high"] {
            let mut palette = CommandPalette::inline(registry.snapshot());
            palette.filter.insert_str(text.trim_start_matches('/'));
            assert_eq!(palette.prompt_handoff(), None, "{text}");
        }
    }

    #[tokio::test]
    async fn aliases_and_parsing_dispatch_through_registry_callbacks() {
        let registry = tui_registry();
        assert_eq!(
            registry
                .snapshot()
                .accept("/exit")
                .unwrap()
                .unwrap()
                .dispatch()
                .await,
            Ok(CommandOutcome::Native(TuiCommand::Quit))
        );
        for text in ["/compress", "/compact"] {
            assert_eq!(
                registry
                    .snapshot()
                    .accept(text)
                    .unwrap()
                    .unwrap()
                    .dispatch()
                    .await,
                Ok(CommandOutcome::Native(TuiCommand::Session(
                    SessionCommand::Compress
                ))),
                "{text}"
            );
        }
        assert_eq!(
            registry
                .snapshot()
                .accept("/plan task")
                .unwrap()
                .unwrap()
                .dispatch()
                .await,
            Ok(CommandOutcome::Native(TuiCommand::Session(
                SessionCommand::Plan {
                    task: Some("task".into())
                }
            )))
        );
        assert!(
            registry
                .snapshot()
                .accept("/compress no")
                .unwrap()
                .unwrap()
                .dispatch()
                .await
                .is_err()
        );
        assert!(registry.snapshot().accept("/unknown").is_none());
    }

    #[test]
    fn non_tui_frontends_receive_only_shared_commands() {
        {
            let registry = HumanCommandRegistry::new();
            register_session_commands(&registry).unwrap();
            assert_eq!(
                registry
                    .snapshot()
                    .descriptors()
                    .map(|descriptor| descriptor.name.as_str())
                    .collect::<Vec<_>>(),
                ["plan", "goal", "compress", "init", "plugins"]
            );
        }
    }
}
