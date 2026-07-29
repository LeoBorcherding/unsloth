use super::ShellActivity;
use crate::ui::transcript::tool::activity::{ReadTarget, ToolActivity};

const WINDOWS_COMMAND_NAMES: &[&str] = &[
    "assoc", "attrib", "copy", "del", "dir", "erase", "fc", "findstr", "ftype", "md", "mkdir",
    "move", "rd", "ren", "rename", "rmdir", "robocopy", "setx", "type", "where", "xcopy",
];

pub(super) fn looks_non_posix_shell_command(command: &str) -> bool {
    let trimmed = command.trim_start();
    let lower = trimmed.to_ascii_lowercase();
    let first = lower
        .split_whitespace()
        .next()
        .map(|token| token.trim_matches(|ch| ch == '"' || ch == '\''));
    first.is_some_and(|command| {
        WINDOWS_COMMAND_NAMES.contains(&command) || has_windows_command_extension(command)
    }) || lower.starts_with("get-")
        || lower.starts_with("set-")
        || lower.starts_with("write-")
        || lower.starts_with("new-")
        || lower.starts_with("remove-")
        || lower.starts_with("start-")
        || lower.contains("%cd%")
        || lower.contains("%path%")
        || lower.contains("%userprofile%")
        || lower.contains("$env:")
        || lower.contains("-literalpath")
        || lower.contains("%errorlevel%")
        || lower.contains("cmd /c")
        || lower.contains("powershell")
}

fn has_windows_command_extension(command: &str) -> bool {
    std::path::Path::new(command)
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|extension| matches!(extension, "exe" | "cmd" | "bat"))
}

pub(super) fn activity_from_command(command: &str) -> Option<ShellActivity> {
    let activities = activities_from_command(command, &ShellState::default())?;
    (!activities.is_empty()).then(|| ShellActivity {
        activities: coalesce_activities(activities),
    })
}

fn activities_from_command(command: &str, initial_state: &ShellState) -> Option<Vec<ToolActivity>> {
    let mut state = initial_state.clone();
    let mut activities = Vec::new();

    for segment in command_segments(command) {
        let text = segment.text.trim();
        if text.is_empty() {
            continue;
        }
        if has_unsafe_shell_expansion(text) {
            return None;
        }
        let tokens = shlex::split(text)?;
        if tokens.is_empty() {
            continue;
        }
        activities.extend(classify_segment(&tokens, segment.context(), &mut state)?);
    }

    Some(activities)
}

#[derive(Debug, Clone, Copy)]
struct CommandSegment<'a> {
    text: &'a str,
    connector_before: Option<Connector>,
    connector_after: Option<Connector>,
}

impl CommandSegment<'_> {
    fn context(&self) -> SegmentContext {
        SegmentContext {
            after_pipe: self.connector_before == Some(Connector::Pipe),
            before_pipe: self.connector_after == Some(Connector::Pipe),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Connector {
    Pipe,
    Sequence,
}

#[derive(Debug, Clone, Copy)]
struct SegmentContext {
    after_pipe: bool,
    before_pipe: bool,
}

fn command_segments(command: &str) -> Vec<CommandSegment<'_>> {
    let mut segments = Vec::new();
    let mut start = 0usize;
    let mut connector_before = None;
    let mut quote = QuoteState::None;
    let mut escaped = false;
    let mut chars = command.char_indices().peekable();

    while let Some((index, character)) = chars.next() {
        if quote.consumes(character, &mut escaped) {
            continue;
        }
        let next = chars.peek().map(|(_, character)| *character);
        let Some((connector, connector_len)) = shell_connector(character, next) else {
            continue;
        };
        if connector_len == 2 {
            chars.next();
        }
        segments.push(CommandSegment {
            text: &command[start..index],
            connector_before,
            connector_after: Some(connector),
        });
        start = index + connector_len;
        connector_before = Some(connector);
    }

    segments.push(CommandSegment {
        text: &command[start..],
        connector_before,
        connector_after: None,
    });
    segments
}

fn shell_connector(character: char, next: Option<char>) -> Option<(Connector, usize)> {
    match character {
        ';' | '\n' => Some((Connector::Sequence, character.len_utf8())),
        '|' if next == Some('|') => Some((Connector::Sequence, 2)),
        '|' => Some((Connector::Pipe, 1)),
        '&' if next == Some('&') => Some((Connector::Sequence, 2)),
        '&' => Some((Connector::Sequence, 1)),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QuoteState {
    None,
    Single,
    Double,
}

impl QuoteState {
    fn consumes(&mut self, character: char, escaped: &mut bool) -> bool {
        if *escaped {
            *escaped = false;
            return true;
        }
        match (*self, character) {
            (Self::None | Self::Double, '\\') => *escaped = true,
            (Self::None, '\'') => *self = Self::Single,
            (Self::None, '"') => *self = Self::Double,
            (Self::Single, '\'') | (Self::Double, '"') => *self = Self::None,
            (Self::Single | Self::Double, _) => {}
            (Self::None, _) => return false,
        }
        true
    }
}

#[derive(Clone, Copy)]
enum ReadCommand {
    Cat,
    Bat,
    NumberLines,
    Head,
    Tail,
    Less,
    More,
    Sed,
}

const READ_COMMANDS: &[(&str, ReadCommand)] = &[
    ("cat", ReadCommand::Cat),
    ("bat", ReadCommand::Bat),
    ("batcat", ReadCommand::Bat),
    ("nl", ReadCommand::NumberLines),
    ("head", ReadCommand::Head),
    ("tail", ReadCommand::Tail),
    ("less", ReadCommand::Less),
    ("more", ReadCommand::More),
    ("sed", ReadCommand::Sed),
];

#[derive(Clone, Copy)]
enum ExplorationCommand {
    List,
    Ripgrep,
    TextSearch,
    FindFiles,
    Find,
    Git,
}

const EXPLORATION_COMMANDS: &[(&str, ExplorationCommand)] = &[
    ("ls", ExplorationCommand::List),
    ("eza", ExplorationCommand::List),
    ("exa", ExplorationCommand::List),
    ("tree", ExplorationCommand::List),
    ("du", ExplorationCommand::List),
    ("rg", ExplorationCommand::Ripgrep),
    ("rga", ExplorationCommand::Ripgrep),
    ("ripgrep-all", ExplorationCommand::Ripgrep),
    ("grep", ExplorationCommand::TextSearch),
    ("egrep", ExplorationCommand::TextSearch),
    ("fgrep", ExplorationCommand::TextSearch),
    ("ag", ExplorationCommand::TextSearch),
    ("ack", ExplorationCommand::TextSearch),
    ("pt", ExplorationCommand::TextSearch),
    ("fd", ExplorationCommand::FindFiles),
    ("find", ExplorationCommand::Find),
    ("git", ExplorationCommand::Git),
];

fn classify_segment(
    tokens: &[String],
    context: SegmentContext,
    state: &mut ShellState,
) -> Option<Vec<ToolActivity>> {
    if tokens.iter().any(|token| is_redirection(token)) {
        return None;
    }

    let command = command_name(tokens.first()?);
    if is_shell(command) {
        return activities_from_command(shell_script(tokens)?, state);
    }
    if is_noop_segment(command, context) {
        return Some(Vec::new());
    }
    if command == "cd" {
        apply_cd(tokens, state)?;
        return Some(Vec::new());
    }
    if let Some((_, command)) = READ_COMMANDS.iter().find(|(name, _)| *name == command) {
        return classify_read_segment(*command, &tokens[1..], context, state);
    }
    let command = EXPLORATION_COMMANDS
        .iter()
        .find_map(|(name, kind)| (*name == command).then_some(*kind))?;
    classify_exploration_segment(command, tokens, state)
}

fn classify_exploration_segment(
    command: ExplorationCommand,
    tokens: &[String],
    state: &ShellState,
) -> Option<Vec<ToolActivity>> {
    match command {
        ExplorationCommand::List => list_activity(&tokens[1..], state),
        ExplorationCommand::Ripgrep => ripgrep_activity(&tokens[1..], state),
        ExplorationCommand::TextSearch => text_search_activity(&tokens[1..], state),
        ExplorationCommand::FindFiles => fd_activity(&tokens[1..], state),
        ExplorationCommand::Find => find_activity(&tokens[1..], state),
        ExplorationCommand::Git => git_activity(tokens, state),
    }
}

fn is_noop_segment(command: &str, context: SegmentContext) -> bool {
    matches!(command, "true" | "echo" | "printf")
        || context.before_pipe && matches!(command, "yes" | "y" | "no" | "n")
        || context.after_pipe && matches!(command, "wc" | "tr" | "cut" | "sort" | "uniq" | "column")
}

fn classify_read_segment(
    command: ReadCommand,
    args: &[String],
    context: SegmentContext,
    state: &ShellState,
) -> Option<Vec<ToolActivity>> {
    match command {
        ReadCommand::Cat => read_activity(args, state, false, &[], false),
        ReadCommand::Bat => read_activity(
            args,
            state,
            false,
            &[
                "--theme",
                "--language",
                "--style",
                "--terminal-width",
                "--tabs",
                "--line-range",
                "--map-syntax",
            ],
            false,
        ),
        ReadCommand::NumberLines => read_or_pipe_filter_activity(
            args,
            state,
            false,
            &["-s", "-w", "-v", "-i", "-b"],
            false,
            context.after_pipe,
        ),
        ReadCommand::Head => read_or_pipe_filter_activity(
            args,
            state,
            false,
            &["-n", "--lines", "-c", "--bytes"],
            false,
            context.after_pipe,
        ),
        ReadCommand::Tail => read_or_pipe_filter_activity(
            args,
            state,
            true,
            &["-n", "--lines", "-c", "--bytes", "-s", "--sleep-interval"],
            true,
            context.after_pipe,
        ),
        ReadCommand::Less => read_or_pipe_filter_activity(
            args,
            state,
            false,
            &[
                "-p",
                "-P",
                "-x",
                "-y",
                "-z",
                "-j",
                "--pattern",
                "--prompt",
                "--tabs",
                "--shift",
                "--jump-target",
            ],
            false,
            context.after_pipe,
        ),
        ReadCommand::More => {
            read_or_pipe_filter_activity(args, state, false, &[], false, context.after_pipe)
        }
        ReadCommand::Sed => sed_activity(args, state)
            .or_else(|| (context.after_pipe && is_safe_sed_filter(args)).then_some(Vec::new())),
    }
}

fn command_name(command: &str) -> &str {
    command.rsplit('/').next().unwrap_or(command)
}

fn is_shell(command: &str) -> bool {
    matches!(command, "bash" | "sh" | "zsh")
}

fn shell_script(tokens: &[String]) -> Option<&str> {
    if tokens.len() < 3 {
        return None;
    }
    match tokens.get(1).map(String::as_str) {
        Some("-c" | "-lc") => tokens.get(2).map(String::as_str),
        _ => None,
    }
}

fn apply_cd(tokens: &[String], state: &mut ShellState) -> Option<()> {
    match tokens {
        [_, path] if is_simple_cd_path(path) => {
            state.chdir(path);
            Some(())
        }
        _ => None,
    }
}

fn is_simple_cd_path(path: &str) -> bool {
    !path.is_empty() && !path.starts_with('-') && !path.starts_with('$') && !path.contains('\0')
}

fn read_activity(
    args: &[String],
    state: &ShellState,
    reject_follow: bool,
    value_options: &[&str],
    plus_is_option: bool,
) -> Option<Vec<ToolActivity>> {
    if reject_follow
        && args
            .iter()
            .any(|arg| matches!(arg.as_str(), "-f" | "--follow") || arg.starts_with("--follow="))
    {
        return None;
    }

    let paths = option_operands(args, value_options, plus_is_option)?;
    let paths = resolve_paths(paths, state);
    (!paths.is_empty()).then_some(vec![read_activity_from_paths(paths)])
}

fn read_or_pipe_filter_activity(
    args: &[String],
    state: &ShellState,
    reject_follow: bool,
    value_options: &[&str],
    plus_is_option: bool,
    allow_filter: bool,
) -> Option<Vec<ToolActivity>> {
    read_activity(args, state, reject_follow, value_options, plus_is_option).or_else(|| {
        if !allow_filter {
            return None;
        }
        option_operands(args, value_options, plus_is_option)
            .and_then(|operands| operands.is_empty().then_some(Vec::new()))
    })
}

fn sed_activity(args: &[String], state: &ShellState) -> Option<Vec<ToolActivity>> {
    let mut quiet = false;
    let mut operands = Vec::new();
    let mut index = 0usize;

    while let Some(arg) = args.get(index) {
        match arg.as_str() {
            "-n" | "--quiet" | "--silent" => quiet = true,
            "-i" => return None,
            "--" => operands.extend(args[index + 1..].iter().map(String::as_str)),
            _ if arg.starts_with("-i") || arg.starts_with("--in-place") => return None,
            _ if arg.starts_with('-') => {}
            _ => operands.push(arg.as_str()),
        }
        if arg == "--" {
            break;
        }
        index = index.saturating_add(1);
    }

    if !quiet || operands.len() < 2 || !is_safe_sed_script(operands[0]) {
        return None;
    }

    let paths = resolve_paths(operands[1..].to_vec(), state);
    (!paths.is_empty()).then_some(vec![read_activity_from_paths(paths)])
}

fn is_safe_sed_script(script: &str) -> bool {
    let script = script.trim();
    !script.is_empty()
        && script.split(';').all(|part| {
            let part = part.trim();
            part.ends_with('p')
                && part.chars().all(|character| {
                    character.is_ascii_digit()
                        || matches!(character, ',' | '$' | '+' | '-' | '~' | 'p' | ' ' | '\t')
                })
        })
}

fn is_safe_sed_filter(args: &[String]) -> bool {
    let mut quiet = false;
    let mut scripts = Vec::new();
    let mut index = 0usize;

    while let Some(arg) = args.get(index) {
        match arg.as_str() {
            "-n" | "--quiet" | "--silent" => quiet = true,
            "-e" | "--expression" => {
                index = index.saturating_add(1);
                let Some(script) = args.get(index) else {
                    return false;
                };
                scripts.push(script.as_str());
            }
            "-i" => return false,
            _ if arg.starts_with("-i") || arg.starts_with("--in-place") => return false,
            _ if arg.starts_with('-') => {}
            _ => scripts.push(arg.as_str()),
        }
        index = index.saturating_add(1);
    }

    quiet && scripts.iter().any(|script| is_safe_sed_script(script))
}

fn list_activity(args: &[String], state: &ShellState) -> Option<Vec<ToolActivity>> {
    let mut paths = resolve_paths(
        option_operands(
            args,
            &[
                "-B",
                "-I",
                "-L",
                "-P",
                "-d",
                "-w",
                "--block-size",
                "--charset",
                "--color",
                "--exclude",
                "--filelimit",
                "--format",
                "--ignore-glob",
                "--level",
                "--max-depth",
                "--quoting-style",
                "--sort",
                "--time",
                "--time-style",
                "--width",
            ],
            false,
        )?,
        state,
    );
    if paths.is_empty() {
        paths.push(state.display_dir());
    }
    Some(vec![ToolActivity::List { paths }])
}

fn ripgrep_activity(args: &[String], state: &ShellState) -> Option<Vec<ToolActivity>> {
    if args.iter().any(|arg| arg == "--files") {
        let mut paths = resolve_paths(
            option_operands(
                args,
                &[
                    "-A",
                    "-B",
                    "-C",
                    "-g",
                    "-m",
                    "-T",
                    "-t",
                    "--after-context",
                    "--before-context",
                    "--colors",
                    "--context",
                    "--glob",
                    "--iglob",
                    "--max-count",
                    "--max-depth",
                    "--sort",
                    "--type",
                    "--type-add",
                    "--type-not",
                ],
                false,
            )?,
            state,
        );
        paths.retain(|path| path != "--files");
        if paths.is_empty() {
            paths.push(state.display_dir());
        }
        return Some(vec![ToolActivity::List { paths }]);
    }

    text_search_activity(args, state)
}

fn text_search_activity(args: &[String], state: &ShellState) -> Option<Vec<ToolActivity>> {
    search_activity(
        args,
        state,
        &["-e", "--regexp"],
        &[
            "-A",
            "--after-context",
            "-B",
            "--before-context",
            "-C",
            "--context",
            "-f",
            "--file",
            "-g",
            "--glob",
            "--iglob",
            "-m",
            "--max-count",
            "--max-depth",
            "--colors",
            "--sort",
            "-t",
            "--type",
            "--type-add",
            "-T",
            "--type-not",
        ],
    )
}

fn fd_activity(args: &[String], state: &ShellState) -> Option<Vec<ToolActivity>> {
    let operands = option_operands(
        args,
        &[
            "-d",
            "--max-depth",
            "-e",
            "--extension",
            "-E",
            "--exclude",
            "-t",
            "--type",
        ],
        false,
    )?;

    match operands.as_slice() {
        [] => Some(vec![ToolActivity::List {
            paths: vec![state.display_dir()],
        }]),
        [path] if is_pathish(path) => Some(vec![ToolActivity::List {
            paths: resolve_paths(vec![path], state),
        }]),
        [query] => Some(vec![ToolActivity::Search {
            query: (*query).to_string(),
            paths: search_paths(Vec::new(), state),
        }]),
        [query, paths @ ..] => Some(vec![ToolActivity::Search {
            query: (*query).to_string(),
            paths: search_paths(paths.to_vec(), state),
        }]),
    }
}

fn search_activity(
    args: &[String],
    state: &ShellState,
    pattern_options: &[&str],
    value_options: &[&str],
) -> Option<Vec<ToolActivity>> {
    let mut query = None;
    let mut paths = Vec::new();
    let mut index = 0usize;
    let mut literal = false;

    while let Some(arg) = args.get(index) {
        if literal {
            paths.push(arg.as_str());
            index = index.saturating_add(1);
            continue;
        }
        if arg == "--" {
            literal = true;
            index = index.saturating_add(1);
            continue;
        }
        if let Some(value) = inline_option_value(arg, pattern_options) {
            query = Some(value.to_string());
            index = index.saturating_add(1);
            continue;
        }
        if pattern_options.contains(&arg.as_str()) {
            index = index.saturating_add(1);
            query = args.get(index).cloned();
            index = index.saturating_add(1);
            continue;
        }
        if arg.starts_with('-') {
            if option_requires_value(arg, value_options) {
                index = index.saturating_add(1);
                args.get(index)?;
            }
            index = index.saturating_add(1);
            continue;
        }
        if query.is_none() {
            query = Some(arg.clone());
        } else {
            paths.push(arg.as_str());
        }
        index = index.saturating_add(1);
    }

    let query = query?;
    let paths = search_paths(paths, state);
    Some(vec![ToolActivity::Search { query, paths }])
}

fn find_activity(args: &[String], state: &ShellState) -> Option<Vec<ToolActivity>> {
    if args.iter().any(|arg| is_unsafe_find_arg(arg)) {
        return None;
    }

    let mut paths = Vec::new();
    let mut expression_start = 0usize;
    for (index, arg) in args.iter().enumerate() {
        if arg.starts_with('-') || matches!(arg.as_str(), "!" | "(") {
            expression_start = index;
            break;
        }
        paths.push(arg.as_str());
        expression_start = index.saturating_add(1);
    }
    if paths.is_empty() {
        paths.push(".");
    }

    let paths = resolve_paths(paths, state);
    if let Some(query) = find_query(&args[expression_start..]).ok()? {
        return Some(vec![ToolActivity::Search { query, paths }]);
    }
    Some(vec![ToolActivity::List { paths }])
}

fn is_unsafe_find_arg(arg: &str) -> bool {
    matches!(
        arg,
        "-delete" | "-exec" | "-execdir" | "-ok" | "-okdir" | "-fprint" | "-fprintf" | "-fls"
    )
}

fn find_query(args: &[String]) -> Result<Option<String>, ()> {
    let mut index = 0usize;
    while let Some(arg) = args.get(index) {
        match arg.as_str() {
            "-name" | "-iname" | "-path" | "-ipath" | "-regex" | "-iregex" => {
                return args
                    .get(index.saturating_add(1))
                    .cloned()
                    .map(Some)
                    .ok_or(());
            }
            "-type" | "-maxdepth" | "-mindepth" | "-size" | "-mtime" | "-newer" => {
                index = index.saturating_add(1);
                args.get(index).ok_or(())?;
            }
            _ => {}
        }
        index = index.saturating_add(1);
    }
    Ok(None)
}

fn git_activity(tokens: &[String], state: &ShellState) -> Option<Vec<ToolActivity>> {
    match tokens.get(1).map(String::as_str) {
        Some("grep") => search_activity(
            &tokens[2..],
            state,
            &["-e", "--regexp"],
            &[
                "-A",
                "--after-context",
                "-B",
                "--before-context",
                "-C",
                "--context",
                "--threads",
            ],
        ),
        Some("ls-files") => {
            let paths = resolve_paths(
                option_operands(
                    &tokens[2..],
                    &["--exclude", "--exclude-from", "--exclude-per-directory"],
                    false,
                )?,
                state,
            );
            let paths = if paths.is_empty() {
                vec![state.display_dir()]
            } else {
                paths
            };
            Some(vec![ToolActivity::List { paths }])
        }
        _ => None,
    }
}

fn option_operands<'a>(
    args: &'a [String],
    value_options: &[&str],
    plus_is_option: bool,
) -> Option<Vec<&'a str>> {
    let mut operands = Vec::new();
    let mut literal = false;
    let mut index = 0usize;

    while let Some(arg) = args.get(index) {
        if literal {
            operands.push(arg.as_str());
            index = index.saturating_add(1);
            continue;
        }
        if arg == "--" {
            literal = true;
            index = index.saturating_add(1);
            continue;
        }
        if arg.starts_with('-') || plus_is_option && arg.starts_with('+') {
            if option_requires_value(arg, value_options) {
                index = index.saturating_add(1);
                args.get(index)?;
            }
            index = index.saturating_add(1);
            continue;
        }
        operands.push(arg.as_str());
        index = index.saturating_add(1);
    }

    Some(operands)
}

fn option_requires_value(option: &str, value_options: &[&str]) -> bool {
    if option.contains('=') {
        return false;
    }
    value_options.contains(&option)
}

fn inline_option_value<'a>(option: &'a str, value_options: &[&str]) -> Option<&'a str> {
    let (name, value) = option.split_once('=')?;
    value_options.contains(&name).then_some(value)
}

fn is_pathish(path: &str) -> bool {
    path == "."
        || path == ".."
        || path.starts_with("./")
        || path.starts_with("../")
        || path.starts_with('/')
        || path.ends_with('/')
        || path.contains('/')
        || path.contains('\\')
}

fn is_redirection(token: &str) -> bool {
    let token = token.trim_start_matches(|character: char| character.is_ascii_digit());
    matches!(
        token,
        ">" | ">>" | "<" | "<<" | "&>" | "2>" | "2>>" | "1>" | "1>>"
    ) || token.starts_with('>')
        || token.starts_with('<')
        || token.starts_with("&>")
}

fn resolve_paths(paths: Vec<&str>, state: &ShellState) -> Vec<String> {
    paths
        .into_iter()
        .filter(|path| !path.is_empty())
        .map(|path| state.resolve_path(path))
        .collect()
}

fn search_paths(paths: Vec<&str>, state: &ShellState) -> Vec<String> {
    let paths = resolve_paths(paths, state);
    if paths.is_empty() && !state.is_default_dir() {
        return vec![state.display_dir()];
    }
    paths
}

fn coalesce_activities(activities: Vec<ToolActivity>) -> Vec<ToolActivity> {
    let mut coalesced: Vec<ToolActivity> = Vec::new();
    for activity in activities {
        if coalesced.last().is_some_and(|last| last == &activity) {
            continue;
        }
        if let (
            Some(ToolActivity::Read {
                files: existing, ..
            }),
            ToolActivity::Read { files, .. },
        ) = (coalesced.last_mut(), &activity)
        {
            for file in files {
                if !existing.iter().any(|existing_file| existing_file == file) {
                    existing.push(file.clone());
                }
            }
            continue;
        }
        coalesced.push(activity);
    }
    coalesced
}

fn read_activity_from_paths(paths: Vec<String>) -> ToolActivity {
    ToolActivity::Read {
        files: paths.into_iter().map(ReadTarget::path).collect(),
        compacted: false,
    }
}

fn has_unsafe_shell_expansion(text: &str) -> bool {
    text.contains("$(") || text.contains('`') || text.contains("<(") || text.contains(">(")
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ShellState {
    cwd: String,
}

impl Default for ShellState {
    fn default() -> Self {
        Self {
            cwd: ".".to_string(),
        }
    }
}

impl ShellState {
    fn chdir(&mut self, path: &str) {
        self.cwd = self.resolve_path(path);
    }

    fn resolve_path(&self, path: &str) -> String {
        if path.starts_with('/') || path.starts_with('~') || path.starts_with('$') {
            return normalize_path(path);
        }
        if self.cwd == "." {
            normalize_path(path)
        } else {
            normalize_path(&format!("{}/{path}", self.cwd))
        }
    }

    fn display_dir(&self) -> String {
        self.cwd.clone()
    }

    fn is_default_dir(&self) -> bool {
        self.cwd == "."
    }
}

fn normalize_path(path: &str) -> String {
    let absolute = path.starts_with('/');
    let mut components = Vec::new();

    for component in path.split('/') {
        match component {
            "" | "." => {}
            ".." => {
                if components.pop().is_none() && !absolute {
                    components.push("..");
                }
            }
            component => components.push(component),
        }
    }

    if absolute {
        if components.is_empty() {
            "/".to_string()
        } else {
            format!("/{}", components.join("/"))
        }
    } else if components.is_empty() {
        ".".to_string()
    } else {
        components.join("/")
    }
}

#[cfg(test)]
mod tests {
    use super::{ToolActivity, activity_from_command, looks_non_posix_shell_command};

    fn summaries(command: &str) -> Option<Vec<String>> {
        activity_from_command(command).map(|activity| {
            activity
                .activities
                .iter()
                .flat_map(ToolActivity::summaries)
                .collect()
        })
    }

    #[test]
    fn shell_activity_lists_reads_and_searches() {
        assert_eq!(
            summaries("ls crates && cat Cargo.toml && rg ToolInput crates/mimir-cli/src"),
            Some(vec![
                "List crates".to_string(),
                "Read Cargo.toml".to_string(),
                "Search ToolInput in crates/mimir-cli/src".to_string(),
            ])
        );
    }

    #[test]
    fn shell_activity_keeps_quoted_queries() {
        assert_eq!(
            summaries("rg \"foo bar\" \"src dir\""),
            Some(vec!["Search foo bar in src dir".to_string()])
        );
    }

    #[test]
    fn shell_activity_keeps_quoted_and_escaped_connectors_inside_arguments() {
        assert_eq!(
            summaries(r#"cat "a|b.txt"; cat c\&d.txt && rg "x;y" src || true"#),
            Some(vec![
                "Read a|b.txt, c&d.txt".to_string(),
                "Search x;y in src".to_string(),
            ])
        );
    }

    #[test]
    fn shell_activity_unwraps_shell_lc() {
        assert_eq!(
            summaries("bash -lc 'ls crates && rg ToolInput crates/mimir-cli/src'"),
            Some(vec![
                "List crates".to_string(),
                "Search ToolInput in crates/mimir-cli/src".to_string(),
            ])
        );
    }

    #[test]
    fn windows_shell_commands_skip_posix_activity_parsing() {
        for command in [
            "dir crates",
            "type Cargo.toml",
            "where cargo",
            "cmd /c dir",
            "python.exe -V",
            "echo %USERPROFILE%",
        ] {
            assert!(
                looks_non_posix_shell_command(command),
                "{command} should render as generic shell"
            );
        }
    }

    #[test]
    fn shell_activity_tracks_simple_cd_state() {
        assert_eq!(
            summaries("cd crates && cat mimir-cli/Cargo.toml"),
            Some(vec!["Read crates/mimir-cli/Cargo.toml".to_string()])
        );
    }

    #[test]
    fn shell_activity_dedupes_adjacent_matches() {
        assert_eq!(
            summaries("ls crates && ls crates"),
            Some(vec!["List crates".to_string()])
        );
    }

    #[test]
    fn shell_activity_coalesces_adjacent_reads() {
        assert_eq!(
            summaries("cat a.txt && head -n 5 b.txt && cat b.txt"),
            Some(vec!["Read a.txt, b.txt".to_string()])
        );
    }

    #[test]
    fn shell_activity_accepts_safe_find() {
        assert_eq!(
            summaries("find src -name '*.rs'"),
            Some(vec!["Search *.rs in src".to_string()])
        );
    }

    #[test]
    fn shell_activity_rejects_unsafe_find() {
        assert_eq!(summaries("find src -delete"), None);
    }

    #[test]
    fn shell_activity_rejects_malformed_quotes() {
        assert_eq!(summaries("cat \"unterminated"), None);
    }

    #[test]
    fn shell_activity_ignores_empty_input() {
        assert_eq!(summaries("   "), None);
    }

    #[test]
    fn shell_activity_rejects_mixed_unknown_commands() {
        assert_eq!(summaries("ls crates && cargo build"), None);
    }

    #[test]
    fn shell_activity_rejects_redirected_commands() {
        assert_eq!(summaries("cat missing 2>/dev/null"), None);
        assert_eq!(summaries("rg needle src > matches.txt"), None);
    }

    #[test]
    fn shell_activity_rejects_shell_expansions() {
        assert_eq!(summaries("cat $(pwd)/Cargo.toml"), None);
        assert_eq!(summaries("cat `pwd`/Cargo.toml"), None);
        assert_eq!(summaries("cat <(rg needle src)"), None);
    }

    #[test]
    fn shell_activity_treats_head_after_pipe_as_output_limiter() {
        assert_eq!(
            summaries("find /home/alice/code/cersei -maxdepth 2 -type d | head -50"),
            Some(vec!["List cersei".to_string()])
        );
    }

    #[test]
    fn shell_activity_lists_ripgrep_files_and_ignores_pipe_formatters() {
        assert_eq!(
            summaries("rg --files webview/src | sed -n '1,20p' | nl -ba"),
            Some(vec!["List webview/src".to_string()])
        );
        assert_eq!(
            summaries("rg --files | wc -l"),
            Some(vec!["List files".to_string()])
        );
    }

    #[test]
    fn shell_activity_reads_common_read_variants() {
        assert_eq!(
            summaries("cat -n Cargo.toml && batcat --theme TwoDark README.md"),
            Some(vec!["Read Cargo.toml, README.md".to_string()])
        );
    }

    #[test]
    fn shell_activity_accepts_common_search_commands() {
        assert_eq!(
            summaries(
                "egrep -R TODO src && fgrep -l FIXME crates && pt needle app && rga pdf docs"
            ),
            Some(vec![
                "Search TODO in src".to_string(),
                "Search FIXME in crates".to_string(),
                "Search needle in app".to_string(),
                "Search pdf in docs".to_string(),
            ])
        );
    }

    #[test]
    fn shell_activity_splits_fd_list_and_search() {
        assert_eq!(
            summaries("fd -t f src/ && fd main src"),
            Some(vec![
                "List src".to_string(),
                "Search main in src".to_string(),
            ])
        );
    }

    #[test]
    fn shell_activity_drops_safe_decorators() {
        assert_eq!(
            summaries("printf '\\n== Cargo ==\\n'; cat Cargo.toml && rg --files || true"),
            Some(vec![
                "Read Cargo.toml".to_string(),
                "List files".to_string(),
            ])
        );
    }

    #[test]
    fn shell_activity_rejects_output_limiters_outside_pipes() {
        assert_eq!(summaries("ls crates && head -50"), None);
    }
}
