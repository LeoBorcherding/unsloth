//! Tree-sitter based bash command safety analysis.
//!
//! Parses bash commands into ASTs and validates them for safety before execution.
//! Detects dangerous constructs like command substitution, process substitution,
//! variable expansion in dangerous contexts, and destructive operations.

use tree_sitter::{Parser, Tree};

/// Risk level of a bash command.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum BashRiskLevel {
    /// Safe: read-only commands, navigation, inspection.
    Safe,
    /// Moderate: writes files, runs builds, modifies state.
    Moderate,
    /// High: destructive operations, network access, privilege escalation.
    High,
    /// Forbidden: never auto-approve (rm -rf /, sudo, etc.).
    Forbidden,
}

impl BashRiskLevel {
    /// Returns the permission level required for this command risk.
    #[must_use]
    pub const fn permission_level(self) -> crate::PermissionLevel {
        match self {
            Self::Safe => crate::PermissionLevel::ReadOnly,
            Self::Moderate => crate::PermissionLevel::Execute,
            Self::High => crate::PermissionLevel::Dangerous,
            Self::Forbidden => crate::PermissionLevel::Forbidden,
        }
    }
}

/// Command and arguments detected in a bash input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BashCommandInvocation {
    /// Command name as parsed from the shell input.
    pub name: String,
    /// Parsed command arguments with simple quote trimming applied.
    pub args: Vec<String>,
    /// File paths that this command invocation reads from.
    pub read_paths: Vec<String>,
    /// Whether this invocation bounds its visible output.
    pub output_bound: bool,
}

/// Semantic role detected for a parsed command invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BashInvocationRole {
    /// Command runs a test suite or test script.
    Test,
    /// Command verifies code or generated output.
    Verification,
    /// Command discovers files, symbols, or text.
    Discovery,
}

impl BashCommandInvocation {
    /// Checks whether this invocation has a semantic role.
    #[must_use]
    pub fn has_role(&self, role: BashInvocationRole) -> bool {
        match role {
            BashInvocationRole::Test => self.runs_tests(),
            BashInvocationRole::Verification => self.performs_verification(),
            BashInvocationRole::Discovery => self.performs_discovery(),
        }
    }

    /// Returns true when this invocation runs tests.
    #[must_use]
    pub fn runs_tests(&self) -> bool {
        is_test_invocation(self)
    }

    /// Returns true when this invocation verifies code or outputs.
    #[must_use]
    pub fn performs_verification(&self) -> bool {
        is_verification_invocation(self)
    }

    /// Returns true when this invocation is shell discovery.
    #[must_use]
    pub fn performs_discovery(&self) -> bool {
        is_discovery_invocation(self)
    }

    /// Returns true when read paths constrain discovery to specific paths.
    #[must_use]
    pub fn has_specific_read_scope(&self) -> bool {
        self.read_paths.iter().any(|path| {
            let path = path.trim();
            !matches!(path, "" | "." | "./" | "/" | "/*")
        })
    }
}

/// Result of analyzing a bash command.
#[derive(Debug, Clone)]
pub struct BashAnalysis {
    pub risk: BashRiskLevel,
    pub reasons: Vec<String>,
    /// File paths that the command reads from.
    pub read_paths: Vec<String>,
    /// File paths that the command writes to.
    pub write_paths: Vec<String>,
    /// Commands detected in the input.
    pub commands: Vec<String>,
    /// Commands and parsed arguments detected in the input.
    pub invocations: Vec<BashCommandInvocation>,
}

impl BashAnalysis {
    /// Returns true when any parsed invocation runs tests.
    #[must_use]
    pub fn runs_tests(&self) -> bool {
        self.invocations
            .iter()
            .any(BashCommandInvocation::runs_tests)
    }

    /// Returns true when any parsed invocation verifies code or outputs.
    #[must_use]
    pub fn performs_verification(&self) -> bool {
        self.invocations
            .iter()
            .any(BashCommandInvocation::performs_verification)
    }

    /// Returns true when any parsed invocation performs discovery.
    #[must_use]
    pub fn performs_discovery(&self) -> bool {
        self.invocations
            .iter()
            .any(BashCommandInvocation::performs_discovery)
    }

    /// Returns true when any parsed invocation bounds visible output.
    #[must_use]
    pub fn has_output_bound(&self) -> bool {
        self.invocations
            .iter()
            .any(|invocation| invocation.output_bound)
    }
}

/// Parse a bash command string into a tree-sitter AST.
#[must_use]
pub fn parse_bash(source: &str) -> Option<Tree> {
    let mut parser = Parser::new();
    let lang = tree_sitter_bash::LANGUAGE;
    parser.set_language(&lang.into()).ok()?;
    parser.parse(source, None)
}

/// Analyze a bash command for safety.
#[must_use]
pub fn analyze_command(source: &str) -> BashAnalysis {
    let mut analysis = BashAnalysis {
        risk: BashRiskLevel::Safe,
        reasons: Vec::new(),
        read_paths: Vec::new(),
        write_paths: Vec::new(),
        commands: Vec::new(),
        invocations: Vec::new(),
    };

    let Some(tree) = parse_bash(source) else {
        analysis.risk = BashRiskLevel::High;
        analysis.reasons.push("Failed to parse command".into());
        return analysis;
    };

    let root = tree.root_node();
    if root.has_error() {
        analysis.risk = BashRiskLevel::Moderate;
        analysis.reasons.push("Command has parse errors".into());
    }

    // Walk the AST
    let mut stack = vec![root];
    let bytes = source.as_bytes();

    while let Some(node) = stack.pop() {
        let kind = node.kind();

        // Check for dangerous constructs
        match kind {
            // Command substitution: $(cmd) or `cmd`
            "command_substitution" => {
                raise(
                    &mut analysis,
                    BashRiskLevel::Moderate,
                    "command substitution detected",
                );
            }
            // Process substitution: <(cmd) or >(cmd)
            "process_substitution" => {
                raise(
                    &mut analysis,
                    BashRiskLevel::Moderate,
                    "process substitution detected",
                );
            }
            // Redirections: could overwrite files
            "file_redirect" | "heredoc_redirect" => {
                raise(
                    &mut analysis,
                    BashRiskLevel::Moderate,
                    "file redirection detected",
                );
                // Try to extract target path
                if let Ok(redirect) = node.utf8_text(bytes)
                    && is_fd_redirect(redirect)
                {
                    // Descriptor redirects such as `2>&1` do not write files.
                } else if let Some(dest) = node.child_by_field_name("destination")
                    && let Ok(path) = dest.utf8_text(bytes)
                {
                    analysis.write_paths.push(path.to_string());
                }
            }
            // Pipeline: moderate risk (data flows between processes)
            "pipeline" => {
                raise(&mut analysis, BashRiskLevel::Moderate, "pipeline detected");
            }
            // Extract command names
            "command" => {
                if let Some(name_node) = node.child_by_field_name("name")
                    && let Ok(cmd_name) = name_node.utf8_text(bytes)
                {
                    let args = extract_arguments(&node, bytes);
                    let read_paths = read_paths_for_invocation(cmd_name, &args);
                    let output_bound = output_bound_for_invocation(cmd_name, &args);
                    for path in &read_paths {
                        push_read_path(&mut analysis, path);
                    }
                    analysis.commands.push(cmd_name.to_string());
                    analysis.invocations.push(BashCommandInvocation {
                        name: cmd_name.to_string(),
                        args: args.clone(),
                        read_paths,
                        output_bound,
                    });
                    classify_command(cmd_name, &mut analysis, &args);
                }
            }
            _ => {}
        }

        // Push children for traversal
        for i in 0..node.child_count() {
            let Ok(index) = u32::try_from(i) else {
                break;
            };
            if let Some(child) = node.child(index) {
                stack.push(child);
            }
        }
    }

    analysis
}

/// Classify a specific command by name.
fn classify_command(name: &str, analysis: &mut BashAnalysis, args: &[String]) {
    match name {
        // ── Forbidden ──
        "sudo" | "doas" | "su" => {
            raise(analysis, BashRiskLevel::Forbidden, "privilege escalation");
        }

        // ── High risk: destructive ──
        "rm" => {
            // Check for -rf or dangerous flags
            if args
                .iter()
                .any(|a| a.contains("rf") || a == "/" || a == "/*")
            {
                raise(
                    analysis,
                    BashRiskLevel::Forbidden,
                    "rm -rf or root deletion",
                );
            } else {
                raise(analysis, BashRiskLevel::High, "file deletion (rm)");
            }
            for arg in args {
                if !arg.starts_with('-') {
                    analysis.write_paths.push(arg.clone());
                }
            }
        }
        "chmod" | "chown" | "chgrp" => {
            raise(
                analysis,
                BashRiskLevel::High,
                &format!("permission change ({name})"),
            );
        }
        "kill" | "killall" | "pkill" => {
            raise(analysis, BashRiskLevel::High, "process termination");
        }
        "dd" | "mkfs" | "fdisk" | "mount" | "umount" => {
            raise(
                analysis,
                BashRiskLevel::Forbidden,
                &format!("disk operation ({name})"),
            );
        }
        "curl" | "wget" => {
            raise(analysis, BashRiskLevel::High, "network download");
        }
        "ssh" | "scp" | "rsync" => {
            raise(analysis, BashRiskLevel::High, "remote access");
        }

        // ── Moderate risk: writes ──
        "cp" | "mv" | "install" => {
            raise(
                analysis,
                BashRiskLevel::Moderate,
                &format!("file operation ({name})"),
            );
            for arg in args {
                if !arg.starts_with('-') {
                    analysis.write_paths.push(arg.clone());
                }
            }
        }
        "mkdir" | "rmdir" | "touch" => {
            raise(
                analysis,
                BashRiskLevel::Moderate,
                &format!("directory/file creation ({name})"),
            );
        }
        "git" => {
            let subcommand = args.first().map_or("", String::as_str);
            match subcommand {
                "push" | "reset" | "checkout" | "clean" | "rebase" => {
                    raise(analysis, BashRiskLevel::High, &format!("git {subcommand}"));
                }
                "status" | "log" | "diff" | "branch" | "show" | "blame" | "stash" => {
                    // Read-only git commands are safe
                }
                _ => {
                    raise(
                        analysis,
                        BashRiskLevel::Moderate,
                        &format!("git {subcommand}"),
                    );
                }
            }
        }
        "npm" | "yarn" | "pnpm" | "pip" | "cargo" => {
            let subcommand = args.first().map_or("", String::as_str);
            match subcommand {
                "install" | "add" | "remove" | "uninstall" | "publish" | "run" | "exec"
                | "test" | "build" | "check" | "clippy" | "fmt" => {
                    raise(
                        analysis,
                        BashRiskLevel::Moderate,
                        &format!("{name} {subcommand}"),
                    );
                }
                _ => {}
            }
        }

        // ── Safe: read-only ──
        "ls" | "cat" | "head" | "tail" | "less" | "more" | "wc" | "file" | "stat" | "find"
        | "grep" | "rg" | "ag" | "fd" | "tree" | "du" | "df" | "echo" | "printf" | "date"
        | "whoami" | "hostname" | "uname" | "env" | "printenv" | "which" | "type" | "command"
        | "pwd" | "cd" | "pushd" | "popd" | "true" | "false" | "test" | "expr" | "seq" | "sort"
        | "uniq" | "tr" | "cut" | "awk" | "sed" | "jq" | "yq" | "xargs" | "tee" => {
            // These are generally safe (read-only or formatting)
        }

        // ── Unknown: moderate by default ──
        _ => {
            raise(
                analysis,
                BashRiskLevel::Moderate,
                &format!("unknown command: {name}"),
            );
        }
    }
}

fn read_paths_for_invocation(name: &str, args: &[String]) -> Vec<String> {
    let mut paths = Vec::new();
    match name {
        "grep" | "rg" | "ag" => {
            for path in search_path_args(args) {
                push_read_path_candidate(&mut paths, path);
            }
        }
        "git" if args.first().is_some_and(|arg| arg == "grep") => {
            for path in search_path_args(&args[1..]) {
                push_read_path_candidate(&mut paths, path);
            }
        }
        "find" => {
            if let Some(path) = positional_args(args).first() {
                push_read_path_candidate(&mut paths, path);
            }
        }
        "fd" => {
            for path in positional_args(args).iter().skip(1) {
                push_read_path_candidate(&mut paths, path);
            }
        }
        "sed" | "awk" => {
            if let Some(path) = positional_args(args).last() {
                push_read_path_candidate(&mut paths, path);
            }
        }
        "ls" | "tree" | "cat" | "head" | "tail" | "less" | "more" | "wc" | "file" | "stat"
        | "sort" | "uniq" => {
            for path in positional_args(args) {
                push_read_path_candidate(&mut paths, path);
            }
        }
        _ => {}
    }
    paths
}

fn output_bound_for_invocation(name: &str, args: &[String]) -> bool {
    match name {
        "head" | "tail" => true,
        "grep" | "rg" | "ag" => search_args_have_output_bound(args),
        "git" if args.first().is_some_and(|arg| arg == "grep") => {
            search_args_have_output_bound(&args[1..])
        }
        _ => false,
    }
}

fn search_path_args(args: &[String]) -> Vec<&str> {
    positional_args(args).into_iter().skip(1).collect()
}

fn search_args_have_output_bound(args: &[String]) -> bool {
    args.iter().any(|arg| {
        matches!(
            arg.as_str(),
            "--count" | "--files-with-matches" | "--max-count" | "-c" | "-l" | "-m"
        ) || arg.starts_with("--max-count=")
            || arg.strip_prefix('-').is_some_and(|flags| {
                !flags.starts_with('-') && flags.chars().any(|flag| matches!(flag, 'c' | 'l' | 'm'))
            })
    })
}

fn positional_args(args: &[String]) -> Vec<&str> {
    let mut positional = Vec::new();
    let mut skip_next = false;

    for (index, arg) in args.iter().enumerate() {
        if skip_next {
            skip_next = false;
            continue;
        }

        let Some(classification) = classify_arg(arg) else {
            positional.push(arg.as_str());
            continue;
        };

        match classification {
            ArgClassification::EndOfOptions => {
                positional.extend(args.iter().skip(index + 1).map(String::as_str));
                break;
            }
            ArgClassification::Flag => {}
            ArgClassification::OptionWithValue => {
                skip_next = !arg.contains('=');
            }
        }
    }

    positional
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArgClassification {
    EndOfOptions,
    Flag,
    OptionWithValue,
}

fn classify_arg(arg: &str) -> Option<ArgClassification> {
    if arg == "--" {
        return Some(ArgClassification::EndOfOptions);
    }

    if let Some(long) = arg.strip_prefix("--") {
        return Some(if long_option_takes_value(long) {
            ArgClassification::OptionWithValue
        } else {
            ArgClassification::Flag
        });
    }

    if let Some(short) = arg.strip_prefix('-')
        && !short.is_empty()
    {
        return Some(
            if long_option_takes_value(short) || short_option_takes_value(short) {
                ArgClassification::OptionWithValue
            } else {
                ArgClassification::Flag
            },
        );
    }

    None
}

fn long_option_takes_value(option: &str) -> bool {
    let option = option.split_once('=').map_or(option, |(name, _)| name);
    matches!(
        option,
        "after-context"
            | "before-context"
            | "context"
            | "exclude"
            | "exclude-dir"
            | "glob"
            | "ignore-file"
            | "include"
            | "max-count"
            | "max-depth"
            | "maxdepth"
            | "name"
            | "path"
            | "regexp"
            | "type"
    )
}

fn short_option_takes_value(option: &str) -> bool {
    option.chars().any(|flag| {
        matches!(
            flag,
            'A' | 'B' | 'C' | 'D' | 'M' | 'e' | 'f' | 'g' | 'm' | 't'
        )
    })
}

fn push_read_path(analysis: &mut BashAnalysis, path: &str) {
    push_read_path_candidate(&mut analysis.read_paths, path);
}

fn push_read_path_candidate(paths: &mut Vec<String>, path: &str) {
    if is_read_path_candidate(path) && !paths.iter().any(|existing| existing == path) {
        paths.push(path.to_string());
    }
}

fn is_read_path_candidate(path: &str) -> bool {
    !path.is_empty() && !path.starts_with('-') && !path.starts_with('$')
}

fn is_fd_redirect(redirect: &str) -> bool {
    let compact = redirect.split_whitespace().collect::<String>();
    compact.contains(">&") || compact.contains("<&")
}

fn is_test_invocation(invocation: &BashCommandInvocation) -> bool {
    let name = command_basename(&invocation.name);
    let args = invocation.args.as_slice();

    match name {
        "pytest" | "jest" | "mocha" | "unittest" => true,
        "cargo" => args
            .first()
            .is_some_and(|arg| matches!(arg.as_str(), "test" | "nextest")),
        "go" => args.first().is_some_and(|arg| arg == "test"),
        "python" | "python3" => python_runs_tests(args),
        "npm" | "pnpm" | "yarn" => package_manager_runs_tests(args),
        "make" => args.iter().any(|arg| is_test_script_name(arg)),
        "bash" | "sh" | "zsh" => shell_runs_test_script(args),
        "uv" => uv_runs_tests(args),
        _ => is_test_script_name(name),
    }
}

fn is_verification_invocation(invocation: &BashCommandInvocation) -> bool {
    if is_test_invocation(invocation) {
        return true;
    }

    let name = command_basename(&invocation.name);
    let args = invocation.args.as_slice();

    match name {
        "cat" | "node" => true,
        "cargo" => args
            .first()
            .is_some_and(|arg| matches!(arg.as_str(), "check" | "clippy" | "fmt")),
        "python" | "python3" => args.iter().any(|arg| is_verification_script_name(arg)),
        "bash" | "sh" | "zsh" => args.iter().any(|arg| is_verification_script_name(arg)),
        "npm" | "pnpm" | "yarn" => package_manager_runs_verification(args),
        _ => is_verification_script_name(name),
    }
}

fn is_discovery_invocation(invocation: &BashCommandInvocation) -> bool {
    let name = command_basename(&invocation.name);
    matches!(name, "rg" | "grep" | "ag" | "find" | "fd" | "ls" | "tree")
        || name == "git" && invocation.args.first().is_some_and(|arg| arg == "grep")
}

fn python_runs_tests(args: &[String]) -> bool {
    args.first().is_some_and(|arg| {
        matches!(arg.as_str(), "-m" | "-um")
            && args
                .get(1)
                .is_some_and(|module| matches!(module.as_str(), "pytest" | "unittest"))
    })
}

fn package_manager_runs_tests(args: &[String]) -> bool {
    let Some((command_index, command)) = first_non_option_arg(args) else {
        return false;
    };

    if is_test_script_name(command) {
        return true;
    }

    command == "run"
        && args
            .iter()
            .skip(command_index + 1)
            .find(|arg| !arg.starts_with('-'))
            .is_some_and(|script| is_test_script_name(script))
}

fn package_manager_runs_verification(args: &[String]) -> bool {
    package_manager_runs_tests(args)
        || first_non_option_arg(args)
            .is_some_and(|(_, command)| is_verification_script_name(command))
}

fn shell_runs_test_script(args: &[String]) -> bool {
    first_non_option_arg(args).is_some_and(|(_, script)| is_test_script_name(script))
}

fn uv_runs_tests(args: &[String]) -> bool {
    args.first().is_some_and(|arg| arg == "run")
        && args
            .iter()
            .skip(1)
            .find(|arg| !arg.starts_with('-'))
            .is_some_and(|command| {
                let invocation = BashCommandInvocation {
                    name: command.clone(),
                    args: args.iter().skip(2).cloned().collect(),
                    read_paths: Vec::new(),
                    output_bound: false,
                };
                is_test_invocation(&invocation)
            })
}

fn first_non_option_arg(args: &[String]) -> Option<(usize, &str)> {
    args.iter()
        .enumerate()
        .find(|(_, arg)| !arg.starts_with('-'))
        .map(|(index, arg)| (index, arg.as_str()))
}

fn is_test_script_name(name: &str) -> bool {
    let name = command_basename(name);
    matches!(
        name,
        "test"
            | "test.sh"
            | "test.py"
            | "run-tests"
            | "run-tests.sh"
            | "run_tests"
            | "run_tests.sh"
    ) || name.starts_with("test:")
        || name.starts_with("test-")
        || name.starts_with("test_")
}

fn is_verification_script_name(name: &str) -> bool {
    let name = command_basename(name);
    is_test_script_name(name)
        || matches!(name, "check.py" | "verify.py" | "test_outputs.py")
        || name.starts_with("check:")
        || name.starts_with("check-")
        || name.starts_with("check_")
        || name.starts_with("verify:")
        || name.starts_with("verify-")
        || name.starts_with("verify_")
}

fn command_basename(command: &str) -> &str {
    command.rsplit(['/', '\\']).next().unwrap_or(command)
}

/// Extract command arguments from AST.
fn extract_arguments(node: &tree_sitter::Node, bytes: &[u8]) -> Vec<String> {
    let mut args = Vec::new();
    let mut cursor = node.walk();

    for child in node.children(&mut cursor) {
        match child.kind() {
            "word" | "string" | "raw_string" | "number" | "concatenation" => {
                if let Ok(text) = child.utf8_text(bytes) {
                    // Skip the command name (first word)
                    if child.start_byte() > node.child(0).map_or(0, |child| child.end_byte()) {
                        args.push(text.trim_matches(|c| c == '"' || c == '\'').to_string());
                    }
                }
            }
            _ => {}
        }
    }

    args
}

/// Raise the risk level if the new level is higher.
fn raise(analysis: &mut BashAnalysis, level: BashRiskLevel, reason: &str) {
    if level > analysis.risk {
        analysis.risk = level;
    }
    analysis.reasons.push(reason.to_string());
}

/// Quick check: is a command safe to auto-approve?
#[must_use]
pub fn is_safe(source: &str) -> bool {
    analyze_command(source).risk <= BashRiskLevel::Safe
}

/// Quick check: should a command be blocked?
#[must_use]
pub fn is_forbidden(source: &str) -> bool {
    analyze_command(source).risk >= BashRiskLevel::Forbidden
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_safe_commands() {
        assert!(is_safe("ls -la"));
        assert!(is_safe("cat README.md"));
        assert!(is_safe("grep -r 'TODO' src/"));
        assert!(is_safe("pwd"));
        assert!(is_safe("echo hello"));
    }

    #[test]
    fn test_moderate_commands() {
        let a = analyze_command("mkdir -p /tmp/test");
        assert_eq!(a.risk, BashRiskLevel::Moderate);

        let a = analyze_command("cargo build");
        assert_eq!(a.risk, BashRiskLevel::Moderate);

        let a = analyze_command("cp file1.txt file2.txt");
        assert_eq!(a.risk, BashRiskLevel::Moderate);
    }

    #[test]
    fn test_high_risk_commands() {
        let a = analyze_command("rm important_file.txt");
        assert_eq!(a.risk, BashRiskLevel::High);

        let a = analyze_command("chmod 777 /tmp/file");
        assert_eq!(a.risk, BashRiskLevel::High);

        let a = analyze_command("curl https://example.com/script.sh");
        assert_eq!(a.risk, BashRiskLevel::High);
    }

    #[test]
    fn test_forbidden_commands() {
        assert!(is_forbidden("sudo rm -rf /"));
        assert!(is_forbidden("rm -rf /"));
        assert!(is_forbidden("dd if=/dev/zero of=/dev/sda"));
    }

    #[test]
    fn test_git_classification() {
        let a = analyze_command("git status");
        assert_eq!(a.risk, BashRiskLevel::Safe);

        let a = analyze_command("git log --oneline");
        assert_eq!(a.risk, BashRiskLevel::Safe);

        let a = analyze_command("git push origin main");
        assert_eq!(a.risk, BashRiskLevel::High);

        let a = analyze_command("git add .");
        assert_eq!(a.risk, BashRiskLevel::Moderate);
    }

    #[test]
    fn test_pipeline_detection() {
        let a = analyze_command("cat file | grep pattern");
        assert!(a.risk >= BashRiskLevel::Moderate);
        assert!(a.reasons.iter().any(|r| r.contains("pipeline")));
    }

    #[test]
    fn test_command_extraction() {
        let a = analyze_command("ls -la && echo done && cat file.txt");
        assert!(a.commands.contains(&"ls".to_string()));
        assert!(a.commands.contains(&"echo".to_string()));
        assert!(a.commands.contains(&"cat".to_string()));
        assert!(a.invocations.iter().any(|command| command.name == "cat"
            && command.args.iter().map(String::as_str).eq(["file.txt"])));
    }

    #[test]
    fn test_read_path_extraction() {
        let a = analyze_command("grep -n \"needle\" crates/cersei/src/lib.rs | head -20");
        assert!(
            a.read_paths
                .contains(&"crates/cersei/src/lib.rs".to_string())
        );
        assert!(a.invocations.iter().any(|command| command.name == "head"
            && command.args.iter().map(String::as_str).eq(["-20"])
            && command.output_bound));
        assert!(a.invocations.iter().any(|command| {
            command.name == "grep"
                && command
                    .read_paths
                    .contains(&"crates/cersei/src/lib.rs".to_string())
        }));

        let a = analyze_command("git grep --files-with-matches needle -- crates/cersei-agent");
        assert!(a.read_paths.contains(&"crates/cersei-agent".to_string()));
        assert!(a.invocations.iter().any(|command| {
            command.name == "git"
                && command
                    .read_paths
                    .contains(&"crates/cersei-agent".to_string())
                && command.output_bound
        }));
    }

    #[test]
    fn test_invocation_roles_for_verification() {
        for command in [
            "cargo test",
            "python -m pytest tests",
            "npm run test:unit",
            "bash run-tests.sh",
            "uv run pytest tests",
        ] {
            let analysis = analyze_command(command);

            assert!(analysis.runs_tests(), "{command}");
            assert!(analysis.performs_verification(), "{command}");
            assert!(analysis.invocations.iter().any(|invocation| {
                invocation.has_role(BashInvocationRole::Test)
                    && invocation.has_role(BashInvocationRole::Verification)
            }));
        }

        for command in ["cargo check", "cargo clippy", "python verify.py"] {
            let analysis = analyze_command(command);

            assert!(!analysis.runs_tests(), "{command}");
            assert!(analysis.performs_verification(), "{command}");
            assert!(analysis.invocations.iter().any(|invocation| {
                invocation.has_role(BashInvocationRole::Verification)
                    && !invocation.has_role(BashInvocationRole::Test)
            }));
        }

        let analysis = analyze_command("echo verify.py");
        assert!(!analysis.runs_tests());
        assert!(!analysis.performs_verification());
    }

    #[test]
    fn test_invocation_roles_for_discovery() {
        let analysis = analyze_command("rg --max-count 3 needle crates/cersei-agent");

        assert!(analysis.performs_discovery());
        assert!(analysis.has_output_bound());
        assert!(analysis.invocations.iter().any(|invocation| {
            invocation.has_role(BashInvocationRole::Discovery)
                && invocation.has_specific_read_scope()
                && invocation.output_bound
        }));

        let analysis =
            analyze_command("git grep --files-with-matches needle -- crates/cersei-agent");
        assert!(analysis.performs_discovery());
        assert!(analysis.has_output_bound());
    }

    #[test]
    fn descriptor_redirects_are_not_file_writes() {
        let analysis = analyze_command(r#"ls -la sample.txt 2>&1 || echo "File not found""#);

        assert!(analysis.write_paths.is_empty());
        assert!(analysis.commands.iter().any(|command| command == "ls"));
        assert!(analysis.commands.iter().any(|command| command == "echo"));
    }

    #[test]
    fn test_parse_bash() {
        let tree = parse_bash("echo hello world");
        assert!(tree.is_some());
        let tree = tree.unwrap();
        assert!(!tree.root_node().has_error());
    }
}
