use cersei_tools::{
    tool_names,
    tool_primitives::bash_safety::{BashCommandInvocation, analyze_command},
};

use crate::ToolCallRecord;

#[derive(Debug)]
pub(super) enum BenchmarkVerification {
    NotRun,
    Failed(String),
    Passed,
}

pub(super) fn check_tests(tool_calls: &[ToolCallRecord]) -> BenchmarkVerification {
    for tool_call in tool_calls.iter().rev().take(30) {
        let Some(run) = BashRun::from_tool_call(tool_call) else {
            continue;
        };

        if !bash_command_runs_tests(run.command) {
            continue;
        }

        return if run.failed {
            BenchmarkVerification::Failed(run.output.to_string())
        } else {
            BenchmarkVerification::Passed
        };
    }

    BenchmarkVerification::NotRun
}

struct BashRun<'a> {
    command: &'a str,
    output: &'a str,
    failed: bool,
}

impl<'a> BashRun<'a> {
    fn from_tool_call(tool_call: &'a ToolCallRecord) -> Option<Self> {
        if tool_call.name != tool_names::BASH {
            return None;
        }

        let command = tool_call
            .details
            .get("command")
            .and_then(serde_json::Value::as_str)?;
        let timed_out = tool_call
            .details
            .get("timedOut")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let exit_code = tool_call
            .details
            .get("exitCode")
            .and_then(serde_json::Value::as_i64);
        let failed = timed_out || tool_call.is_error || exit_code.is_some_and(|code| code != 0);

        Some(Self {
            command,
            output: &tool_call.result,
            failed,
        })
    }
}

fn bash_command_runs_tests(command: &str) -> bool {
    bash_command_has_invocation(command, is_test_invocation)
}

fn bash_command_performs_verification(command: &str) -> bool {
    bash_command_has_invocation(command, is_verification_invocation)
}

fn bash_command_has_invocation(
    command: &str,
    predicate: impl FnMut(&BashCommandInvocation) -> bool,
) -> bool {
    analyze_command(command).invocations.iter().any(predicate)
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

pub(super) fn is_verification_tool_call(tool_call: &ToolCallRecord) -> bool {
    BashRun::from_tool_call(tool_call)
        .is_some_and(|run| bash_command_performs_verification(run.command))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn bash_call(command: &str, result: &str, is_error: bool) -> ToolCallRecord {
        ToolCallRecord {
            name: cersei_tools::tool_names::BASH.to_string(),
            id: "tool-1".to_string(),
            input: serde_json::json!({ "command": command }),
            result: result.to_string(),
            is_error,
            details: serde_json::json!({
                "shell": "bash",
                "command": command,
                "exitCode": i32::from(is_error),
                "timedOut": false,
            }),
            presentation: cersei_tools::ToolPresentation::new(
                cersei_tools::ToolDisplayKind::for_tool_name(cersei_tools::tool_names::BASH),
            ),
            duration: Duration::ZERO,
        }
    }

    #[test]
    fn check_uses_latest_test_result() {
        let calls = vec![
            bash_call("cargo test", "failed", true),
            bash_call("cargo test", "test result: ok. 1 passed", false),
        ];

        assert!(matches!(check_tests(&calls), BenchmarkVerification::Passed));
    }

    #[test]
    fn check_uses_exit_status_not_output_words() {
        let calls = vec![bash_call(
            "cargo test",
            "failure text in a passing error-handling test",
            false,
        )];

        assert!(matches!(check_tests(&calls), BenchmarkVerification::Passed));
    }

    #[test]
    fn check_requires_parsed_test_invocation() {
        let calls = vec![bash_call("echo cargo test failed", "failed", true)];

        assert!(matches!(check_tests(&calls), BenchmarkVerification::NotRun));
    }

    #[test]
    fn check_detects_structured_test_invocations() {
        for command in [
            "python -m pytest tests",
            "npm run test:unit",
            "bash run-tests.sh",
        ] {
            let calls = vec![bash_call(command, "ok", false)];

            assert!(matches!(check_tests(&calls), BenchmarkVerification::Passed));
        }
    }

    #[test]
    fn verification_tool_call_uses_parsed_invocation() {
        assert!(is_verification_tool_call(&bash_call(
            "python verify.py",
            "ok",
            false
        )));
        assert!(is_verification_tool_call(&bash_call(
            "cargo check",
            "ok",
            false
        )));
        assert!(!is_verification_tool_call(&bash_call(
            "echo verify.py",
            "ok",
            false
        )));
    }
}
