//! Benchmark-mode verification policy.

use cersei_tools::tool_names;

use crate::ToolCallRecord;

#[derive(Debug)]
pub(crate) enum BenchmarkVerification {
    NotRun,
    Failed(String),
    Passed,
}

pub(crate) fn check_tests(tool_calls: &[ToolCallRecord]) -> BenchmarkVerification {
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
    command_segments(command).any(segment_runs_tests)
}

fn bash_command_performs_verification(command: &str) -> bool {
    command_segments(command).any(segment_performs_verification)
}

pub(crate) fn is_verification_tool_call(tool_call: &ToolCallRecord) -> bool {
    BashRun::from_tool_call(tool_call)
        .is_some_and(|run| bash_command_performs_verification(run.command))
}

fn command_segments(command: &str) -> impl Iterator<Item = &str> {
    command
        .split([';', '\n'])
        .flat_map(|segment| segment.split("&&"))
        .flat_map(|segment| segment.split("||"))
        .map(str::trim)
        .filter(|segment| !segment.is_empty())
}

fn segment_runs_tests(segment: &str) -> bool {
    let words = shell_words(segment);
    if matches!(
        words.as_slice(),
        ["cargo", "test", ..]
            | ["cargo", "nextest", ..]
            | ["pytest", ..]
            | ["python" | "python3", "-m", "pytest", ..]
            | ["uv", "run", "pytest", ..]
            | ["uv", "run", "python" | "python3", "-m", "pytest", ..]
            | ["npm" | "pnpm" | "yarn", "test", ..]
    ) {
        return true;
    }
    match words.as_slice() {
        ["npm" | "pnpm" | "yarn", "run", command, ..] | ["bash" | "sh", command, ..] => {
            command.contains("test")
        }
        [command, ..] => command.ends_with("test") || command.ends_with("tests.sh"),
        [] => false,
    }
}

fn segment_performs_verification(segment: &str) -> bool {
    if segment_runs_tests(segment) {
        return true;
    }
    let words = shell_words(segment);
    if matches!(
        words.as_slice(),
        ["cargo", "check", ..] | ["cargo", "clippy", ..] | ["cargo", "fmt", ..]
    ) {
        return true;
    }
    match words.as_slice() {
        ["python" | "python3", command, ..]
        | ["uv", "run", "python" | "python3", command, ..]
        | ["bash" | "sh", command, ..] => command.contains("verify"),
        ["npm" | "pnpm" | "yarn", "run", command, ..] => {
            command.contains("verify") || command.contains("lint") || command.contains("check")
        }
        [command, ..] => command.contains("verify") || command.ends_with("lint"),
        [] => false,
    }
}

fn shell_words(segment: &str) -> Vec<&str> {
    segment
        .split_whitespace()
        .map(|word| word.trim_matches(|ch: char| matches!(ch, '"' | '\'' | '(' | ')')))
        .filter(|word| !word.is_empty())
        .collect()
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
            output_profile: cersei_tools::ToolOutputProfile::default(),
            presentation: cersei_tools::ToolPresentation::new(cersei_tools::ToolDisplayKind::Shell),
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
