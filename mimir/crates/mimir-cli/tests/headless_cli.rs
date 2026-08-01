use std::io::Write;
use std::process::{Command, Output, Stdio};

const USAGE: &str = "\
Usage:
  mimir [--approve|--no-approve]
  mimir --version
  mimir run [--approve|--no-approve] [--mode build|plan] [--output text|json|jsonl] [--trace-dir <path>] [--run-timeout-seconds <positive>] [PROMPT|-]
  mimir acp [--approve|--no-approve]
  mimir contract dump --mode build|plan [--submode chat|investigate|brainstorm|run-verify|code] --provider <provider> [--interactive|--headless] --format json|markdown

`--approve` and `--no-approve` override project trust only. ACP tool permissions
remain client-directed.
";

fn run_mimir(args: &[&str], stdin: Option<&str>) -> Output {
    let sandbox = tempfile::tempdir().expect("test sandbox should be created");
    let agent_dir = sandbox.path().join("agent");
    let models_cache = sandbox.path().join("models.dev.json");
    let mut command = Command::new(env!("CARGO_BIN_EXE_mimir"));
    command
        .args(args)
        .current_dir(sandbox.path())
        .env_clear()
        .env("HOME", sandbox.path())
        .env("MIMIR_CODING_AGENT_DIR", &agent_dir)
        .env("MIMIR_MODELS_PATH", &models_cache)
        .env("MIMIR_DISABLE_MODELS_FETCH", "1")
        .env("MIMIR_HYPERLINKS", "0")
        .env("NO_COLOR", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if stdin.is_some() {
        command.stdin(Stdio::piped());
    }
    let mut child = command.spawn().expect("mimir should start");
    if let Some(stdin) = stdin {
        child
            .stdin
            .take()
            .expect("stdin should be piped")
            .write_all(stdin.as_bytes())
            .expect("stdin should be writable");
    }
    child.wait_with_output().expect("mimir should exit")
}

#[test]
fn help_contract_exits_zero_with_exact_usage() {
    let output = run_mimir(&["--help"], None);

    assert_eq!(output.status.code(), Some(0));
    assert_eq!(
        String::from_utf8(output.stdout).expect("UTF-8 stdout"),
        USAGE
    );
    assert!(output.stderr.is_empty());
}

#[test]
fn parse_error_exits_one_with_exact_diagnostic_and_usage() {
    let output = run_mimir(&["unknown-command"], None);
    let stderr = String::from_utf8(output.stderr).expect("UTF-8 stderr");

    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    assert_eq!(
        stderr,
        format!("Error: unknown command: unknown-command\n\n{USAGE}\n")
    );
}

#[test]
fn empty_stdin_startup_failure_exits_one_without_stdout() {
    let output = run_mimir(&["run", "-"], Some(""));
    let stderr = String::from_utf8(output.stderr).expect("UTF-8 stderr");

    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    assert_eq!(stderr, "Error: prompt must not be empty\n");
}
