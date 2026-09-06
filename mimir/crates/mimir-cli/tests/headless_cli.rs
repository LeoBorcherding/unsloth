use std::{
    fs,
    io::Write,
    path::Path,
    process::{Command, Output, Stdio},
};

const USAGE: &str = "\
Usage:
  mimir [--approve|--no-approve]
  mimir --version
  mimir run [--approve|--no-approve] [--mode build|plan] [--output text|json|jsonl] [--trace-dir <path>] [--run-timeout-seconds <positive>] [PROMPT|-]
  mimir acp [--approve|--no-approve]
  mimir plugin install <directory>
  mimir plugin-state purge --scope project|global <plugin-id>
  mimir contract dump --mode build|plan [--submode chat|investigate|brainstorm|run-verify|code] --provider <provider> [--interactive|--headless] --format json|markdown

`--approve` and `--no-approve` override project trust only.
";

fn run_mimir(args: &[&str], stdin: Option<&str>) -> Output {
    run_mimir_with_setup(args, stdin, |_, _| {})
}

fn run_mimir_with_setup(
    args: &[&str],
    stdin: Option<&str>,
    setup: impl FnOnce(&Path, &Path),
) -> Output {
    let sandbox = tempfile::tempdir().expect("test sandbox should be created");
    let sandbox_root = sandbox
        .path()
        .canonicalize()
        .expect("canonicalize test sandbox");
    let agent_dir = sandbox_root.join("agent");
    let models_cache = sandbox_root.join("models.dev.catalog.json");
    setup(&sandbox_root, &agent_dir);
    let mut command = Command::new(env!("CARGO_BIN_EXE_mimir"));
    command
        .args(args)
        .current_dir(&sandbox_root)
        .env_clear()
        .env("HOME", &sandbox_root)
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

#[test]
fn headless_surfaces_every_attributed_plugin_diagnostic() {
    let output = run_mimir_with_setup(
        &["run", "--run-timeout-seconds", "1", "test diagnostics"],
        None,
        |_, agent_dir| {
            fs::create_dir_all(agent_dir).expect("create isolated agent directory");
            fs::write(
                agent_dir.join("settings.json"),
                r#"{"defaultProvider":"process-test","defaultModel":"offline","classifier":null}"#,
            )
            .expect("write isolated settings");
            fs::write(
                agent_dir.join("models.json"),
                serde_json::json!({
                    "providers": {"process-test": {
                        "name": "Process Test", "baseUrl": "http://127.0.0.1:1/v1",
                        "api": "openai-chat-completions", "auth": "none",
                        "models": {"offline": {
                            "name": "Offline", "limit": {"context": 128_000}, "input": ["text"]
                        }}
                    }}
                })
                .to_string(),
            )
            .expect("write isolated provider metadata");
            for id in ["com.example.first", "com.example.second"] {
                fs::create_dir_all(agent_dir.join("plugins").join(id))
                    .expect("create invalid plugin package");
            }
        },
    );

    let stderr = String::from_utf8(output.stderr).expect("UTF-8 stderr");
    assert!(stderr.contains("com.example.first"), "{stderr}");
    assert!(stderr.contains("com.example.second"), "{stderr}");
    assert!(stderr.contains("frontend=headless"), "{stderr}");
    assert!(stderr.contains("stage=manifest"), "{stderr}");
}
