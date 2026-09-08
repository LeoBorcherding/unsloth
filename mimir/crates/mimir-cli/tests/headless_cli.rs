use std::{
    fs,
    io::Write,
    path::Path,
    process::{Command, Output, Stdio},
};

#[test]
fn plugin_commands_work_without_provider_credentials() {
    for args in [
        vec!["plugin", "--help"],
        vec!["plugin", "install", "--help"],
        vec!["plugin", "check", "--help"],
    ] {
        let output = run_mimir(&args, None);
        assert!(output.status.success());
        assert_eq!(String::from_utf8(output.stdout).unwrap(), USAGE);
    }
    let output = run_mimir(&["plugin", "list"], None);
    assert!(output.status.success());
    assert!(
        String::from_utf8(output.stdout)
            .unwrap()
            .contains("No plugins installed")
    );
    let output = run_mimir(&["plugin", "check", "missing"], None);
    assert!(!output.status.success());
    assert!(
        !String::from_utf8(output.stderr)
            .unwrap()
            .contains("API key")
    );
    let output = run_mimir(&["plugin", "remove", "../escape"], None);
    assert!(!output.status.success());
    assert!(
        String::from_utf8(output.stderr)
            .unwrap()
            .contains("invalid plugin ID")
    );
}

#[test]
fn plugin_check_install_list_remove_round_trip() {
    let sandbox = tempfile::tempdir().unwrap();
    let agent = sandbox.path().join("agent");
    let source = sandbox.path().join("source");
    fs::create_dir_all(&source).unwrap();
    fs::write(source.join("mimir-plugin.toml"), "manifest_version = 1\nid = \"dev.example.cli\"\nversion = \"1.0.0\"\nartifact = \"plugin.wasm\"\n").unwrap();
    fs::write(
        source.join("plugin.wasm"),
        include_bytes!("../../mimir-plugin/src/tool_catalog_guest.wasm"),
    )
    .unwrap();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_mimir"))
            .args(args)
            .env_clear()
            .env("HOME", sandbox.path())
            .env("MIMIR_CODING_AGENT_DIR", &agent)
            .env("MIMIR_DISABLE_MODELS_FETCH", "1")
            .output()
            .unwrap()
    };
    let source = source.to_str().unwrap();
    let checked = run(&["plugin", "check", source]);
    assert!(
        checked.status.success(),
        "{}",
        String::from_utf8_lossy(&checked.stderr)
    );
    assert!(String::from_utf8_lossy(&checked.stdout).contains("Imported contracts:"));
    assert!(!agent.join("plugins/dev.example.cli").exists());
    for _ in 0..2 {
        let installed = run(&["plugin", "install", source]);
        assert!(
            installed.status.success(),
            "{}",
            String::from_utf8_lossy(&installed.stderr)
        );
    }
    let listed = run(&["plugin", "list"]);
    assert!(listed.status.success());
    assert!(String::from_utf8_lossy(&listed.stdout).contains("dev.example.cli 1.0.0 [compatible]"));
    fs::create_dir_all(agent.join("plugin-state")).unwrap();
    fs::write(agent.join("plugin-state/keep"), "state").unwrap();
    fs::write(agent.join("settings.json"), "{}").unwrap();
    let removed = run(&["plugin", "remove", "dev.example.cli"]);
    assert!(
        removed.status.success(),
        "{}",
        String::from_utf8_lossy(&removed.stderr)
    );
    assert!(!agent.join("plugins/dev.example.cli").exists());
    assert_eq!(
        fs::read_to_string(agent.join("plugin-state/keep")).unwrap(),
        "state"
    );
    assert_eq!(
        fs::read_to_string(agent.join("settings.json")).unwrap(),
        "{}"
    );
}

const USAGE: &str = "\
Usage:
  mimir [--approve|--no-approve]
  mimir --version
  mimir run [--approve|--no-approve] [--mode build|plan] [--output text|json|jsonl] [--trace-dir <path>] [--run-timeout-seconds <positive>] [PROMPT|-]
  mimir acp [--approve|--no-approve]
  mimir plugin install <directory|https://…tgz|npm:name[@exact]> [--sha256 <digest>]
  mimir plugin check <directory>
  mimir plugin list
  mimir plugin remove <plugin-id>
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

#[cfg(unix)]
#[test]
fn ctrl_c_stops_runtime_services_without_repolling_the_interrupt() {
    use std::io::{BufRead, BufReader};
    use std::time::{Duration, Instant};

    let sandbox = tempfile::tempdir().unwrap();
    let root = sandbox.path().canonicalize().unwrap();
    let agent_dir = root.join("agent");
    let package = agent_dir.join("plugins/dev.mimir.services");
    fs::create_dir_all(&package).unwrap();
    fs::write(
        agent_dir.join("settings.json"),
        r#"{"defaultProvider":"process-test","defaultModel":"offline","classifier":null}"#,
    )
    .unwrap();
    fs::write(
        agent_dir.join("models.json"),
        serde_json::json!({"providers": {"process-test": {
            "name": "Process Test", "baseUrl": "http://127.0.0.1:1/v1",
            "api": "openai-chat-completions", "auth": "none",
            "models": {"offline": {
                "name": "Offline", "limit": {"context": 128_000}, "input": ["text"]
            }}
        }}})
        .to_string(),
    )
    .unwrap();
    fs::write(
        package.join("mimir-plugin.toml"),
        "manifest_version = 1\nid = \"dev.mimir.services\"\nversion = \"0.0.0\"\nartifact = \"plugin.wasm\"\nlifetime = \"runtime\"\n",
    )
    .unwrap();
    fs::write(
        package.join("plugin.wasm"),
        include_bytes!("../../mimir-plugin/src/sdk_lifecycle_guest.wasm"),
    )
    .unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_mimir"))
        .args(["run", "--output", "jsonl"])
        .arg("/dev.mimir.services:start pending")
        .current_dir(&root)
        .env_clear()
        .env("HOME", &root)
        .env("MIMIR_CODING_AGENT_DIR", &agent_dir)
        .env("MIMIR_MODELS_PATH", root.join("models.dev.catalog.json"))
        .env("MIMIR_DISABLE_MODELS_FETCH", "1")
        .env("NO_COLOR", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let stdout = child.stdout.take().unwrap();
    let (ready, output) = std::sync::mpsc::channel();
    let reader = std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            let line = line.unwrap();
            if serde_json::from_str::<serde_json::Value>(&line)
                .is_ok_and(|record| record["outcome"] == "display")
            {
                ready.send(()).unwrap();
            }
        }
    });
    if let Err(error) = output.recv_timeout(Duration::from_secs(30)) {
        let _ = child.kill();
        let output = child.wait_with_output().unwrap();
        reader.join().unwrap();
        panic!(
            "service did not start: {error}; {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    assert!(
        Command::new("kill")
            .args(["-INT", &child.id().to_string()])
            .status()
            .unwrap()
            .success()
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    while child.try_wait().unwrap().is_none() {
        if Instant::now() >= deadline {
            child.kill().unwrap();
            let output = child.wait_with_output().unwrap();
            reader.join().unwrap();
            panic!(
                "SIGINT did not stop services: {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let output = child.wait_with_output().unwrap();
    reader.join().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn plugin_command_tool_events_do_not_require_model_completion() {
    let output = run_mimir_with_setup(
        &[
            "run",
            "--output",
            "jsonl",
            "/session-probe {\"action\":\"tools\",\"name\":null,\"tool\":\"read_file\",\"input\":{\"paths\":[\"note.txt\"]}}",
        ],
        None,
        |root, agent_dir| {
            let package = agent_dir.join("plugins/example.tools");
            fs::create_dir_all(&package).unwrap();
            fs::write(root.join("note.txt"), "native tool result").unwrap();
            fs::write(
                agent_dir.join("settings.json"),
                r#"{"defaultProvider":"offline","defaultModel":"offline"}"#,
            )
            .unwrap();
            fs::write(agent_dir.join("models.json"), serde_json::json!({"providers":{"offline":{
                "name":"Offline", "baseUrl":"http://127.0.0.1:1/v1", "api":"openai-chat-completions", "auth":"none",
                "models":{"offline":{"name":"Offline", "input":["text"],"limit":{"context":8192}}}
            }}}).to_string()).unwrap();
            fs::write(package.join("mimir-plugin.toml"), "manifest_version = 1\nid = \"example.tools\"\nversion = \"0.0.0\"\nartifact = \"plugin.wasm\"\nlifetime = \"runtime\"\n").unwrap();
            fs::write(
                package.join("plugin.wasm"),
                include_bytes!("../../mimir-plugin/src/session_control_guest.wasm"),
            )
            .unwrap();
        },
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let records = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .collect::<Vec<_>>();
    assert!(
        records
            .iter()
            .any(|record| record["event"] == "tool_end" && record["is_error"] == false),
        "records={records:#?}\nstderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        records.iter().any(|record| {
            record["outcome"] == "display"
                && record["message"]
                    .as_str()
                    .unwrap()
                    .contains("native tool result")
        }),
        "records={records:#?}\nstderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        records
            .iter()
            .all(|record| record["event"] != "run_start" && record["event"] != "run_finished")
    );
}
