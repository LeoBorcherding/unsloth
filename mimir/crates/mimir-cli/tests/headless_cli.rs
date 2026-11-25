use std::{
    fs,
    path::Path,
    process::{Command, Output, Stdio},
};

#[path = "support/process.rs"]
mod process;

use process::ProcessSandbox;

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
        mimir_test_support::guest("tool_catalog"),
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
    let list_json = || {
        let output = run(&["plugin", "list", "--json"]);
        assert!(output.status.success());
        serde_json::from_slice::<serde_json::Value>(&output.stdout).unwrap()
    };
    let catalog = list_json();
    assert_eq!(catalog["diagnostics"], serde_json::json!([]));
    assert_eq!(
        catalog["packages"],
        serde_json::json!([{
            "id": "dev.example.cli", "version": "1.0.0", "lifetime": "session",
            "enabled_frontends": ["tui", "headless"], "compatible": true,
        }])
    );
    fs::write(
        agent.join("settings.json"),
        r#"{"plugins":{"dev.example.cli":{"enabled":false}}}"#,
    )
    .unwrap();
    assert_eq!(
        list_json()["packages"][0]["enabled_frontends"],
        serde_json::json!([])
    );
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
  mimir [--approve|--no-approve] [-c|--continue | -r|--resume [ID|SEARCH]]
  mimir --version
  mimir run [--approve|--no-approve] [--mode build|plan] [--output text|json|jsonl] [--trace-dir <path>] [--run-timeout-seconds <positive>] [PROMPT|-]
  mimir plugin new <directory> [--sdk <path>]
  mimir plugin dev <directory> [--locked]
  mimir plugin install <directory|https://…tgz|npm:name[@exact]> [--sha256 <digest>]
  mimir plugin check <directory>
  mimir plugin list [--json]
  mimir plugin remove <plugin-id>
  mimir plugin run <plugin-id>
  mimir plugin logs [-f] <plugin-id>
  mimir plugin-state purge --scope project|global <plugin-id>

`--approve` and `--no-approve` override project trust only.
`--continue` reopens the newest session saved in this folder. `--resume` reopens a
session by ID from any folder, or opens the session picker searching for SEARCH.
";

fn run_mimir(args: &[&str], stdin: Option<&str>) -> Output {
    run_mimir_with_setup(args, stdin, |_, _| {})
}

fn run_mimir_with_setup(
    args: &[&str],
    stdin: Option<&str>,
    setup: impl FnOnce(&Path, &Path),
) -> Output {
    let sandbox = ProcessSandbox::empty();
    setup(sandbox.project(), sandbox.agent_dir());
    sandbox.run(args, stdin)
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
                r#"{"defaultProvider":"process-test","defaultModel":"offline"}"#,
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
    assert!(stderr.contains(" · manifest: "), "{stderr}");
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
        r#"{"defaultProvider":"process-test","defaultModel":"offline"}"#,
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
        mimir_test_support::guest("sdk_lifecycle"),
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
    let sandbox = ProcessSandbox::empty();
    let root = sandbox.project();
    let agent_dir = sandbox.agent_dir();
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
        mimir_test_support::guest("session_control"),
    )
    .unwrap();

    let output = sandbox.run(
        &[
            "run",
            "--output",
            "jsonl",
            "/session-probe {\"action\":\"tools\",\"name\":null,\"tool\":\"read_file\",\"input\":{\"paths\":[\"note.txt\"]}}",
        ],
        None,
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
    process::assert_durable_session_invariants(&sandbox);
}

#[test]
fn plugin_notices_and_status_reach_the_current_session() {
    let sandbox = ProcessSandbox::empty();
    let agent_dir = sandbox.agent_dir();
    let package = agent_dir.join("plugins/example.probe");
    fs::create_dir_all(&package).unwrap();
    fs::write(
        agent_dir.join("settings.json"),
        r#"{"defaultProvider":"offline","defaultModel":"offline"}"#,
    )
    .unwrap();
    fs::write(agent_dir.join("models.json"), serde_json::json!({"providers":{"offline":{
        "name":"Offline", "baseUrl":"http://127.0.0.1:1/v1", "api":"openai-chat-completions", "auth":"none",
        "models":{"offline":{"name":"Offline", "input":["text"],"limit":{"context":8192}}}
    }}}).to_string()).unwrap();
    fs::write(package.join("mimir-plugin.toml"), "manifest_version = 1\nid = \"example.probe\"\nversion = \"0.0.0\"\nartifact = \"plugin.wasm\"\nlifetime = \"runtime\"\n").unwrap();
    fs::write(
        package.join("plugin.wasm"),
        mimir_test_support::guest("session_control"),
    )
    .unwrap();
    let probe = |action: serde_json::Value| {
        let output = sandbox.run(
            &[
                "run",
                "--output",
                "jsonl",
                &format!("/session-probe {action}"),
            ],
            None,
        );
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        (output.status.success(), stdout, stderr)
    };
    let notice = |title: String| {
        serde_json::json!({"action": "notify", "name": null, "notice": {
            "key": "task-7", "title": title, "body": "Review passed.", "wake": false
        }})
    };

    let (success, stdout, stderr) = probe(notice("Task 7 review finished".into()));
    assert!(success, "{stderr}");
    assert!(
        stdout.contains(r#"{\"notified\":true}"#),
        "stdout={stdout}\nstderr={stderr}"
    );

    let (_, stdout, stderr) = probe(notice("t".repeat(121)));
    assert!(
        format!("{stdout}{stderr}").contains("invalid: notice title must be 1–120 characters"),
        "stdout={stdout}\nstderr={stderr}"
    );

    let (success, stdout, stderr) = probe(serde_json::json!({"action": "status", "name": null}));
    assert!(success, "{stderr}");
    let display = stdout
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .find(|record| record["outcome"] == "display")
        .unwrap_or_else(|| panic!("stdout={stdout}\nstderr={stderr}"));
    let status: serde_json::Value =
        serde_json::from_str(display["message"].as_str().unwrap()).unwrap();
    assert!(status.get("requests").is_some(), "{status:#}");
    assert!(status.get("messages").is_none(), "{status:#}");
    // The offline model has no reasoning control, so it reports no level.
    assert!(status["configuration"]["reasoning"].is_null(), "{status:#}");
}

#[test]
fn typed_sdk_tool_is_published_and_callable() {
    let sandbox = ProcessSandbox::empty();
    let agent_dir = sandbox.agent_dir();
    fs::create_dir_all(agent_dir).unwrap();
    fs::write(
        agent_dir.join("settings.json"),
        r#"{"defaultProvider":"offline","defaultModel":"offline"}"#,
    )
    .unwrap();
    fs::write(agent_dir.join("models.json"), serde_json::json!({"providers":{"offline":{
        "name":"Offline", "baseUrl":"http://127.0.0.1:1/v1", "api":"openai-chat-completions", "auth":"none",
        "models":{"offline":{"name":"Offline", "input":["text"],"limit":{"context":8192}}}
    }}}).to_string()).unwrap();
    for (id, guest, lifetime) in [
        ("example.probe", "session_control", "runtime"),
        ("example.hello", "hello_tool", "session"),
    ] {
        let package = agent_dir.join("plugins").join(id);
        fs::create_dir_all(&package).unwrap();
        fs::write(package.join("mimir-plugin.toml"), format!("manifest_version = 1\nid = \"{id}\"\nversion = \"0.0.0\"\nartifact = \"plugin.wasm\"\nlifetime = \"{lifetime}\"\n")).unwrap();
        fs::write(
            package.join("plugin.wasm"),
            mimir_test_support::guest(guest),
        )
        .unwrap();
    }

    let invoke = |input: serde_json::Value| {
        let command = format!(
            "/session-probe {}",
            serde_json::json!({"action":"tools", "name":null, "tool":"greet", "input":input})
        );
        let output = sandbox.run(&["run", "--output", "jsonl", &command], None);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stderr}");
        let display = stdout
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .find(|record| record["outcome"] == "display")
            .unwrap_or_else(|| panic!("stdout={stdout}\nstderr={stderr}"));
        serde_json::from_str::<serde_json::Value>(display["message"].as_str().unwrap()).unwrap()
    };
    let plain = invoke(serde_json::json!({"name":"Ada"}));
    assert_eq!(plain["content"], "Hello, Ada!");
    assert_eq!(plain["is_error"], false);
    assert_eq!(plain["retry_policy"], "retryable");

    let rich = invoke(serde_json::json!({"name":"Ada", "rich":true}));
    assert_eq!(rich["content"], "Hello, Ada!");
    assert_eq!(rich["is_error"], false);
    assert_eq!(
        rich["model_content"][0]["text"]["text"],
        "Model greeting for Ada"
    );
    assert_eq!(
        rich["display_content"],
        serde_json::json!([{"text":"Display greeting"}])
    );
    let metadata = &rich["metadata"];
    let root = usize::try_from(metadata["root"].as_u64().unwrap()).unwrap();
    let recipient = metadata["nodes"][root]["object"]
        .as_array()
        .unwrap()
        .iter()
        .find(|field| field["key"] == "recipient")
        .unwrap();
    let value = usize::try_from(recipient["value"].as_u64().unwrap()).unwrap();
    assert_eq!(metadata["nodes"][value]["string_value"], "Ada");
    assert_eq!(rich["presentation"]["title"], "Rich greeting");
    assert_eq!(rich["presentation"]["display_kind"], "answer");
    assert_eq!(rich["presentation"]["summary"], "A typed result");
    assert_eq!(rich["presentation"]["preview"], "compact");
    assert_eq!(rich["retry_policy"], "contract_rejected");
    assert_eq!(rich["model_guidance"], "Do not repeat the greeting");

    let failed = invoke(serde_json::json!({"name":""}));
    assert_eq!(failed["content"], "name must not be empty");
    assert_eq!(failed["is_error"], true);
    assert_eq!(failed["retry_policy"], "retryable");

    let invalid = invoke(serde_json::json!({"name":42}));
    assert_eq!(invalid["is_error"], true);
    assert_eq!(invalid["retry_policy"], "contract_rejected");
    assert!(
        invalid["content"]
            .as_str()
            .unwrap()
            .contains("Tool input does not match its schema:")
    );
}

mod durable_session_regressions {
    use super::*;

    fn records(invocations: &[&str]) -> Vec<serde_json::Value> {
        let mut records = vec![serde_json::json!({"type": "session"})];
        for (index, invocation) in invocations.iter().enumerate() {
            let id = format!("call-{index}");
            records.push(serde_json::json!({"type": "message", "payload": {
                "role": "assistant", "content": [{"type": "toolCall", "id": id, "name": "shell"}]
            }}));
            records.push(serde_json::json!({"type": "message", "payload": {
                "role": "toolResult", "toolCallId": id, "toolName": "shell", "invocation_id": invocation
            }}));
        }
        records
    }

    fn validate(records: &[serde_json::Value]) {
        let durable = records
            .iter()
            .map(serde_json::Value::to_string)
            .collect::<Vec<_>>()
            .join("\n");
        process::assert_durable_session_file(Path::new("regression.jsonl"), &durable);
    }

    #[test]
    fn repeated_tool_names_and_shared_fork_history_are_valid() {
        let records = records(&["invocation-one", "invocation-two"]);
        validate(&records);
        validate(&records);
    }

    #[test]
    fn duplicate_calls_results_and_invocations_are_rejected() {
        let valid = records(&["invocation-one", "invocation-two"]);
        for duplicate_index in [1, 2] {
            let mut invalid = valid.clone();
            invalid.push(invalid[duplicate_index].clone());
            assert!(std::panic::catch_unwind(|| validate(&invalid)).is_err());
        }
        let invalid = records(&["same-invocation", "same-invocation"]);
        assert!(std::panic::catch_unwind(|| validate(&invalid)).is_err());
    }

    #[test]
    fn orphan_results_missing_results_and_malformed_records_are_rejected() {
        let valid = records(&["invocation-one"]);
        for missing_index in [1, 2] {
            let mut invalid = valid.clone();
            invalid.remove(missing_index);
            assert!(std::panic::catch_unwind(|| validate(&invalid)).is_err());
        }
        assert!(
            std::panic::catch_unwind(|| {
                process::assert_durable_session_file(Path::new("regression.jsonl"), "not json");
            })
            .is_err()
        );
    }
}
