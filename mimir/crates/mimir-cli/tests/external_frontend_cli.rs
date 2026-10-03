//! The only wire format here belongs to an independently packaged SDK consumer.
#![cfg(any(unix, windows))]
#[path = "support/process.rs"]
mod process;
#[path = "support/provider.rs"]
mod provider;

use process::{FrontendProcess, ProcessSandbox};
use provider::ProviderServer;
use serde_json::{Value, json};
#[cfg(unix)]
use std::path::PathBuf;
use std::{fs, path::Path};

fn agent_request(provider: &ProviderServer) -> provider::ProviderRequest {
    loop {
        let request = provider.request();
        if request.body["messages"][0]["content"]
            .as_str()
            .is_some_and(|text| text.contains("Mimir's mode router"))
        {
            request.text("MODE: [CODE]");
        } else {
            return request;
        }
    }
}

fn install(sandbox: &ProcessSandbox) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let fixture = root.join("target/sdk-verification/external-frontend");
    assert!(
        fixture.join("plugin.wasm").is_file(),
        "run python3 tools/quality/verify_sdk.py first; acceptance must use the extracted SDK consumer"
    );
    let result = sandbox.run(&["plugin", "install", fixture.to_str().unwrap()], None);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}

fn create(frontend: &mut FrontendProcess, id: u64, handle: &str, cwd: &Path) -> String {
    frontend.call(id, "create", json!({"handle":handle,"cwd":cwd,"configuration":{"provider":"process-test","model":"offline","reasoning":"high"}}))
        ["info"]["id"].as_str().unwrap().to_string()
}

fn guest(sandbox: &ProcessSandbox, id: &str, artifact: &str) {
    let path = sandbox.agent_dir().join("plugins").join(id);
    fs::create_dir_all(&path).unwrap();
    fs::write(
        path.join("mimir-plugin.toml"),
        format!(
            "manifest_version = 1\nid = \"{id}\"\nversion = \"0.1.0\"\nartifact = \"plugin.wasm\"\n"
        ),
    )
    .unwrap();
    fs::write(
        path.join("plugin.wasm"),
        mimir_test_support::guest(artifact),
    )
    .unwrap();
}

fn probe(frontend: &mut FrontendProcess, id: u64, action: &Value) -> Value {
    let result = frontend.call(
        id,
        "command",
        json!({"handle":"parent","name":"session-probe","tail":action.to_string()}),
    );
    serde_json::from_str(
        result["display"]
            .as_str()
            .expect("transient command display"),
    )
    .unwrap()
}

#[test]
fn installed_frontend_runs_native_tools_and_restores_authoritative_history() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    install(&sandbox);
    let mut frontend = FrontendProcess::spawn(&sandbox);
    let session = create(&mut frontend, 1, "one", sandbox.project());
    frontend.call(2, "view", json!({"handle":"one"}));
    let request = frontend.prompt(3, "one", "write evidence then answer", "start");
    agent_request(&provider).tool(
        "write-evidence",
        "write_file",
        &json!({"path":"evidence.txt","content":"real host tool\n"}),
    );
    let continuation = agent_request(&provider);
    assert_eq!(
        fs::read_to_string(sandbox.project().join("evidence.txt")).unwrap(),
        "real host tool\n"
    );
    continuation.text("same answer");
    assert!(frontend.completed(&request)["event"]["completed"]["error"].is_null());
    let second = frontend.prompt(4, "one", "answer again", "start");
    agent_request(&provider).text("same answer");
    frontend.completed(&second);
    let snapshot = frontend.call(5, "history", json!({"handle":"one"}));
    assert_eq!(
        snapshot["entries"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|message| message.to_string().contains("same answer"))
            .count(),
        2
    );
    let listed = frontend.call(6, "list", json!({"cwd":sandbox.project()}));
    assert!(
        listed["sessions"]
            .as_array()
            .unwrap()
            .iter()
            .any(|info| info["id"] == session)
    );
    frontend.finish();
    let mut reopened = FrontendProcess::spawn(&sandbox);
    reopened.call(1, "open", json!({"handle":"one","session":session}));
    let restored = reopened.call(2, "history", json!({"handle":"one"}));
    assert_eq!(restored["entries"], snapshot["entries"]);
    assert_eq!(
        restored["cut"], snapshot["cut"],
        "reopening reads the same saved cut"
    );
    provider.assert_no_request();
    reopened.finish();
}

#[test]
fn a_second_process_opens_a_conversation_only_after_its_owner_closes_it() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    install(&sandbox);
    let mut owner = FrontendProcess::spawn(&sandbox);
    let session = create(&mut owner, 1, "one", sandbox.project());
    owner.call(2, "view", json!({"handle":"one"}));
    let request = owner.prompt(3, "one", "remember this", "start");
    agent_request(&provider).text("remembered");
    owner.completed(&request);

    let mut second = FrontendProcess::spawn(&sandbox);
    second.send(1, "open", json!({"handle":"one","session":session}));
    let refused = second.response(1);
    assert!(
        refused["error"]
            .as_str()
            .is_some_and(|error| error.contains("another Mimir process")),
        "{refused}"
    );
    let catalog = second.call(2, "catalog", json!({"cwd":sandbox.project()}));
    assert!(
        catalog
            .as_array()
            .unwrap()
            .iter()
            .any(|provider| provider["id"] == "process-test"),
        "{catalog}"
    );
    assert_eq!(owner.call(4, "close", json!({"handle":"one"})), "closed");
    second.call(3, "open", json!({"handle":"one","session":session}));
    let history = second.call(4, "history", json!({"handle":"one"}));
    assert!(history["entries"].to_string().contains("remembered"));
    second.call(5, "view", json!({"handle":"one"}));
    let repeated = second.call(6, "prompt", json!({"handle":"one","input":{"text":"once","images":[],"skills":[]},"delivery":"start","key":"client-1"}));
    agent_request(&provider).text("ran once");
    second.completed(repeated.as_str().unwrap());
    let again = second.call(7, "prompt", json!({"handle":"one","input":{"text":"once","images":[],"skills":[]},"delivery":"start","key":"client-1"}));
    assert_eq!(
        again, repeated,
        "a repeated submission key never runs again"
    );
    let state = second.call(8, "state", json!({"handle":"one"}));
    assert_eq!(
        state["requests"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|request| request["submission_key"] == "client-1")
            .count(),
        1
    );
    provider.assert_no_request();
    owner.finish();
    second.finish();
}

#[test]
fn exact_cancellation_preserves_queued_and_cross_session_work() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    install(&sandbox);
    let mut frontend = FrontendProcess::spawn(&sandbox);
    let first = create(&mut frontend, 1, "one", sandbox.project());
    let second = create(&mut frontend, 2, "two", sandbox.project());
    assert_ne!(first, second);
    frontend.call(3, "view", json!({"handle":"one"}));
    frontend.call(4, "view", json!({"handle":"two"}));
    let active = frontend.prompt(5, "one", "held first", "start");
    let held = agent_request(&provider);
    frontend.send(6, "prompt", json!({"handle":"one","input":{"text":"must reject busy","images":[],"skills":[]},"delivery":"start"}));
    assert!(
        frontend.response(6)["error"]
            .as_str()
            .unwrap()
            .contains("active")
    );
    let queued = frontend.prompt(7, "one", "queued successor", "follow_up");
    let other = frontend.prompt(8, "two", "independent session", "start");
    let held_other = agent_request(&provider);
    assert_eq!(
        frontend.call(9, "cancel", json!({"handle":"two","request":active})),
        false
    );
    assert_eq!(
        frontend.call(10, "cancel", json!({"handle":"one","request":active})),
        true
    );
    frontend.completed(&active);
    held.text("cancelled transport cannot append this answer");
    agent_request(&provider).text("queued successor completed");
    held_other.text("other session completed");
    frontend.completed(&queued);
    frontend.completed(&other);
    let one = frontend.call(11, "history", json!({"handle":"one"}));
    let two = frontend.call(12, "history", json!({"handle":"two"}));
    assert!(
        one["entries"]
            .to_string()
            .contains("queued successor completed")
    );
    assert!(
        !one["entries"]
            .to_string()
            .contains("other session completed")
    );
    assert!(
        !one["entries"]
            .to_string()
            .contains("cancelled transport cannot append")
    );
    assert!(
        two["entries"]
            .to_string()
            .contains("other session completed")
    );
    frontend.finish();
}

#[test]
fn sdk_commands_control_shared_sessions_and_native_tools_without_model_admission() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    install(&sandbox);
    guest(&sandbox, "dev.mimir.session-probe", "session_control");
    let child_cwd = sandbox.project().join("child");
    fs::create_dir(&child_cwd).unwrap();
    let mut frontend = FrontendProcess::spawn(&sandbox);
    create(&mut frontend, 1, "parent", sandbox.project());
    let child = probe(
        &mut frontend,
        2,
        &json!({"action":"create","name":"work","cwd":child_cwd,"configuration":{"provider":"process-test","model":"offline"}}),
    );
    let child_id = child["info"]["id"].as_str().unwrap();
    let second = probe(
        &mut frontend,
        3,
        &json!({"action":"open","name":"second","id":child_id}),
    );
    assert_eq!(second["info"]["id"], child_id);
    fs::write(
        sandbox.project().join("invocation.txt"),
        "parent conversation",
    )
    .unwrap();
    fs::write(child_cwd.join("invocation.txt"), "owned conversation").unwrap();
    for (id, name, expected) in [
        (4, Value::Null, "parent conversation"),
        (5, json!("work"), "owned conversation"),
    ] {
        let result = probe(
            &mut frontend,
            id,
            &json!({"action":"tools","name":name,"tool":"read_file","input":{"paths":["invocation.txt"]}}),
        );
        assert_eq!(result["is_error"], false);
        assert!(result["content"].as_str().unwrap().contains(expected));
    }
    provider.assert_no_request();
    let active = probe(
        &mut frontend,
        6,
        &json!({"action":"prompt","name":"work","input":{"text":"held SDK prompt","images":[],"skills":[]},"delivery":"start","wait":false}),
    );
    let held = agent_request(&provider);
    let written = probe(
        &mut frontend,
        7,
        &json!({"action":"tools","name":"work","tool":"write_file","input":{"path":"during.txt","content":"during held model"}}),
    );
    assert_eq!(written["is_error"], false);
    assert_eq!(
        fs::read_to_string(child_cwd.join("during.txt")).unwrap(),
        "during held model"
    );
    frontend.call(8, "open", json!({"handle":"child","session":child_id}));
    frontend.call(9, "view", json!({"handle":"child"}));
    probe(&mut frontend, 10, &json!({"action":"drop","name":"work"}));
    probe(&mut frontend, 11, &json!({"action":"drop","name":"second"}));
    held.text("frontend still owns the session");
    frontend.completed(active["accepted"].as_str().unwrap());
    let snapshot = frontend.call(12, "history", json!({"handle":"child"}));
    assert!(
        snapshot["entries"]
            .to_string()
            .contains("frontend still owns the session")
    );
    let parent = frontend.call(13, "history", json!({"handle":"parent"}));
    // The explicitly invoked parent read_file owns a durable tool round. Only
    // that round belongs here: command Display responses are not messages.
    let entries = parent["entries"].as_array().unwrap();
    assert_eq!(
        entries.len(),
        2,
        "Display must not add transcript entries: {parent}"
    );
    let blocks = entries[0]["item"]["message"]["assistant"]["content"]["blocks"]
        .as_array()
        .unwrap();
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0]["tool_call"]["name"], "read_file");
    let result = &entries[1]["item"]["message"]["tool_result"];
    assert_eq!(result["tool_name"], "read_file");
    assert_eq!(result["is_error"], false);
    let state = frontend.call(14, "state", json!({"handle":"parent"}));
    assert!(state["requests"].as_array().unwrap().is_empty());
    frontend.finish();
}

#[test]
fn missing_frontend_wrong_lifetime_and_unknown_route_fail_without_provider() {
    let sandbox = ProcessSandbox::empty();
    let missing = sandbox.run(&["plugin", "run", "missing.plugin"], Some(""));
    assert!(!missing.status.success());
    assert!(missing.stdout.is_empty());
    guest(&sandbox, "example.no-frontend", "tool_catalog");
    let wrong = sandbox.run(&["plugin", "run", "example.no-frontend"], Some(""));
    assert!(!wrong.status.success());
    assert!(String::from_utf8_lossy(&wrong.stderr).contains("runtime-lifetime"));
    let path = sandbox
        .agent_dir()
        .join("plugins/example.no-frontend/mimir-plugin.toml");
    fs::write(
        &path,
        format!(
            "{}\nlifetime = \"runtime\"\n",
            fs::read_to_string(&path).unwrap()
        ),
    )
    .unwrap();
    let no_export = sandbox.run(&["plugin", "run", "example.no-frontend"], Some(""));
    assert!(!no_export.status.success());
    assert!(String::from_utf8_lossy(&no_export.stderr).contains("no mimir:frontend"));
    assert!(no_export.stdout.is_empty());
}

#[cfg(unix)]
#[test]
fn eof_and_interrupt_await_native_process_cleanup() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    install(&sandbox);
    for interrupt in [false, true] {
        let mut frontend = FrontendProcess::spawn(&sandbox);
        create(&mut frontend, 1, "one", sandbox.project());
        frontend.call(2, "view", json!({"handle":"one"}));
        frontend.prompt(3, "one", "hold a native process", "start");
        let pid_path: PathBuf =
            sandbox
                .project()
                .join(if interrupt { "signal.pid" } else { "eof.pid" });
        agent_request(&provider).tool("held-shell", "shell", &json!({"command":format!("echo $$ > '{}'; exec sleep 60", pid_path.display()),"timeout_seconds":120,"yield_time_ms":1000}));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while !pid_path.is_file() {
            assert!(
                std::time::Instant::now() < deadline,
                "native process did not publish PID"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let pid = fs::read_to_string(&pid_path)
            .unwrap()
            .trim()
            .parse::<i32>()
            .unwrap();
        if interrupt {
            frontend.interrupt();
        }
        frontend.finish();
        assert!(
            nix::sys::signal::kill(nix::unistd::Pid::from_raw(pid), None).is_err(),
            "frontend returned before process {pid} exited"
        );
    }
}

#[test]
fn malformed_input_and_traps_end_the_frontend_without_restart_or_stdout_diagnostics() {
    let sandbox = ProcessSandbox::empty();
    install(&sandbox);
    for input in ["not-json\n", "{\"id\":1,\"op\":\"trap\"}\n"] {
        let output = sandbox.run(&["plugin", "run", "example.external-frontend"], Some(input));
        assert!(!output.status.success());
        assert!(
            output.stdout.is_empty(),
            "diagnostics must not become protocol output"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !stderr.contains("restarted"),
            "consumed input cannot be replayed: {stderr}"
        );
    }
}

#[cfg(unix)]
#[test]
fn broken_output_and_backpressure_do_not_prevent_shutdown() {
    use std::io::{BufRead, Write};
    use std::process::Stdio;
    use std::time::{Duration, Instant};
    let sandbox = ProcessSandbox::empty();
    install(&sandbox);
    for broken in [true, false] {
        let mut child = sandbox
            .command()
            .args(["plugin", "run", "example.external-frontend"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        writeln!(
            stdin,
            "{}",
            json!({"id":1,"op":"create","handle":"one","cwd":sandbox.project(),"configuration":{}})
        )
        .unwrap();
        let mut reader = std::io::BufReader::new(child.stdout.take().unwrap());
        let mut created = String::new();
        reader.read_line(&mut created).unwrap();
        assert!(
            serde_json::from_str::<Value>(&created)
                .unwrap()
                .get("result")
                .is_some()
        );
        let stdout = reader.into_inner();
        if broken {
            drop(stdout);
        } else {
            child.stdout = Some(stdout);
        }
        // Each catalog is ~1KiB: much more output than the unread native pipe
        // can retain, but the entire input fits one read. No model work needed.
        let mut frames = Vec::new();
        for id in 2..102 {
            serde_json::to_writer(
                &mut frames,
                &json!({"id":id,"op":"commands","handle":"one"}),
            )
            .unwrap();
            frames.push(b'\n');
        }
        stdin.write_all(&frames).unwrap();
        if !broken {
            std::thread::sleep(Duration::from_millis(100));
            nix::sys::signal::kill(
                nix::unistd::Pid::from_raw(child.id().try_into().unwrap()),
                nix::sys::signal::Signal::SIGINT,
            )
            .unwrap();
        }
        drop(stdin);
        let deadline = Instant::now() + Duration::from_secs(30);
        while child.try_wait().unwrap().is_none() {
            if Instant::now() >= deadline {
                child.kill().unwrap();
                child.wait().unwrap();
                panic!("frontend did not recover with blocked output");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let output = child.wait_with_output().unwrap();
        if broken {
            assert!(!output.status.success());
        } else {
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        assert!(!String::from_utf8_lossy(&output.stderr).contains("restarted"));
    }
}
