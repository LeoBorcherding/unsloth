use std::{
    fs,
    io::{Read, Write},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use portable_pty::{CommandBuilder, PtySize, native_pty_system};
use serde_json::json;

const PROCESS_DEADLINE: Duration = Duration::from_secs(15);

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
fn tui_opens_a_fresh_session_and_settles_on_quit() {
    let sandbox = tempfile::tempdir().expect("create TUI sandbox");
    let sandbox_root = sandbox
        .path()
        .canonicalize()
        .expect("canonicalize TUI sandbox");
    let agent_dir = sandbox_root.join("agent");
    fs::create_dir_all(&agent_dir).expect("create isolated agent directory");
    fs::write(
        agent_dir.join("settings.json"),
        r#"{"defaultProvider":"process-test","defaultModel":"offline","classifier":null}"#,
    )
    .expect("write isolated settings");
    fs::write(
        agent_dir.join("models.json"),
        json!({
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

    install_invalid_plugin(&agent_dir, "com.example.first");
    install_invalid_plugin(&agent_dir, "com.example.second");

    let pair = native_pty_system()
        .openpty(PtySize {
            rows: 30,
            cols: 100,
            pixel_width: 0,
            pixel_height: 0,
        })
        .expect("open TUI pseudo-terminal");
    let mut command = CommandBuilder::new(env!("CARGO_BIN_EXE_mimir"));
    command.cwd(&sandbox_root);
    command.env("HOME", &sandbox_root);
    command.env("MIMIR_CODING_AGENT_DIR", &agent_dir);
    command.env(
        "MIMIR_MODELS_PATH",
        sandbox_root.join("models.dev.catalog.json"),
    );
    command.env("MIMIR_DISABLE_MODELS_FETCH", "1");
    command.env("MIMIR_HYPERLINKS", "0");
    command.env("MIMIR_MOUSE_CAPTURE", "0");
    command.env("NO_COLOR", "1");
    command.env("TERM", "xterm-256color");

    let mut child = pair
        .slave
        .spawn_command(command)
        .expect("launch TUI process");
    drop(pair.slave);
    let mut reader = pair
        .master
        .try_clone_reader()
        .expect("clone TUI output reader");
    let output_size = Arc::new(AtomicUsize::new(0));
    let task_output_size = Arc::clone(&output_size);
    let output_task = thread::spawn(move || {
        let mut output = Vec::new();
        let mut buffer = [0_u8; 8192];
        loop {
            match reader.read(&mut buffer) {
                Ok(0) | Err(_) => break,
                Ok(read) => {
                    output.extend_from_slice(&buffer[..read]);
                    task_output_size.store(output.len(), Ordering::Release);
                }
            }
        }
        output
    });
    let mut writer = pair.master.take_writer().expect("open TUI input writer");

    let run_result: Result<_, String> = (|| {
        wait_until(PROCESS_DEADLINE, || output_size.load(Ordering::Acquire) > 0)?;
        writer
            .write_all(b"\x03")
            .map_err(|error| format!("send first quit key: {error}"))?;
        writer
            .flush()
            .map_err(|error| format!("flush first quit key: {error}"))?;
        thread::sleep(Duration::from_millis(100));
        let _ = writer.write_all(b"\x03");
        let _ = writer.flush();

        let deadline = Instant::now() + PROCESS_DEADLINE;
        loop {
            if let Some(status) = child
                .try_wait()
                .map_err(|error| format!("poll TUI process: {error}"))?
            {
                return Ok(status);
            }
            if Instant::now() >= deadline {
                return Err("TUI did not exit after Ctrl-C".to_owned());
            }
            thread::sleep(Duration::from_millis(20));
        }
    })();
    if run_result.is_err() {
        let _ = child.kill();
        let _ = child.wait();
    }
    drop(writer);
    drop(pair.master);
    let output_bytes = output_task.join().expect("join TUI output reader");
    let output = String::from_utf8_lossy(&output_bytes);

    let status = run_result.unwrap_or_else(|error| panic!("{error}: {output}"));
    assert!(status.success(), "TUI exited with {status:?}: {output}");
    assert!(
        output.contains("offline"),
        "TUI did not render the configured fresh session: {output}"
    );
    assert!(
        output.contains("com.example.first") && output.contains("com.example.second"),
        "TUI did not render the complete plugin diagnostic set: {output}"
    );

    assert!(
        !output.contains("did not settle"),
        "TUI cleanup failed: {output}"
    );
    assert!(
        !output.contains("cleanup timed out"),
        "TUI cleanup timed out: {output}"
    );
}

fn install_invalid_plugin(agent_dir: &std::path::Path, id: &str) {
    fs::create_dir_all(agent_dir.join("plugins").join(id)).expect("create invalid plugin package");
}

fn wait_until(timeout: Duration, predicate: impl Fn() -> bool) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    while !predicate() {
        if Instant::now() >= deadline {
            return Err("process condition did not become true".to_owned());
        }
        thread::sleep(Duration::from_millis(20));
    }
    Ok(())
}
