use super::*;

fn assert_plugin_commands(acp: &AcpProcess, session: &str) {
    let commands = acp.matching(|message| {
        message["params"]["sessionId"] == session
            && message["params"]["update"]["sessionUpdate"] == "available_commands_update"
    });
    let names = commands["params"]["update"]["availableCommands"]
        .as_array()
        .unwrap()
        .iter()
        .map(|command| command["name"].as_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        names,
        [
            "session-probe",
            "plan",
            "goal",
            "compress",
            "init",
            "plugins"
        ]
    );
}

fn shared_session(provider: &ProviderServer) -> (AcpProcess, String, String, PathBuf) {
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let package = acp.root().join("agent/plugins/dev.mimir.session-probe");
    fs::create_dir_all(&package).unwrap();
    fs::write(
        package.join("mimir-plugin.toml"),
        "manifest_version = 1\nid = \"dev.mimir.session-probe\"\nversion = \"0.0.0\"\nartifact = \"plugin.wasm\"\n",
    ).unwrap();
    fs::write(
        package.join("plugin.wasm"),
        include_bytes!("../../../mimir-plugin/src/session_control_guest.wasm"),
    )
    .unwrap();
    let owner_cwd = acp.cwd("close-owner");
    let cwd = acp.cwd("close-work");
    acp.send(
        1,
        "initialize",
        json!({"protocolVersion":1,"clientCapabilities":{"elicitation":{"form":{}}}}),
    );
    assert!(acp.response(1).get("result").is_some());
    acp.send(2, "session/new", json!({"cwd":owner_cwd,"mcpServers":[]}));
    // The existing SDK guest needs its cold compilation budget, not an RPC sleep.
    let opened = acp.recv_wire_before(Instant::now() + Duration::from_secs(90));
    assert_eq!(opened["id"], 2);
    let owner = opened["result"]["sessionId"].as_str().unwrap().to_string();
    let commands = acp.matching(|message| {
        message["params"]["sessionId"] == owner
            && message["params"]["update"]["sessionUpdate"] == "available_commands_update"
    });
    assert!(commands.to_string().contains("session-probe"));
    let session = session_probe(
        &mut acp,
        3,
        &owner,
        &json!({
            "action":"create", "name":"work", "cwd":cwd,
            "configuration":{"provider":"process-test","model":"offline","reasoning":"off"}
        }),
    )["info"]["id"]
        .as_str()
        .unwrap()
        .to_string();
    acp.send(4, "session/resume", lifecycle_params(&session, &cwd));
    assert!(acp.response(4).get("result").is_some());
    assert_plugin_commands(&acp, &session);
    (acp, owner, session, cwd)
}

pub(super) fn assert_retired_owner(acp: &mut AcpProcess, id: u64, owner: &str, name: &str) {
    send_prompt(
        acp,
        id,
        owner,
        &format!(
            "/session-probe {}",
            json!({
                "action":"prompt", "name":name,
                "input":{"text":"REJECT_RETIRED_OWNER", "images":[], "skills":[]},
                "delivery":"start", "wait":false
            })
        ),
    );
    let rejected = acp.response(id);
    assert!(
        rejected.get("error").is_some(),
        "retired owner admitted work: {rejected}"
    );
    assert!(
        rejected["error"].to_string().contains("retiring"),
        "{rejected}"
    );
}

fn close_active_prompt(acp: &mut AcpProcess, session: &str, question_id: Option<&Value>) {
    acp.send(11, "session/close", json!({"sessionId":session}));
    let mut prompt_finished = false;
    let mut question_cancelled = false;
    let mut updates = Vec::new();
    loop {
        let message = acp.recv();
        match message.get("id").and_then(Value::as_u64) {
            Some(11) => {
                assert_empty_success(&message, 11);
                break;
            }
            Some(10) => {
                assert!(!prompt_finished, "duplicate prompt response");
                assert_eq!(message["result"]["stopReason"], "cancelled");
                prompt_finished = true;
            }
            _ if message["method"] == "$/cancel_request" => {
                assert_eq!(Some(&message["params"]["requestId"]), question_id);
                assert!(!question_cancelled, "duplicate form cancellation");
                question_cancelled = true;
            }
            _ => {
                assert_eq!(message["method"], "session/update", "{message}");
                assert_eq!(message["params"]["sessionId"], session);
                updates.push(message["params"]["update"].clone());
            }
        }
    }
    assert_eq!(question_cancelled, question_id.is_some());
    if !prompt_finished {
        assert_eq!(acp.response(10)["result"]["stopReason"], "cancelled");
    }
    // The final card must precede close success, not arrive during a later load.
    assert_cards(&updates, &["failed"]);
}

fn reopen_after_close(
    acp: &mut AcpProcess,
    provider: &ProviderServer,
    owner: &str,
    session: &str,
    cwd: &Path,
) {
    assert_retired_owner(acp, 12, owner, "work");
    acp.send(13, "session/load", lifecycle_params(session, cwd));
    let (loaded, replay) = acp.collect_response(13, session);
    assert!(loaded.get("result").is_some(), "{loaded}");
    assert!(
        replay
            .iter()
            .any(|update| update.to_string().contains("CLOSE_HISTORY_SENTINEL"))
    );
    assert!(
        !replay
            .iter()
            .any(|update| update.to_string().contains("LATE_CLOSE_SENTINEL"))
    );
    assert_plugin_commands(acp, session);
    // Keeping the old plugin resource alive must not retarget the new incarnation.
    assert_retired_owner(acp, 14, owner, "work");
    send_prompt(acp, 15, session, "Continue the reopened history");
    let next = provider.request();
    let messages = next.body["messages"].to_string();
    assert!(messages.contains("CLOSE_HISTORY_SENTINEL"));
    assert!(!messages.contains("LATE_CLOSE_SENTINEL"));
    next.respond(&text_completion("reopened after explicit close"));
    let (response, updates) = acp.collect_response(15, session);
    assert_prompt_end_turn(&response, 15);
    assert_answer_once(&updates, "reopened after explicit close");
    acp.send(16, "session/close", json!({"sessionId":session}));
    assert_empty_success(&acp.response(16), 16);
}

#[test]
fn explicit_close_drains_native_tool_with_retained_plugin_owner() {
    let provider = ProviderServer::start();
    let (mut acp, owner, session, cwd) = shared_session(&provider);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port();
    send_prompt(
        &mut acp,
        10,
        &session,
        "CLOSE_HISTORY_SENTINEL: hold a native command",
    );
    provider.request().respond(&tool_completion("held-native", "shell", json!({
        "action":"run",
        "command":format!("python3 -c 'import socket; s=socket.create_connection((\"127.0.0.1\",{port})); s.sendall(b\"ready\"); s.recv(1)'"),
        "timeout_seconds":120, "yield_time_ms":30000
    })));
    // The native process itself announces it is running, then holds the tool RPC.
    let deadline = Instant::now() + IO_DEADLINE;
    let mut process = loop {
        match listener.accept() {
            Ok((stream, _)) => break stream,
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                assert!(
                    Instant::now() < deadline,
                    "native command did not reach its gate"
                );
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(error) => panic!("native process gate: {error}"),
        }
    };
    process.set_read_timeout(Some(IO_DEADLINE)).unwrap();
    let mut ready = [0; 5];
    process.read_exact(&mut ready).unwrap();
    assert_eq!(&ready, b"ready");
    close_active_prompt(&mut acp, &session, None);
    assert_eq!(
        process.read(&mut [0]).unwrap(),
        0,
        "native process survived successful close"
    );
    reopen_after_close(&mut acp, &provider, &owner, &session, &cwd);
    let stderr = acp.finish();
    assert!(
        !stderr.contains("session cleanup did not settle"),
        "{stderr}"
    );
}

#[test]
fn explicit_close_drains_child_with_retained_plugin_owner() {
    let provider = ProviderServer::start();
    let (mut acp, owner, session, cwd) = shared_session(&provider);
    send_prompt(
        &mut acp,
        10,
        &session,
        "CLOSE_HISTORY_SENTINEL: delegate until closed",
    );
    provider.request().respond(&tool_completion(
        "held-child",
        "agent",
        json!({
            "operation":{"kind":"launch","agent":"explore"},
            "brief":{"objective":"Hold this child until explicit close."},
            "description":"Held child", "run_in_background":false
        }),
    ));
    let child = provider.request();
    assert!(
        child.body["messages"]
            .to_string()
            .contains("Hold this child")
    );
    close_active_prompt(&mut acp, &session, None);
    child.respond(&text_completion("LATE_CLOSE_SENTINEL"));
    reopen_after_close(&mut acp, &provider, &owner, &session, &cwd);
    let stderr = acp.finish();
    assert!(
        !stderr.contains("session cleanup did not settle"),
        "{stderr}"
    );
}

#[test]
fn explicit_close_cancels_form_with_retained_plugin_owner() {
    let provider = ProviderServer::start();
    let (mut acp, owner, session, cwd) = shared_session(&provider);
    send_prompt(
        &mut acp,
        10,
        &session,
        "CLOSE_HISTORY_SENTINEL: ask before continuing",
    );
    provider.request().respond(&tool_completion(
        "held-question",
        "ask_user",
        json!({
            "questions":[{"id":"choice","prompt":"Which example name?"}]
        }),
    ));
    let form = acp.matching(|message| message["method"] == "elicitation/create");
    assert_eq!(form["params"]["sessionId"], session);
    close_active_prompt(&mut acp, &session, Some(&form["id"]));
    acp.send_raw(
        &json!({"jsonrpc":"2.0", "id":form["id"],
            "result":{"action":"accept","content":{"q0":"LATE_CLOSE_SENTINEL"}}
        })
        .to_string(),
    );
    reopen_after_close(&mut acp, &provider, &owner, &session, &cwd);
    let stderr = acp.finish();
    assert!(
        !stderr.contains("session cleanup did not settle"),
        "{stderr}"
    );
}
