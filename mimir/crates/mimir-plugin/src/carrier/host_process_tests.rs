use super::*;

mod process_guest_bindings {
    wasmtime::component::bindgen!({
        path: "../mimir-plugin-sdk/wit",
        world: "host-system-process-test",
        with: {
            "mimir:plugin-runtime/process": super::super::bindings::mimir::plugin_runtime::process,
        },
    });
}

fn start(store: &mut GuestStore, script: &str) -> Resource<host_process::Child> {
    <GuestStore as host_process::Host>::start(
        store,
        host_process::StartOptions {
            program: "/bin/sh".to_string(),
            arguments: vec!["-c".to_string(), script.to_string()],
            working_directory: None,
            environment: Vec::new(),
        },
    )
    .unwrap()
}

fn drain(store: &mut GuestStore, rep: u32, stdout: bool) -> Vec<u8> {
    let mut bytes = Vec::new();
    loop {
        let read = if stdout {
            <GuestStore as host_process::HostChild>::read_stdout(
                store,
                Resource::new_borrow(rep),
                MAX_PROCESS_IO_BYTES as u64,
            )
        } else {
            <GuestStore as host_process::HostChild>::read_stderr(
                store,
                Resource::new_borrow(rep),
                MAX_PROCESS_IO_BYTES as u64,
            )
        }
        .unwrap();
        match read {
            host_process::StreamRead::Data(chunk) => bytes.extend(chunk),
            host_process::StreamRead::Pending => std::thread::sleep(Duration::from_millis(1)),
            host_process::StreamRead::Closed => return bytes,
        }
    }
}

#[test]
fn executable_guest_process_contract_round_trips_typed_io() {
    let engine = Engine::default();
    let component =
        component::Component::new(&engine, include_bytes!("../host_system_process_guest.wasm"))
            .unwrap();
    let mut linker = component::Linker::<GuestStore>::new(&engine);
    host_process::add_to_linker::<_, component::HasSelf<GuestStore>>(&mut linker, |store| store)
        .unwrap();
    let mut store = Store::new(
        &engine,
        GuestStore::new("com.example.process-guest".to_string(), String::new(), None),
    );
    let bindings =
        process_guest_bindings::HostSystemProcessTest::instantiate(&mut store, &component, &linker)
            .unwrap();
    assert_eq!(bindings.call_run(&mut store).unwrap(), "guest:contract");
    assert!(store.data().processes.is_empty());
}

#[test]
fn typed_process_contract_streams_waits_and_states_handoff_limits() {
    let mut store = GuestStore::new("com.example.process".to_string(), String::new(), None);
    let child = start(
        &mut store,
        "read line; printf 'out:%s' \"$line\"; printf 'err:%s' \"$line\" >&2",
    );
    let rep = child.rep();

    assert_eq!(
        <GuestStore as host_process::HostChild>::write_stdin(
            &mut store,
            Resource::new_borrow(rep),
            b"hello\n".to_vec(),
        )
        .unwrap(),
        6
    );
    <GuestStore as host_process::HostChild>::close_stdin(&mut store, Resource::new_borrow(rep))
        .unwrap();
    let status =
        <GuestStore as host_process::HostChild>::wait(&mut store, Resource::new_borrow(rep))
            .unwrap();
    assert!(status.success);
    assert_eq!(drain(&mut store, rep, true), b"out:hello");
    assert_eq!(drain(&mut store, rep, false), b"err:hello");

    let error =
        <GuestStore as host_process::HostChild>::handoff(&mut store, Resource::new_borrow(rep))
            .unwrap_err();
    match error {
        host_process::ProcessError::HandoffUnsupported(message) => {
            assert!(message.contains(crate::HOST_SYSTEM_RECOVERY_LIMITATIONS));
        }
        other => panic!("unexpected handoff result: {other:?}"),
    }
    <GuestStore as host_process::HostChild>::drop(&mut store, child).unwrap();
    assert!(store.processes.is_empty());
}

#[test]
fn process_inherits_launch_environment_and_applies_explicit_overrides() {
    const INHERITED: &str = "MIMIR_PROCESS_TEST_INHERITED";
    const OVERRIDE: &str = "MIMIR_PROCESS_TEST_OVERRIDE";
    if std::env::var(INHERITED).as_deref() != Ok("inherited") {
        let status = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "carrier::host_process_tests::process_inherits_launch_environment_and_applies_explicit_overrides"])
            .env(INHERITED, "inherited")
            .env(OVERRIDE, "parent")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let mut store = GuestStore::new("com.example.process".to_string(), String::new(), None);
    let child = <GuestStore as host_process::Host>::start(
        &mut store,
        host_process::StartOptions {
            program: "sh".into(),
            arguments: vec![
                "-c".into(),
                "printf '%s:%s' \"$MIMIR_PROCESS_TEST_INHERITED\" \"$MIMIR_PROCESS_TEST_OVERRIDE\""
                    .into(),
            ],
            working_directory: None,
            environment: vec![host_process::EnvironmentVariable {
                name: OVERRIDE.into(),
                value: "child".into(),
            }],
        },
    )
    .unwrap();
    let rep = child.rep();
    assert!(
        <GuestStore as host_process::HostChild>::wait(&mut store, Resource::new_borrow(rep))
            .unwrap()
            .success
    );
    assert_eq!(drain(&mut store, rep, true), b"inherited:child");
    <GuestStore as host_process::HostChild>::drop(&mut store, child).unwrap();
}

#[test]
fn process_wait_does_not_deadlock_when_output_exceeds_pipe_capacity() {
    let mut store = GuestStore::new("com.example.process".to_string(), String::new(), None);
    let child = start(&mut store, "yes x | head -c 700000");
    let rep = child.rep();
    let status =
        <GuestStore as host_process::HostChild>::wait(&mut store, Resource::new_borrow(rep))
            .unwrap();
    assert!(status.success);
    assert_eq!(drain(&mut store, rep, true).len(), 700_000);
    <GuestStore as host_process::HostChild>::drop(&mut store, child).unwrap();
}

#[test]
fn process_wait_observes_guest_call_interruption_and_kills_child() {
    let mut store = GuestStore::new("com.example.process".to_string(), String::new(), None);
    let interrupted = Arc::new(AtomicBool::new(false));
    store.interrupted = Some(Arc::clone(&interrupted));
    let child = start(&mut store, "exec sleep 60");
    let pid = store.processes[&child.rep()].child.id();
    interrupted.store(true, Ordering::SeqCst);

    assert!(matches!(
        <GuestStore as host_process::HostChild>::wait(
            &mut store,
            Resource::new_borrow(child.rep())
        ),
        Err(host_process::ProcessError::Cancelled)
    ));
    assert!(store.processes[&child.rep()].terminal.is_some());
    assert_eq!(
        nix::sys::signal::kill(
            nix::unistd::Pid::from_raw(
                i32::try_from(pid).expect("value is within the supported range")
            ),
            None
        ),
        Err(nix::errno::Errno::ESRCH)
    );
    <GuestStore as host_process::HostChild>::drop(&mut store, child).unwrap();
}

#[test]
fn process_stdin_admits_large_frames_through_the_bounded_queue() {
    let mut store = GuestStore::new("com.example.process".to_string(), String::new(), None);
    let child = start(&mut store, "exec cat");
    let rep = child.rep();
    let bytes: Vec<u8> = (0..768 * 1024)
        .map(|index| u8::try_from(index % 251).expect("value is within the supported range"))
        .collect();
    assert_eq!(
        <GuestStore as host_process::HostChild>::write_stdin(
            &mut store,
            Resource::new_borrow(rep),
            bytes.clone(),
        )
        .unwrap(),
        bytes.len() as u64,
    );
    <GuestStore as host_process::HostChild>::close_stdin(&mut store, Resource::new_borrow(rep))
        .unwrap();
    assert!(
        <GuestStore as host_process::HostChild>::wait(&mut store, Resource::new_borrow(rep))
            .unwrap()
            .success
    );
    assert_eq!(drain(&mut store, rep, true), bytes);
    <GuestStore as host_process::HostChild>::drop(&mut store, child).unwrap();
}

#[test]
fn process_stdin_backpressure_observes_cancellation_and_reaps_partial_frame() {
    let mut store = GuestStore::new("com.example.process".to_string(), String::new(), None);
    let interrupted = Arc::new(AtomicBool::new(false));
    store.interrupted = Some(Arc::clone(&interrupted));
    let child = start(&mut store, "exec sleep 60");
    let rep = child.rep();
    let pid = store.processes[&rep].child.id();
    let cancellation = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(50));
        interrupted.store(true, Ordering::SeqCst);
    });
    let started = std::time::Instant::now();
    assert!(matches!(
        <GuestStore as host_process::HostChild>::write_stdin(
            &mut store,
            Resource::new_borrow(rep),
            vec![0; 768 * 1024],
        ),
        Err(host_process::ProcessError::Cancelled)
    ));
    cancellation.join().unwrap();
    assert!(started.elapsed() < Duration::from_secs(2));
    assert!(store.processes[&rep].terminal.is_some());
    assert_eq!(
        nix::sys::signal::kill(
            nix::unistd::Pid::from_raw(
                i32::try_from(pid).expect("value is within the supported range")
            ),
            None
        ),
        Err(nix::errno::Errno::ESRCH)
    );
    <GuestStore as host_process::HostChild>::drop(&mut store, child).unwrap();
}

#[test]
fn process_resource_drop_kills_owned_descendants() {
    let mut store = GuestStore::new("com.example.process".to_string(), String::new(), None);
    let marker = tempfile::NamedTempFile::new().unwrap();
    let marker_path = marker.path().to_path_buf();
    fs::remove_file(&marker_path).unwrap();
    let child = start(
        &mut store,
        &format!("sleep 60 & echo $! > {}; wait", marker_path.display()),
    );
    for _ in 0..100 {
        if marker_path.exists() {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let descendant = fs::read_to_string(&marker_path)
        .unwrap()
        .trim()
        .parse::<i32>()
        .unwrap();
    <GuestStore as host_process::HostChild>::drop(&mut store, child).unwrap();
    let state = Command::new("/bin/ps")
        .args(["-o", "state=", "-p", &descendant.to_string()])
        .output()
        .unwrap();
    let state = String::from_utf8(state.stdout).unwrap();
    assert!(state.trim().is_empty() || state.trim_start().starts_with('Z'));
}

#[test]
fn process_resource_drop_kills_and_reaps_and_limits_precede_spawn() {
    let mut store = GuestStore::new("com.example.process".to_string(), String::new(), None);
    let child = start(&mut store, "exec sleep 60");
    let pid = store.processes[&child.rep()].child.id();
    <GuestStore as host_process::HostChild>::drop(&mut store, child).unwrap();
    assert_eq!(
        nix::sys::signal::kill(
            nix::unistd::Pid::from_raw(i32::try_from(pid).unwrap()),
            None,
        ),
        Err(nix::errno::Errno::ESRCH)
    );

    let marker = tempfile::NamedTempFile::new().unwrap();
    let marker_path = marker.path().to_path_buf();
    fs::remove_file(&marker_path).unwrap();
    store.next_process_rep = u32::MAX;
    let error = <GuestStore as host_process::Host>::start(
        &mut store,
        host_process::StartOptions {
            program: "/bin/sh".to_string(),
            arguments: vec!["-c".to_string(), format!("touch {}", marker_path.display())],
            working_directory: None,
            environment: Vec::new(),
        },
    )
    .unwrap_err();
    assert!(matches!(error, host_process::ProcessError::LimitExhausted));
    assert!(!marker_path.exists());
}

#[test]
fn process_defaults_to_session_workspace_and_cancellation_is_idempotent() {
    let workspace = tempfile::tempdir().unwrap();
    let mut store = GuestStore::new("com.example.process".to_string(), String::new(), None);
    store
        .host_system
        .set_workspace(workspace.path().to_path_buf());
    let child = start(&mut store, "pwd");
    let rep = child.rep();
    let status =
        <GuestStore as host_process::HostChild>::wait(&mut store, Resource::new_borrow(rep))
            .unwrap();
    assert!(status.success);
    let reported = String::from_utf8(drain(&mut store, rep, true)).unwrap();
    assert_eq!(
        fs::canonicalize(reported.trim()).unwrap(),
        fs::canonicalize(workspace.path()).unwrap()
    );

    <GuestStore as host_process::HostChild>::cancel(&mut store, Resource::new_borrow(rep)).unwrap();
    assert!(store.processes[&rep].process_group.is_none());
    <GuestStore as host_process::HostChild>::cancel(&mut store, Resource::new_borrow(rep)).unwrap();
    <GuestStore as host_process::HostChild>::drop(&mut store, child).unwrap();
}

#[test]
fn activation_shutdown_explicitly_kills_and_reaps_owned_processes() {
    let mut store = GuestStore::new("com.example.process".to_string(), String::new(), None);
    let child = start(&mut store, "exec sleep 60");
    let pid = store.processes[&child.rep()].child.id();

    assert!(store.shutdown_owned_processes().is_empty());
    assert!(store.processes.is_empty());
    assert_eq!(
        nix::sys::signal::kill(
            nix::unistd::Pid::from_raw(i32::try_from(pid).unwrap()),
            None,
        ),
        Err(nix::errno::Errno::ESRCH)
    );
}
