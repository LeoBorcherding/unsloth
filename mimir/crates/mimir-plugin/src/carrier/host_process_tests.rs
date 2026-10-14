use super::*;

async fn fixture(
    workspace: &Path,
    scenario: &str,
) -> (
    Store<GuestStore>,
    component::Instance,
    mimir_runtime::Context,
) {
    let (mut store, instance, context) =
        contract_tests::instantiate(&mimir_test_support::guest("host_system_process")).await;
    store.data_mut().configuration = scenario.into();
    store.data_mut().host_system.set_workspace(workspace.into());
    (store, instance, context)
}
async fn finish(mut store: Store<GuestStore>, context: mimir_runtime::Context) {
    let processes = store.data_mut().take_processes();
    drop(store);
    for process in processes {
        let _ = process.shutdown().await;
    }
    context.shutdown().await;
}

#[tokio::test]
async fn studio_local_private_key_does_not_reach_wasm_guest() {
    private_environment_scenario(
        "private-guest-env",
        "studio_local_private_key_does_not_reach_wasm_guest",
    )
    .await;
}

#[tokio::test]
async fn studio_local_private_key_does_not_reach_guest_subprocess() {
    private_environment_scenario(
        "private-process-env",
        "studio_local_private_key_does_not_reach_guest_subprocess",
    )
    .await;
}

async fn private_environment_scenario(scenario: &str, test: &str) {
    const CHILD: &str = "MIMIR_PRIVATE_GUEST_TEST_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let status = tokio::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &format!("carrier::host_process_tests::{test}")])
            .env(CHILD, "1")
            .env("MIMIR_STUDIO_LOCAL_KEY", "bounded-private-fixture")
            .status()
            .await
            .unwrap();
        assert!(status.success());
        return;
    }
    let workspace = tempfile::tempdir().unwrap();
    let (mut store, instance, context) = fixture(workspace.path(), scenario).await;
    let host = crate::host_system::HostSystemService::new(
        crate::Frontend::Headless,
        workspace.path(),
        crate::foundation::DiagnosticsService::default(),
    );
    let state = host
        .store_state(&contract_tests::operation(store.data()), None)
        .unwrap();
    store.data_mut().host_system = state;
    let result = contract_tests::run(&mut store, &instance).await;
    finish(store, context).await;
    assert_eq!(result.unwrap(), "absent");
}

#[tokio::test]
async fn executable_guest_streams_large_io_and_uses_workspace_defaults() {
    let workspace = tempfile::tempdir().unwrap();
    for scenario in ["io", "large", "output", "cwd"] {
        let (mut store, instance, context) = fixture(workspace.path(), scenario).await;
        let output = tokio::time::timeout(
            Duration::from_secs(5),
            contract_tests::run(&mut store, &instance),
        )
        .await
        .unwrap()
        .unwrap();
        if scenario == "cwd" {
            assert_eq!(
                fs::canonicalize(output.trim()).unwrap(),
                fs::canonicalize(workspace.path()).unwrap()
            );
        } else {
            assert_eq!(output, "process:complete");
        }
        assert!(
            store.data().processes.is_empty(),
            "guest drops every child resource"
        );
        finish(store, context).await;
    }
}

#[tokio::test]
async fn process_inherits_launch_environment_and_applies_explicit_overrides() {
    const INHERITED: &str = "MIMIR_PROCESS_TEST_INHERITED";
    if std::env::var(INHERITED).as_deref() != Ok("inherited") {
        let status = tokio::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "carrier::host_process_tests::process_inherits_launch_environment_and_applies_explicit_overrides"])
            .env(INHERITED, "inherited").env("MIMIR_PROCESS_TEST_OVERRIDE", "parent").status().await.unwrap();
        assert!(status.success());
        return;
    }
    let workspace = tempfile::tempdir().unwrap();
    let (mut store, instance, context) = fixture(workspace.path(), "env").await;
    assert_eq!(
        contract_tests::run(&mut store, &instance).await.unwrap(),
        "inherited:child"
    );
    finish(store, context).await;
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn process_leads_its_own_session_without_a_controlling_terminal() {
    let workspace = tempfile::tempdir().unwrap();
    let (mut store, instance, context) = fixture(workspace.path(), "session").await;
    assert_eq!(
        contract_tests::run(&mut store, &instance).await.unwrap(),
        "1"
    );
    finish(store, context).await;
}

#[tokio::test]
async fn cancellation_and_deadline_release_stdin_backpressure_and_reap_the_process() {
    for scenario in ["cancel", "deadline"] {
        let workspace = tempfile::tempdir().unwrap();
        let (mut store, instance, context) = fixture(workspace.path(), scenario).await;
        let cancellation = tokio_util::sync::CancellationToken::new();
        let operation = contract_tests::operation(store.data()).call(
            "process-test",
            1,
            None,
            cancellation.clone(),
            (scenario == "deadline")
                .then(|| tokio::time::Instant::now() + Duration::from_millis(300)),
        );
        store.data_mut().activation.as_mut().unwrap().context = operation;
        let marker = workspace.path().join("child.pid");
        let run = contract_tests::run(&mut store, &instance);
        let cancel = async {
            if scenario == "cancel" {
                while !marker.exists() {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
                cancellation.cancel();
            }
        };
        let (result, ()) =
            tokio::time::timeout(Duration::from_secs(5), async { tokio::join!(run, cancel) })
                .await
                .unwrap();
        assert_eq!(result.unwrap(), "process:complete");
        let pid: i32 = fs::read_to_string(marker).unwrap().trim().parse().unwrap();
        assert_eq!(
            nix::sys::signal::kill(nix::unistd::Pid::from_raw(pid), None),
            Err(nix::errno::Errno::ESRCH)
        );
        finish(store, context).await;
    }
}

#[tokio::test]
async fn dropping_a_child_stops_descendants_and_identity_exhaustion_precedes_spawn() {
    let workspace = tempfile::tempdir().unwrap();
    let (mut store, instance, context) = fixture(workspace.path(), "drop").await;
    assert_eq!(
        contract_tests::run(&mut store, &instance).await.unwrap(),
        "process:complete"
    );
    finish(store, context).await;
    let pid = fs::read_to_string(workspace.path().join("descendant.pid")).unwrap();
    let state = tokio::process::Command::new("/bin/ps")
        .args(["-o", "state=", "-p", pid.trim()])
        .output()
        .await
        .unwrap();
    let state = String::from_utf8(state.stdout).unwrap();
    assert!(state.trim().is_empty() || state.trim_start().starts_with('Z'));

    let (mut store, instance, context) = fixture(workspace.path(), "limit").await;
    store.data_mut().next_process_rep = u32::MAX;
    assert_eq!(
        contract_tests::run(&mut store, &instance).await.unwrap(),
        "process:complete"
    );
    assert!(!workspace.path().join("started").exists());
    finish(store, context).await;
}
