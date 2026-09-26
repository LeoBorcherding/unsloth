use std::{path::PathBuf, time::Duration};

use super::*;
use crate::PluginStatus;

type Statuses = Arc<Mutex<Vec<PluginStatus>>>;

struct CommandMount {
    context: Context,
    runtime: PluginRuntime,
    mount: Arc<mimir_runtime::MountHandle>,
    commands: Arc<Mutex<Vec<CapturedCommand>>>,
    statuses: Statuses,
    log: PathBuf,
    _temp: tempfile::TempDir,
}

fn status_sink() -> (Statuses, crate::PluginStatusSink) {
    let statuses = Statuses::default();
    let sink = Arc::clone(&statuses);
    (
        statuses,
        Arc::new(move |status| sink.lock().unwrap().push(status)),
    )
}

async fn foundation_with_log(context: &Context, temp: &Path) -> PathBuf {
    let logs = temp.join("logs");
    context
        .mount(Arc::new(
            crate::FoundationHost::new(
                temp.join("storage"),
                Frontend::Headless,
                "session",
                temp,
                mimir_tools::prompt_context::PromptContextRegistry::new(),
            )
            .with_log_directory(logs.clone()),
        ))
        .await
        .unwrap();
    logs
}

async fn command_mount(id: &str, usage: Option<crate::UsageQueryService>) -> CommandMount {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let package = package(temp.path(), id, HUMAN_COMMAND_GUEST.as_slice());
    let (statuses, sink) = status_sink();
    let guest = Arc::new(
        runtime
            .compile(&package)
            .unwrap()
            .with_status_sink(sink)
            .instantiate()
            .unwrap(),
    );
    let commands = Arc::new(Mutex::new(Vec::<CapturedCommand>::new()));
    let captured = Arc::clone(&commands);
    let generations = Arc::new(AtomicUsize::new(0));
    let service = HumanCommandsService::new(
        move |plugin_id, _, handler_id, descriptor, _, guest, gate, _| {
            let generation = generations.fetch_add(1, Ordering::SeqCst) as u64 + 1;
            let name = descriptor.name;
            captured.lock().unwrap().push(CapturedCommand {
                generation,
                plugin_id: plugin_id.clone(),
                name: name.clone(),
                callback: Some(handler_id),
                guest: Some(guest),
                gate: Some(gate),
            });
            let retiring = Arc::clone(&captured);
            Ok(HumanCommandRegistration::new(
                generation,
                move || async move {
                    retiring
                        .lock()
                        .unwrap()
                        .retain(|entry| entry.generation != generation || entry.name != name);
                    Ok(())
                },
            ))
        },
    );
    let context = Context::new();
    let logs = foundation_with_log(&context, temp.path()).await;
    context
        .mount(Arc::new(HumanCommandsAttachment(service)))
        .await
        .unwrap();
    if let Some(usage) = usage {
        context
            .mount(Arc::new(UsageAttachment(usage)))
            .await
            .unwrap();
    }
    let mount = Arc::new(context.mount(guest.clone()).await.unwrap());
    guest.bind_mount(&mount);
    CommandMount {
        context,
        runtime,
        mount,
        commands,
        statuses,
        log: crate::plugin_log_path(&logs, id),
        _temp: temp,
    }
}

impl CommandMount {
    fn echo(&self) -> CapturedCommand {
        self.commands
            .lock()
            .unwrap()
            .iter()
            .rev()
            .find(|entry| entry.name == "echo")
            .cloned()
            .expect("echo is registered")
    }

    async fn failed(&self) {
        tokio::time::timeout(Duration::from_secs(5), async {
            while self.mount.failure().await.is_none() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("carrier failure should fail the mount");
    }

    async fn log_containing(&self, expected: &str) -> String {
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let text = fs::read_to_string(&self.log).unwrap_or_default();
                if text.contains(expected) {
                    break text;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("plugin log never contained {expected}"))
    }
}

async fn execute(command: &CapturedCommand, tail: &str) -> Result<String, String> {
    let _use = command.gate.as_ref().unwrap().acquire();
    let outcome = command
        .guest
        .as_ref()
        .unwrap()
        .execute_accepted_command(
            command.callback.unwrap(),
            command.generation,
            "echo".to_string(),
            tail.to_string(),
            crate::HumanCommandInvocation {
                id: format!("{tail}-command").into(),
                session_id: None,
                deadline: None,
            },
        )
        .await?;
    match outcome {
        crate::human_command_handler::Outcome::Display(message) => Ok(message),
        _ => Err("unexpected command outcome".into()),
    }
}

#[tokio::test]
async fn carrier_failure_is_logged_to_plugin_log() {
    let fixture = command_mount("com.example.logged", None).await;
    let error = execute(&fixture.echo(), "trap-once").await.unwrap_err();
    assert!(error.contains("trap"), "{error}");

    let log = fixture.log_containing("carrier-failure").await;
    let line = log
        .lines()
        .find(|line| line.contains("carrier-failure"))
        .unwrap();
    assert!(line.contains("error"), "{line}");
    // A trap ends the whole store: either the trapped call or the execution
    // loop records it first.
    assert!(
        line.contains("stage=human-command") || line.contains("stage=execution"),
        "{line}"
    );
    assert!(log.contains("requested one-shot command trap"), "{log}");
    fixture.context.shutdown().await;
}

#[tokio::test]
async fn carrier_failure_reactivates_with_backoff() {
    let fixture = command_mount("com.example.restarted", None).await;
    let first = fixture.echo();
    execute(&first, "trap-once").await.unwrap_err();
    fixture.failed().await;
    let failed_at = std::time::Instant::now();
    let outage = first.guest.as_ref().unwrap().outage().unwrap();
    assert!(
        outage.starts_with("provider plugin `com.example.restarted` is not running (")
            && outage.ends_with("restarting — continue other work"),
        "{outage}"
    );

    let restarted = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if fixture.mount.failure().await.is_none() {
                let echo = fixture.echo();
                if echo.generation != first.generation {
                    break echo;
                }
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("carrier failure should restart the mount");
    assert!(failed_at.elapsed() >= Duration::from_millis(900));
    assert_eq!(fixture.runtime.live_instance_count(), 1);
    assert_eq!(execute(&restarted, "again").await.unwrap(), "guest:again");
    let stale = execute(&first, "stale").await.unwrap_err();
    assert!(stale.contains("carrier has failed"), "{stale}");
    assert!(fixture.mount.failure().await.is_none());
    let outage = first.guest.as_ref().unwrap().outage().unwrap();
    assert!(outage.contains("restarted after a failure"), "{outage}");

    let statuses = fixture.statuses.lock().unwrap().clone();
    assert!(
        matches!(
            &statuses[..],
            [
                PluginStatus::Failed { plugin_id, cause, restart: Some(restart) },
                PluginStatus::Restarted { plugin_id: restarted },
            ] if plugin_id == "com.example.restarted"
                && restarted == plugin_id
                && cause.contains("trap")
                && *restart == crate::PluginRestart {
                    delay: Duration::from_secs(1),
                    attempt: 1,
                    limit: 3,
                }
        ),
        "{statuses:?}"
    );
    let log = fixture.log_containing("restarted").await;
    assert!(log.contains("carrier-restart"), "{log}");
    fixture.context.shutdown().await;
}

#[tokio::test]
async fn restart_limit_leaves_mount_failed() {
    let fixture = command_mount("com.example.exhausted", None).await;
    let command = fixture.echo();
    command.guest.as_ref().unwrap().spend_restarts();
    execute(&command, "trap-once").await.unwrap_err();
    fixture.failed().await;
    tokio::time::sleep(Duration::from_millis(1200)).await;

    assert!(fixture.mount.failure().await.is_some());
    assert_eq!(fixture.runtime.live_instance_count(), 0);
    let outage = command.guest.as_ref().unwrap().outage().unwrap();
    assert!(
        outage.ends_with("stays down until plugins are reloaded — continue other work"),
        "{outage}"
    );
    let statuses = fixture.statuses.lock().unwrap().clone();
    assert!(
        matches!(&statuses[..], [PluginStatus::Failed { restart: None, .. }]),
        "{statuses:?}"
    );
    fixture
        .log_containing("stays failed until plugins are reloaded")
        .await;
    fixture.context.shutdown().await;
}

#[tokio::test]
async fn activation_error_is_not_restarted() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let package = package(
        temp.path(),
        "com.example.activation-trap",
        &component(TRAPPING_ACTIVATION),
    );
    let (statuses, sink) = status_sink();
    let guest = Arc::new(
        runtime
            .compile(&package)
            .unwrap()
            .with_status_sink(sink)
            .instantiate()
            .unwrap(),
    );
    let context = Context::new();
    foundation_with_log(&context, temp.path()).await;
    let mount = Arc::new(context.mount(guest.clone()).await.unwrap());
    guest.bind_mount(&mount);
    let failure = mount.failure().await.unwrap();
    assert_eq!(failure[0].stage(), ContextDiagnosticStage::Activation);

    tokio::time::sleep(Duration::from_millis(1200)).await;
    assert!(mount.failure().await.is_some());
    assert_eq!(runtime.live_instance_count(), 0);
    assert!(statuses.lock().unwrap().is_empty());
    context.shutdown().await;
}

#[tokio::test]
async fn restarted_guest_ignores_stale_generation_failure() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let package = package(
        temp.path(),
        "com.example.stale-observer",
        &mimir_test_support::guest("session_observer"),
    );
    let observers = Arc::new(Mutex::new(Vec::new()));
    let registered = Arc::clone(&observers);
    let observations = SessionObservationService::new(move |_, _, observer| {
        registered.lock().unwrap().push(observer);
        Ok(SessionObservationRegistration::new(|| async { Ok(()) }))
    });
    let (statuses, sink) = status_sink();
    let guest = Arc::new(
        runtime
            .compile(&package)
            .unwrap()
            .with_status_sink(sink)
            .instantiate()
            .unwrap(),
    );
    let context = Context::new();
    foundation_with_log(&context, temp.path()).await;
    context
        .mount(Arc::new(CombinedAgentRuntimeAttachment(
            observations,
            unused_interception_service(),
        )))
        .await
        .unwrap();
    let mount = Arc::new(context.mount(guest.clone()).await.unwrap());
    guest.bind_mount(&mount);
    let first = observers.lock().unwrap()[0].clone();

    first.fail("observation delivery deadline elapsed");
    tokio::time::timeout(Duration::from_secs(5), async {
        while observers.lock().unwrap().len() < 2 || mount.failure().await.is_some() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("observer carrier failure should restart the mount");

    first.fail("late report from the failed activation");
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(mount.failure().await.is_none());
    assert_eq!(runtime.live_instance_count(), 1);
    assert_eq!(
        statuses
            .lock()
            .unwrap()
            .iter()
            .filter(|status| matches!(status, PluginStatus::Failed { .. }))
            .count(),
        1
    );
    context.shutdown().await;
    assert_eq!(runtime.live_instance_count(), 0);
}

struct UsageAttachment(crate::UsageQueryService);

#[async_trait]
impl Component for UsageAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(crate::USAGE_QUERY_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(crate::USAGE_QUERY_SERVICE, self.0.clone())
            .await?;
        Ok(())
    }
}

#[tokio::test]
async fn retirement_joins_native_usage_query_after_cancellation() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("usage.lock");
    fs::write(&path, b"unchanged usage facts").unwrap();
    let exclusive = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    let entered = Arc::new(tokio::sync::Notify::new());
    let observed_token = Arc::new(Mutex::new(None));
    let (release, held) = std::sync::mpsc::channel();
    let held = Arc::new(Mutex::new(Some(held)));
    let service = crate::UsageQueryService::new({
        let entered = entered.clone();
        let observed_token = observed_token.clone();
        let path = path.clone();
        move |_, _, cancellation| {
            let entered = entered.clone();
            let path = path.clone();
            let held = held.lock().unwrap().take().expect("one gated query");
            *observed_token.lock().unwrap() = Some(cancellation);
            async move {
                // Model an already-admitted native read: cancellation cannot
                // destroy its blocking worker or release its lock by itself.
                tokio::task::spawn_blocking(move || {
                    use std::io::Read as _;
                    let mut file = fs::File::open(path)?;
                    fs2::FileExt::lock_shared(&file)?;
                    let mut facts = String::new();
                    file.read_to_string(&mut facts)?;
                    entered.notify_one();
                    let _ = held.recv(); // Sender drop also releases a failed test.
                    Ok::<_, std::io::Error>(facts)
                })
                .await
                .map_err(|error| error.to_string())?
                .map_err(|error| error.to_string())?;
                Ok(crate::UsageQueryResponse::default())
            }
        }
    });
    let fixture = command_mount("com.example.usage-recovery", Some(service)).await;
    let command = fixture.echo();
    let invocation = tokio::spawn(async move { execute(&command, "usage").await });
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .unwrap();
    assert!(fs2::FileExt::try_lock_exclusive(&exclusive).is_err());
    let cancellation = observed_token.lock().unwrap().clone().unwrap();
    let mount = fixture.mount.clone();
    let mut retirement = tokio::spawn(async move { mount.retire().await });
    tokio::time::timeout(Duration::from_secs(5), cancellation.cancelled())
        .await
        .unwrap();
    // Native entry and cancellation are acknowledged before checking pending
    // recovery. This deadline is not a performance assertion or a scheduling gate.
    assert!(
        tokio::time::timeout(Duration::from_millis(50), &mut retirement)
            .await
            .is_err()
    );
    assert!(fs2::FileExt::try_lock_exclusive(&exclusive).is_err());
    release.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(5), retirement)
        .await
        .unwrap()
        .unwrap();
    assert!(
        invocation.await.unwrap().is_err(),
        "retirement must close the guest call"
    );
    fs2::FileExt::try_lock_exclusive(&exclusive)
        .expect("recovery must release the native read lock");
    assert_eq!(fs::read(path).unwrap(), b"unchanged usage facts");
    fixture.context.shutdown().await;
    assert_eq!(fixture.runtime.live_instance_count(), 0);
}
