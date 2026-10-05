use super::*;
use crate::{Frontend, HumanCommandRegistration, HumanCommandsService};
use mimir_runtime::{ComponentSpec, Context, DiagnosticStage, Retirement};

struct CommandsAttachment(HumanCommandsService);

#[async_trait]
impl Component for CommandsAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(HUMAN_COMMANDS_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(HUMAN_COMMANDS_SERVICE, self.0.clone())
            .await?;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
enum Fault {
    DriverPanic,
    PoisonedInstance,
    RecoveryConstructorPanic,
    RecoveryPanic,
}

/// The guest registers these in order, so `operation` recovers first.
const COMMANDS: [&str; 4] = ["ask", "context", "echo", "operation"];

fn panicking_constructor() -> std::future::Ready<Result<(), String>> {
    panic!("injected recovery constructor panic")
}

async fn panicking_recovery() -> Result<(), String> {
    panic!("injected recovery panic")
}

fn command_service(fault: Fault, retired: &Arc<Mutex<Vec<String>>>) -> HumanCommandsService {
    let retired = Arc::clone(retired);
    let generations = Arc::new(AtomicU64::new(0));
    HumanCommandsService::new(move |_, _, _, descriptor, _, _, _, _| {
        let generation = generations.fetch_add(1, Ordering::SeqCst) + 1;
        let name = descriptor.name;
        let retired = Arc::clone(&retired);
        Ok(match fault {
            Fault::RecoveryConstructorPanic if name == "operation" => {
                HumanCommandRegistration::new(generation, panicking_constructor)
            }
            Fault::RecoveryPanic if name == "operation" => {
                HumanCommandRegistration::new(generation, panicking_recovery)
            }
            _ => HumanCommandRegistration::new(generation, move || async move {
                retired.lock().unwrap().push(name);
                Ok(())
            }),
        })
    })
}

struct Retired {
    commands: Vec<String>,
    live_instances: usize,
    outcome: Retirement,
}

impl Retired {
    fn failure(&self) -> String {
        let Retirement::Failed(failures) = &self.outcome else {
            panic!("expected failed recovery, got {:?}", self.outcome);
        };
        assert_eq!(failures.len(), 1, "{failures:?}");
        assert_eq!(failures[0].stage(), DiagnosticStage::Recovery);
        failures[0].message().to_owned()
    }
}

struct MountedGuest {
    _temp: tempfile::TempDir,
    runtime: PluginRuntime,
    component: Arc<GuestComponent>,
    context: Context,
    mount: mimir_runtime::MountHandle,
}

async fn mount_command_guest(service: HumanCommandsService) -> MountedGuest {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let package = crate::carrier_tests::package(
        temp.path(),
        "com.example.guest-recovery",
        &mimir_test_support::guest("human_command"),
    );
    let component = Arc::new(runtime.compile(&package).unwrap().instantiate().unwrap());
    let context = Context::new();
    context
        .mount(Arc::new(crate::FoundationHost::new(
            temp.path().join("storage"),
            Frontend::Headless,
            "session",
            temp.path(),
            mimir_tools::prompt_context::PromptContextRegistry::new(),
        )))
        .await
        .unwrap();
    context
        .mount(Arc::new(CommandsAttachment(service)))
        .await
        .unwrap();
    let mount = context.mount(component.clone()).await.unwrap();
    assert_eq!(mount.failure().await, None);
    assert_eq!(runtime.live_instance_count(), 1);
    MountedGuest {
        _temp: temp,
        runtime,
        component,
        context,
        mount,
    }
}

async fn retire_after(fault: Fault) -> Retired {
    let retired = Arc::new(Mutex::new(Vec::new()));
    let MountedGuest {
        _temp,
        runtime,
        component,
        context,
        mount,
    } = mount_command_guest(command_service(fault, &retired)).await;

    match fault {
        Fault::DriverPanic => {
            let driver = component.instance.lock().unwrap().take().unwrap();
            assert!(driver.stop().await.is_empty());
            *component.instance.lock().unwrap() = Some(driver::Driver::panicking());
        }
        Fault::PoisonedInstance => {
            let instance = Arc::clone(&component.instance);
            std::thread::spawn(move || {
                let _guard = instance.lock().unwrap();
                panic!("injected guest instance poisoning");
            })
            .join()
            .unwrap_err();
        }
        Fault::RecoveryConstructorPanic | Fault::RecoveryPanic => {}
    }

    let outcome = mount.retire().await;
    let mut commands = retired.lock().unwrap().clone();
    commands.sort_unstable();
    let live_instances = runtime.live_instance_count();
    assert_eq!(context.shutdown().await, Retirement::Clean);
    Retired {
        commands,
        live_instances,
        outcome,
    }
}

#[tokio::test]
async fn ledger_recovery_continues_after_guest_execution_panics() {
    let retired = retire_after(Fault::DriverPanic).await;
    assert_eq!(retired.commands, COMMANDS);
    assert_eq!(retired.live_instances, 0);
    let failure = retired.failure();
    assert!(
        failure.contains("guest execution task failed")
            && failure.contains("injected guest execution panic"),
        "{failure}"
    );
}

#[tokio::test]
async fn ledger_recovery_continues_after_guest_execution_is_poisoned() {
    let retired = retire_after(Fault::PoisonedInstance).await;
    assert_eq!(retired.commands, COMMANDS);
    assert_eq!(retired.live_instances, 0);
    assert_eq!(retired.outcome, Retirement::Clean);
}

#[tokio::test]
async fn ledger_recovery_continues_after_an_entry_constructor_panics() {
    let retired = retire_after(Fault::RecoveryConstructorPanic).await;
    assert_eq!(retired.commands, ["ask", "context", "echo"]);
    assert_eq!(retired.live_instances, 0);
    let failure = retired.failure();
    assert!(
        failure.starts_with("cannot recover guest command generation ")
            && failure.ends_with("recovery panicked: injected recovery constructor panic"),
        "{failure}"
    );
}

#[tokio::test]
async fn ledger_recovery_continues_after_an_entry_future_panics() {
    let retired = retire_after(Fault::RecoveryPanic).await;
    assert_eq!(retired.commands, ["ask", "context", "echo"]);
    assert_eq!(retired.live_instances, 0);
    let failure = retired.failure();
    assert!(
        failure.ends_with("recovery panicked: injected recovery panic"),
        "{failure}"
    );
}

/// Early-close inverses: `echo` waits for `release`, `ask` fails, `context`
/// panics, and `operation` is never closed early.
fn early_close_service(
    release: &Arc<tokio::sync::Notify>,
    retired: &Arc<Mutex<Vec<String>>>,
) -> HumanCommandsService {
    let release = Arc::clone(release);
    let retired = Arc::clone(retired);
    let generations = Arc::new(AtomicU64::new(0));
    HumanCommandsService::new(move |_, _, _, descriptor, _, _, _, _| {
        let generation = generations.fetch_add(1, Ordering::SeqCst) + 1;
        let name = descriptor.name;
        let release = Arc::clone(&release);
        let retired = Arc::clone(&retired);
        Ok(if name == "context" {
            HumanCommandRegistration::new(generation, panicking_constructor)
        } else if name == "ask" {
            HumanCommandRegistration::new(generation, move || async move {
                retired.lock().unwrap().push(name);
                Err("injected early-close failure".to_string())
            })
        } else {
            HumanCommandRegistration::new(generation, move || async move {
                if name == "echo" {
                    release.notified().await;
                }
                retired.lock().unwrap().push(name);
                Ok(())
            })
        })
    })
}

fn endpoint(component: &GuestComponent) -> driver::Endpoint {
    component
        .instance
        .lock()
        .unwrap()
        .as_ref()
        .expect("activated guest execution")
        .endpoint
        .clone()
}

/// Closes these command registrations the way a guest drop does: inside the
/// live store, through their owned registration and the store's retirements.
async fn close_early(component: &GuestComponent, names: &'static [&'static str]) {
    endpoint(component)
        .call(
            driver::Invocation {
                point: "early-close",
                ..Default::default()
            },
            move |_, accessor, _| {
                Box::pin(async move {
                    accessor.with(|mut access| {
                        let store = access.get();
                        let ledger = Arc::clone(&store.activation().recovery_ledger);
                        let reps = store
                            .commands
                            .iter()
                            .filter(|(_, command)| names.contains(&command.name.as_str()))
                            .map(|(rep, _)| *rep)
                            .collect::<Vec<_>>();
                        assert_eq!(reps.len(), names.len());
                        for rep in reps {
                            let closing = &mut store.commands.get_mut(&rep).unwrap().closing;
                            let (completion, started) =
                                closing.begin_close(&ledger, Some("missing")).unwrap();
                            assert!(started);
                            assert!(
                                !closing.begin_close(&ledger, Some("missing")).unwrap().1,
                                "early close starts once"
                            );
                            store.track_retirement(completion);
                        }
                    });
                    Ok(Ok(()))
                })
            },
        )
        .await
        .unwrap();
}

async fn retire_with_pending_early_close(panic: bool) -> (Vec<String>, Retirement, usize) {
    let release = Arc::new(tokio::sync::Notify::new());
    let retired = Arc::new(Mutex::new(Vec::new()));
    let guest = mount_command_guest(early_close_service(&release, &retired)).await;
    close_early(&guest.component, &["echo", "ask", "context"]).await;
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while !retired.lock().unwrap().iter().any(|name| name == "ask") {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the failing early close completes before retirement");
    if panic {
        let call = endpoint(&guest.component)
            .call(
                driver::Invocation {
                    point: "panic",
                    ..Default::default()
                },
                |_, _, _| {
                    Box::pin(std::future::poll_fn(
                        |_| -> std::task::Poll<wasmtime::Result<Result<(), String>>> {
                            panic!("injected guest execution panic")
                        },
                    ))
                },
            )
            .await;
        assert!(call.is_err());
    }

    let mount = guest.mount;
    let mut retirement = tokio::spawn(async move { mount.retire().await });
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(200), &mut retirement)
            .await
            .is_err(),
        "recovery must own and await the pending early-close inverse"
    );
    release.notify_one();
    let outcome = tokio::time::timeout(std::time::Duration::from_secs(5), retirement)
        .await
        .expect("recovery settles once the early close finishes")
        .unwrap();
    let mut names = retired.lock().unwrap().clone();
    names.sort_unstable();
    let live_instances = guest.runtime.live_instance_count();
    assert_eq!(guest.context.shutdown().await, Retirement::Clean);
    (names, outcome, live_instances)
}

fn single_failure(outcome: &Retirement) -> String {
    let Retirement::Failed(failures) = outcome else {
        panic!("expected failed recovery, got {outcome:?}");
    };
    assert_eq!(failures.len(), 1, "{failures:?}");
    assert_eq!(failures[0].stage(), DiagnosticStage::Recovery);
    failures[0].message().to_owned()
}

#[tokio::test]
async fn ordinary_stop_awaits_early_close_cleanup_and_keeps_its_errors() {
    let (retired, outcome, live_instances) = retire_with_pending_early_close(false).await;
    assert_eq!(retired, ["ask", "echo", "operation"]);
    assert_eq!(live_instances, 0);
    let failure = single_failure(&outcome);
    assert!(
        failure.contains("injected early-close failure")
            && failure.contains("recovery panicked: injected recovery constructor panic")
            && !failure.contains("guest execution task failed"),
        "{failure}"
    );
}

#[tokio::test]
async fn guest_execution_panic_does_not_abort_early_close_cleanup() {
    let (retired, outcome, live_instances) = retire_with_pending_early_close(true).await;
    assert_eq!(retired, ["ask", "echo", "operation"]);
    assert_eq!(live_instances, 0);
    let failure = single_failure(&outcome);
    assert!(
        failure.contains("guest execution task failed")
            && failure.contains("injected guest execution panic")
            && failure.contains("injected early-close failure")
            && failure.contains("recovery panicked: injected recovery constructor panic"),
        "{failure}"
    );
}

struct ToolCatalogAttachment(crate::ToolCatalogService);

#[async_trait]
impl Component for ToolCatalogAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(TOOL_CATALOG_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope.provide(TOOL_CATALOG_SERVICE, self.0.clone()).await?;
        Ok(())
    }
}

fn held_suppressions(catalog: &mimir_tools::ToolCatalog) -> String {
    let debug = format!("{catalog:?}");
    debug
        .split(", ")
        .find(|field| field.starts_with("suppressions: "))
        .expect("the catalog reports its suppressions")
        .to_owned()
}

#[tokio::test]
async fn initializer_early_close_is_recovered_when_instantiation_traps() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let package = crate::carrier_tests::package(
        temp.path(),
        "com.example.initializer-early-close",
        &crate::carrier_tests::component(include_str!(
            "../carrier_tests/testdata/initializer_early_close_component.wat"
        )),
    );
    let component = Arc::new(runtime.compile(&package).unwrap().instantiate().unwrap());
    let catalog = mimir_tools::ToolCatalog::new();
    let context = Context::new();
    context
        .mount(Arc::new(crate::FoundationHost::new(
            temp.path().join("storage"),
            Frontend::Headless,
            "session",
            temp.path(),
            mimir_tools::prompt_context::PromptContextRegistry::new(),
        )))
        .await
        .unwrap();
    context
        .mount(Arc::new(ToolCatalogAttachment(
            crate::ToolCatalogService::new(catalog.clone(), |_, _, _, _| {
                Err("the fixture publishes no tools".to_string())
            }),
        )))
        .await
        .unwrap();

    let mount = context.mount(component.clone()).await.unwrap();
    let failure = mount
        .failure()
        .await
        .expect("a trapping initializer fails its activation");
    assert!(
        failure.iter().any(|diagnostic| {
            diagnostic.stage() == DiagnosticStage::Activation
                && diagnostic.message().contains("instantiation failed")
        }),
        "{failure:?}"
    );
    assert!(component.instance.lock().unwrap().is_none());
    assert_eq!(runtime.live_instance_count(), 0);
    assert_eq!(
        held_suppressions(&catalog),
        "suppressions: 0",
        "the suppression closed early by the initializer must be withdrawn"
    );
    assert_eq!(mount.retire().await, Retirement::Clean);
    assert_eq!(context.shutdown().await, Retirement::Clean);
}
