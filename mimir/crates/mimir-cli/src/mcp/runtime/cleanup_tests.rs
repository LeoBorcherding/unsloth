//! RMCP cleanup completion, including its real stdio transport, remains owned after timeout.
use super::*;
use crate::runtime::{RuntimeHost, SessionFrontend, SessionHost, controller::SessionController};
use rmcp::{
    service::{RxJsonRpcMessage, TxJsonRpcMessage},
    transport::Transport,
};
use serde_json::json;

const SCRIPT: &str = r"
import json, sys
for line in sys.stdin:
    request = json.loads(line)
    if 'id' in request:
        result = {'protocolVersion':'2025-03-26', 'capabilities':{}, 'serverInfo':{'name':'cleanup-fixture','version':'1'}}
        print(json.dumps({'jsonrpc':'2.0','id':request['id'],'result':result}), flush=True)
";

#[derive(Default)]
struct Gate {
    started: CancellationToken,
    release: CancellationToken,
    settled: CancellationToken,
}

/// Gate the actual RMCP transport close, not a synthetic replacement for the
/// `RunningService` or its task. Its stdio child remains alive until close proceeds.
struct GatedStdio {
    inner: TokioChildProcess,
    gate: Arc<Gate>,
}

impl Transport<RoleClient> for GatedStdio {
    type Error = std::io::Error;

    fn send(
        &mut self,
        message: TxJsonRpcMessage<RoleClient>,
    ) -> impl Future<Output = Result<(), Self::Error>> + Send + 'static {
        self.inner.send(message)
    }

    async fn receive(&mut self) -> Option<RxJsonRpcMessage<RoleClient>> {
        self.inner.receive().await
    }

    async fn close(&mut self) -> Result<(), Self::Error> {
        self.gate.started.cancel();
        self.gate.release.cancelled().await;
        let result = self.inner.close().await;
        self.gate.settled.cancel();
        result
    }
}

struct Fixture {
    controller: Arc<SessionController>,
    original: Arc<ServerState>,
    gate: Arc<Gate>,
    temp: tempfile::TempDir,
}

impl Fixture {
    async fn new() -> Self {
        let temp = tempfile::tempdir().unwrap();
        let agent = temp.path().join("agent");
        std::fs::create_dir_all(&agent).unwrap();
        save(&agent, SCRIPT);
        let mut config = crate::session::SessionConfig::with_id(temp.path(), "cleanup-authority");
        config.agent_dir = agent;
        config.dir = temp.path().join("sessions");
        config.project_trusted = true;
        let runtime = RuntimeHost::new(
            crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
            SessionFrontend::Headless,
        );
        let mut host = SessionHost::for_test(config.clone());
        host.mcp = McpRuntime::load_for_session(&config.agent_dir, &config.cwd, true, vec![])
            .unwrap()
            .0;
        let original = host.mcp.server("controlled").unwrap();
        let mut command = tokio::process::Command::new("python3");
        command.args(["-u", "-c", SCRIPT]);
        let inner = TokioChildProcess::new(command).unwrap();
        let gate = Arc::new(Gate::default());
        let progress: ProgressTargets = Arc::default();
        let running = ClientEvents::new(original.tools.clone(), progress.clone())
            .serve(GatedStdio {
                inner,
                gate: gate.clone(),
            })
            .await
            .unwrap();
        *original.connection.lock().await = Some(Arc::new(Connected::new(running, progress, None)));
        let controller = Arc::new(SessionController::new(
            runtime,
            host,
            Arc::new(Mutex::new(CancellationToken::new())),
        ));
        controller.hold_lease(
            mimir_memory::SessionLease::try_acquire(&config.dir, &config.id)
                .unwrap()
                .unwrap(),
        );
        Self {
            controller,
            original,
            gate,
            temp,
        }
    }

    fn assert_lease_held(&self) {
        assert!(
            mimir_memory::SessionLease::try_acquire(
                &self.temp.path().join("sessions"),
                "cleanup-authority"
            )
            .unwrap()
            .is_none()
        );
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.gate.release.cancel();
    }
}

fn save(agent: &std::path::Path, script: &str) {
    std::fs::write(
        agent.join("mcp.json"),
        json!({"mcpServers":{"controlled":{
            "command":"python3","args":["-u","-c",script]
        }}})
        .to_string(),
    )
    .unwrap();
}

#[tokio::test]
async fn delayed_native_cleanup_blocks_configured_replacement_until_joined() {
    let fixture = Fixture::new().await;
    save(
        &fixture.temp.path().join("agent"),
        &format!("{SCRIPT}\n# new saved generation"),
    );
    let diagnostics = fixture.controller.mcp.reload().await;
    assert!(fixture.gate.started.is_cancelled());
    assert!(!fixture.gate.settled.is_cancelled());
    assert!(
        !diagnostics.is_empty(),
        "RMCP timeout is not completed cleanup"
    );
    assert!(
        Arc::ptr_eq(
            &fixture.original,
            &fixture.controller.mcp.server("controlled").unwrap()
        ),
        "the configured generation must not be replaced before cleanup settles"
    );
    assert!(
        fixture
            .controller
            .mcp
            .management_snapshot()
            .unwrap()
            .cleanup_pending
    );
    fixture.assert_lease_held();
    fixture.gate.release.cancel();
    assert!(fixture.controller.mcp.reload().await.is_empty());
    assert!(fixture.gate.settled.is_cancelled());
    let replacement = fixture.controller.mcp.server("controlled").unwrap();
    assert!(!Arc::ptr_eq(&fixture.original, &replacement));
    replacement
        .connect_with_deadline(&CancellationToken::new(), None, true)
        .await
        .unwrap();
    fixture.controller.shutdown().await.unwrap();
}

#[tokio::test]
async fn delayed_native_cleanup_retains_lease_after_cancelled_close_waiter() {
    let fixture = Fixture::new().await;
    let client = fixture.original.connection.lock().await.clone().unwrap();
    let closing = tokio::spawn(async move { client.close().await });
    fixture.gate.started.cancelled().await;
    closing.abort();
    assert!(closing.await.unwrap_err().is_cancelled());
    assert!(fixture.original.connected().await.is_none());
    assert!(
        fixture
            .original
            .connect_with_deadline(&CancellationToken::new(), None, true)
            .await
            .is_err(),
        "retrying connect must join unfinished cleanup, not discard its closed peer"
    );
    assert!(fixture.original.connection.lock().await.is_some());
    let outcome = fixture.controller.shutdown().await;
    assert!(
        outcome.is_err(),
        "cancelled close cannot discard the unfinished RMCP task and release the lease"
    );
    assert!(!fixture.gate.settled.is_cancelled());
    fixture.assert_lease_held();
    fixture.gate.release.cancel();
    tokio::time::timeout(Duration::from_secs(3), fixture.controller.shutdown())
        .await
        .unwrap()
        .unwrap();
    assert!(fixture.gate.settled.is_cancelled());
    assert!(
        mimir_memory::SessionLease::try_acquire(
            &fixture.temp.path().join("sessions"),
            "cleanup-authority"
        )
        .unwrap()
        .is_some()
    );
}
