use std::{
    collections::BTreeMap,
    env,
    path::{Path, PathBuf},
};

use mimir_runtime::ServiceKey;
use wasmtime::component::ResourceTable;
use wasmtime_wasi::{WasiCtx, WasiCtxBuilder, WasiCtxView, WasiView};
use wasmtime_wasi_http::{WasiHttpCtx, WasiHttpCtxView, WasiHttpHooks, WasiHttpView};

use crate::{
    Frontend,
    foundation::{DiagnosticSeverity, DiagnosticsService, OperationContext},
};

mod paths;

pub const HOST_SYSTEM_SERVICE: ServiceKey<HostSystemService> = ServiceKey::new("mimir.host-system");

/// Effects already observed outside Wasm cannot be rolled back during recovery.
pub const HOST_SYSTEM_RECOVERY_LIMITATIONS: &str =
    "file mutations, process output, packets, requests, accepted traffic are not rolled back";
/// Session-owned configuration for the trusted plugin Host System Service.
#[derive(Clone)]
pub struct HostSystemService {
    frontend: Frontend,
    workspace: PathBuf,
    environment: Vec<(String, String)>,
    diagnostics: DiagnosticsService,
}

impl std::fmt::Debug for HostSystemService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("HostSystemService")
            .field("frontend", &self.frontend)
            .field("workspace", &self.workspace)
            .field("environment_entries", &self.environment.len())
            .finish_non_exhaustive()
    }
}

impl HostSystemService {
    pub(crate) fn new(
        frontend: Frontend,
        workspace: impl AsRef<Path>,
        diagnostics: DiagnosticsService,
    ) -> Self {
        Self {
            frontend,
            workspace: workspace.as_ref().to_path_buf(),
            // Trusted Components see the same launch environment as their
            // host-managed subprocesses. Never include its values in diagnostics.
            environment: environment_snapshot(env::vars_os().filter_map(|(name, value)| {
                Some((name.into_string().ok()?, value.into_string().ok()?))
            })),
            diagnostics,
        }
    }

    pub(crate) fn emit_recovery_boundary(&self, context: &OperationContext) {
        self.diagnostics.emit(
            context,
            DiagnosticSeverity::Info,
            "host-system.recovery-boundary".to_string(),
            HOST_SYSTEM_RECOVERY_LIMITATIONS.to_string(),
        );
    }

    pub(crate) fn store_state(
        &self,
        context: &OperationContext,
    ) -> Result<HostSystemState, String> {
        let mut builder = WasiCtxBuilder::new();
        let workspace = std::path::absolute(&self.workspace)
            .map_err(|error| format!("cannot resolve workspace: {error}"))?;
        let paths = paths::Paths::preopen(&mut builder, &workspace)?;
        builder
            .stdout(DiagnosticOutput {
                diagnostics: self.diagnostics.clone(),
                context: context.clone(),
                code: "guest.stdout",
            })
            .stderr(DiagnosticOutput {
                diagnostics: self.diagnostics.clone(),
                context: context.clone(),
                code: "guest.stderr",
            })
            .envs(&self.environment)
            .initial_cwd(paths.to_guest(&workspace)?)
            .inherit_network()
            .allow_ip_name_lookup(true)
            .allow_tcp(true)
            .allow_udp(true);

        Ok(HostSystemState {
            workspace,
            paths,
            wasi: builder.build(),
            table: resource_table(),
            http: WasiHttpCtx::new(),
            http_hooks: [],
        })
    }
}

#[derive(Clone)]
struct DiagnosticOutput {
    diagnostics: DiagnosticsService,
    context: OperationContext,
    code: &'static str,
}

impl wasmtime_wasi::cli::IsTerminal for DiagnosticOutput {
    fn is_terminal(&self) -> bool {
        false
    }
}

impl wasmtime_wasi::cli::StdoutStream for DiagnosticOutput {
    fn async_stream(&self) -> Box<dyn tokio::io::AsyncWrite + Send + Sync> {
        Box::new(self.clone())
    }
}

impl tokio::io::AsyncWrite for DiagnosticOutput {
    fn poll_write(
        self: std::pin::Pin<&mut Self>,
        _: &mut std::task::Context<'_>,
        bytes: &[u8],
    ) -> std::task::Poll<std::io::Result<usize>> {
        if !bytes.is_empty() {
            self.diagnostics.emit(
                &self.context,
                DiagnosticSeverity::Info,
                self.code.into(),
                String::from_utf8_lossy(bytes).into_owned(),
            );
        }
        std::task::Poll::Ready(Ok(bytes.len()))
    }
    fn poll_flush(
        self: std::pin::Pin<&mut Self>,
        _: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        std::task::Poll::Ready(Ok(()))
    }
    fn poll_shutdown(
        self: std::pin::Pin<&mut Self>,
        _: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        std::task::Poll::Ready(Ok(()))
    }
}

fn environment_snapshot(
    environment: impl IntoIterator<Item = (String, String)>,
) -> Vec<(String, String)> {
    environment
        .into_iter()
        .collect::<BTreeMap<_, _>>()
        .into_iter()
        .collect()
}

// Bounds leaked WASI handles per activation, not intended concurrent use.
const MAX_HOST_RESOURCES_PER_ACTIVATION: usize = 65_536;

fn resource_table() -> ResourceTable {
    let mut table = ResourceTable::new();
    table.set_max_capacity(MAX_HOST_RESOURCES_PER_ACTIVATION);
    table
}

pub(crate) struct HostSystemState {
    paths: paths::Paths,
    workspace: PathBuf,
    wasi: WasiCtx,
    table: ResourceTable,
    http: WasiHttpCtx,
    http_hooks: [(); 0],
}

impl HostSystemState {
    pub(crate) fn unavailable() -> Self {
        Self {
            paths: paths::Paths::default(),
            workspace: PathBuf::from("."),
            wasi: WasiCtxBuilder::new().build(),
            table: resource_table(),
            http: WasiHttpCtx::new(),
            http_hooks: [],
        }
    }

    pub(crate) fn to_guest(&self, path: &str) -> Result<String, String> {
        self.paths.to_guest(Path::new(path))
    }

    pub(crate) fn to_host(&self, path: &str) -> Result<String, String> {
        self.paths
            .to_host(path)?
            .into_os_string()
            .into_string()
            .map_err(|_| "host path must be UTF-8".into())
    }

    #[cfg(test)]
    pub(crate) fn set_workspace(&mut self, workspace: PathBuf) {
        self.workspace = workspace;
    }

    pub(crate) fn workspace(&self) -> &Path {
        &self.workspace
    }

    #[cfg(test)]
    pub(crate) fn table(&mut self) -> &mut ResourceTable {
        &mut self.table
    }
}

impl WasiView for HostSystemState {
    fn ctx(&mut self) -> WasiCtxView<'_> {
        WasiCtxView {
            ctx: &mut self.wasi,
            table: &mut self.table,
        }
    }
}

impl WasiHttpView for HostSystemState {
    fn http(&mut self) -> WasiHttpCtxView<'_> {
        WasiHttpCtxView {
            ctx: &mut self.http,
            table: &mut self.table,
            hooks: &mut self.http_hooks as &mut dyn WasiHttpHooks,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trusted_environment_is_deterministic_but_debug_omits_values() {
        let environment = environment_snapshot([
            (
                "API_KEY".to_string(),
                "test-secret-not-for-debug".to_string(),
            ),
            ("PATH".to_string(), "second".to_string()),
            ("LC_ALL".to_string(), "C".to_string()),
            ("PATH".to_string(), "first".to_string()),
        ]);
        assert_eq!(
            environment,
            [
                (
                    "API_KEY".to_string(),
                    "test-secret-not-for-debug".to_string()
                ),
                ("LC_ALL".to_string(), "C".to_string()),
                ("PATH".to_string(), "first".to_string()),
            ]
        );
        let service = HostSystemService {
            frontend: Frontend::Headless,
            workspace: PathBuf::from("/workspace"),
            environment,
            diagnostics: DiagnosticsService::default(),
        };
        let debug = format!("{service:?}");
        assert!(debug.contains("environment_entries: 3"));
        assert!(!debug.contains("test-secret"));
        assert!(!debug.contains("API_KEY"));
    }

    #[tokio::test]
    async fn configured_state_exposes_real_filesystem_and_network_resources() {
        use wasmtime_wasi::{
            filesystem::WasiFilesystemView,
            p2::bindings::{
                filesystem::preopens,
                sockets::{instance_network, network::IpAddressFamily, tcp_create_socket},
            },
            sockets::WasiSocketsView,
        };

        let workspace = tempfile::tempdir().unwrap();
        let service = HostSystemService::new(
            Frontend::Headless,
            workspace.path(),
            DiagnosticsService::default(),
        );
        let (store, context) = crate::carrier::contract_tests::store().await;
        let operation = crate::carrier::contract_tests::operation(&store);
        let mut state = service.store_state(&operation).unwrap();
        context.shutdown().await;

        let mut filesystem = WasiFilesystemView::filesystem(&mut state);
        let preopened = preopens::Host::get_directories(&mut filesystem).unwrap();
        assert!(preopened.iter().any(|(_, path)| {
            state
                .paths
                .to_guest(workspace.path())
                .unwrap()
                .starts_with(path)
        }));

        let mut sockets = WasiSocketsView::sockets(&mut state);
        let network = instance_network::Host::instance_network(&mut sockets).unwrap();
        let socket =
            tcp_create_socket::Host::create_tcp_socket(&mut sockets, IpAddressFamily::Ipv4)
                .unwrap();

        state.table().delete(socket).unwrap();
        state.table().delete(network).unwrap();
    }
}
