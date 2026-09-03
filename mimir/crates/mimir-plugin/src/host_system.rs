use std::{
    collections::BTreeMap,
    env,
    path::{Path, PathBuf},
};

use mimir_runtime::ServiceKey;
use wasmtime::component::ResourceTable;
use wasmtime_wasi::{FsPerms, WasiCtx, WasiCtxBuilder, WasiCtxView, WasiView};
use wasmtime_wasi_http::{WasiHttpCtx, WasiHttpCtxView, WasiHttpHooks, WasiHttpView};

use crate::{
    Frontend,
    foundation::{DiagnosticSeverity, DiagnosticsService, OperationContext},
};

pub const HOST_SYSTEM_SERVICE: ServiceKey<HostSystemService> = ServiceKey::new("mimir.host-system");

/// Effects already observed outside Wasm cannot be rolled back during recovery.
pub const HOST_SYSTEM_RECOVERY_LIMITATIONS: &str = "file mutations, process output, packets, requests, accepted traffic, and handed-off processes are not rolled back; a handed-off process has no rediscovery or later control guarantee";
/// Session-owned configuration for the trusted plugin Host System Service.
#[derive(Clone, Debug)]
pub struct HostSystemService {
    frontend: Frontend,
    workspace: PathBuf,
    environment: Vec<(String, String)>,
    diagnostics: DiagnosticsService,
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
            environment: sanitized_environment(),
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

    pub(crate) fn store_state(&self) -> Result<HostSystemState, String> {
        let mut builder = WasiCtxBuilder::new();
        builder
            .allow_blocking_current_thread(true)
            .envs(&self.environment)
            .initial_cwd(self.workspace.to_string_lossy())
            .inherit_network()
            .allow_ip_name_lookup(true)
            .allow_tcp(true)
            .allow_udp(true);

        #[cfg(unix)]
        builder
            .preopened_dir("/", "/", FsPerms::ReadWrite)
            .map_err(|error| format!("cannot preopen host filesystem root: {error}"))?;
        #[cfg(not(unix))]
        builder
            .preopened_dir(&self.workspace, ".", FsPerms::ReadWrite)
            .map_err(|error| format!("cannot preopen workspace: {error}"))?;

        Ok(HostSystemState {
            frontend: self.frontend,

            workspace: self.workspace.clone(),
            wasi: builder.build(),
            table: resource_table(),
            http: WasiHttpCtx::new(),
            http_hooks: [],
        })
    }
}

fn sanitized_environment() -> Vec<(String, String)> {
    sanitize_environment(
        env::vars_os().filter_map(|(name, value)| {
            Some((name.into_string().ok()?, value.into_string().ok()?))
        }),
    )
}

fn sanitize_environment(
    environment: impl IntoIterator<Item = (String, String)>,
) -> Vec<(String, String)> {
    const ALLOWED: [&str; 11] = [
        "HOME", "LANG", "LOGNAME", "PATH", "SHELL", "TEMP", "TERM", "TMP", "TMPDIR", "USER",
        "USERNAME",
    ];

    environment
        .into_iter()
        .filter(|(name, _)| ALLOWED.contains(&name.as_str()) || name.starts_with("LC_"))
        .collect::<BTreeMap<_, _>>()
        .into_iter()
        .collect()
}

const MAX_HOST_RESOURCES_PER_ACTIVATION: usize = 4_096;

fn resource_table() -> ResourceTable {
    let mut table = ResourceTable::new();
    table.set_max_capacity(MAX_HOST_RESOURCES_PER_ACTIVATION);
    table
}

pub(crate) struct HostSystemState {
    pub(crate) frontend: Frontend,

    workspace: PathBuf,
    wasi: WasiCtx,
    table: ResourceTable,
    http: WasiHttpCtx,
    http_hooks: [(); 0],
}

impl HostSystemState {
    pub(crate) fn unavailable(frontend: Frontend) -> Self {
        Self {
            frontend,

            workspace: PathBuf::from("."),
            wasi: WasiCtxBuilder::new().build(),
            table: resource_table(),
            http: WasiHttpCtx::new(),
            http_hooks: [],
        }
    }

    #[cfg(test)]
    pub(crate) fn set_workspace(&mut self, workspace: PathBuf) {
        self.workspace = workspace;
    }

    pub(crate) fn workspace(&self) -> &Path {
        &self.workspace
    }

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
    fn environment_view_is_deterministic_and_omits_credentials() {
        let environment = sanitize_environment([
            ("API_KEY".to_string(), "secret".to_string()),
            ("PATH".to_string(), "second".to_string()),
            ("LC_ALL".to_string(), "C".to_string()),
            ("PATH".to_string(), "first".to_string()),
            ("TOKEN".to_string(), "secret".to_string()),
        ]);
        assert_eq!(
            environment,
            [
                ("LC_ALL".to_string(), "C".to_string()),
                ("PATH".to_string(), "first".to_string()),
            ]
        );
    }

    #[test]
    fn configured_state_exposes_real_filesystem_and_network_resources() {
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
        let mut state = service.store_state().unwrap();

        let mut filesystem = WasiFilesystemView::filesystem(&mut state);
        let preopened = preopens::Host::get_directories(&mut filesystem).unwrap();
        assert!(preopened.iter().any(|(_, path)| path == "/" || path == "."));
        drop(filesystem);

        let mut sockets = WasiSocketsView::sockets(&mut state);
        let network = instance_network::Host::instance_network(&mut sockets).unwrap();
        let socket =
            tcp_create_socket::Host::create_tcp_socket(&mut sockets, IpAddressFamily::Ipv4)
                .unwrap();
        drop(sockets);

        state.table().delete(socket).unwrap();
        state.table().delete(network).unwrap();
    }
}
