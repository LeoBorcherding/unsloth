mod attachments;
#[cfg(test)]
mod cleanup_tests;
mod http;
mod management;

pub(crate) use management::{McpManagementSnapshot, McpManagementSource};

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::future::Future;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use process_wrap::tokio::CommandWrap;
#[cfg(windows)]
use process_wrap::tokio::JobObject;
#[cfg(unix)]
use process_wrap::tokio::ProcessGroup;
use reqwest::header::{HeaderName, HeaderValue};
use rmcp::model::{
    CallToolRequest, CallToolRequestParams, CallToolResult, ClientRequest, GetPromptRequest,
    GetPromptRequestParams, ListPromptsRequest, ListResourceTemplatesRequest,
    ListResourceTemplatesResult, ListResourcesRequest, ListResourcesResult, ListToolsRequest,
    ListToolsResult, PaginatedRequestParams, ProgressNotificationParam, ProgressToken,
    ReadResourceRequest, ReadResourceRequestParams, ReadResourceResult, ServerResult,
    SubscribeRequest, SubscribeRequestParams, Tool, UnsubscribeRequest, UnsubscribeRequestParams,
};
use rmcp::service::{NotificationContext, PeerRequestOptions, RunningService};
use rmcp::transport::{
    StreamableHttpClientTransport, TokioChildProcess,
    streamable_http_client::StreamableHttpClientTransportConfig, which_command,
};
use rmcp::{ClientHandler, RoleClient, ServiceExt};
use serde_json::{Map, Value};
use tokio::io::AsyncReadExt as _;
use tokio_util::sync::CancellationToken;

use super::config::{self, ConfigSource, ServerConfig, SessionMcpServer, TransportConfig};

const FAILURE_COOLDOWN: Duration = Duration::from_secs(5);
const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_DISCOVERY_PAGES: usize = 100;
const MAX_DISCOVERED_TOOLS: usize = 10_000;
const MAX_SERVER_INSTRUCTIONS_CHARS: usize = 4_000;
const MAX_PROGRESS_MESSAGE_CHARS: usize = 500;
const MAX_LIFECYCLE_CONCURRENCY: usize = 8;
const RECONNECT_ALL_TIMEOUT: Duration = Duration::from_mins(1);
const SHUTDOWN_ALL_TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpConnectionState {
    Disconnected,
    Connecting,
    Connected,
    Failed,
}

impl McpConnectionState {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Disconnected => "disconnected",
            Self::Connecting => "connecting",
            Self::Connected => "connected",
            Self::Failed => "failed",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpServerStatus {
    pub(crate) name: String,
    pub(crate) transport: &'static str,
    pub(crate) state: McpConnectionState,
    pub(crate) tool_count: Option<usize>,
    pub(crate) error: Option<String>,
}

#[derive(Debug, Clone)]
pub(crate) struct McpServerSnapshot {
    pub(crate) name: String,
    pub(crate) connected: bool,
    pub(crate) capabilities: Option<rmcp::model::ServerCapabilities>,
}

#[derive(Debug)]
pub(crate) struct McpConfigurationGuard<'a> {
    _configuration: tokio::sync::MutexGuard<'a, ()>,
    _requests: tokio::sync::OwnedRwLockWriteGuard<()>,
}

#[derive(Clone)]
pub(crate) struct McpRuntime {
    inner: Arc<RuntimeInner>,
}

impl std::fmt::Debug for McpRuntime {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names = self.configured_names();
        formatter
            .debug_struct("McpRuntime")
            .field("configured_servers", &names)
            .finish_non_exhaustive()
    }
}

struct RuntimeInner {
    source: Option<ConfigSource>,
    session_servers: RwLock<BTreeMap<String, ServerConfig>>,
    owned_servers: RwLock<BTreeMap<String, Vec<String>>>,
    closed: AtomicBool,
    configuration: crate::runtime::activity::OperationBoundary,
    activity_epoch: std::sync::atomic::AtomicU64,
    active_requests: std::sync::atomic::AtomicUsize,
    // Direct host-service requests are not covered by the tool execution owner.
    // Readers span complete requests; a management writer is reversible admission.
    direct_requests: Arc<tokio::sync::RwLock<()>>,
    servers: RwLock<BTreeMap<String, Arc<ServerState>>>,
    startup: Mutex<Option<StartupConnections>>,
    revisions: Mutex<management::McpRevisions>,
    // Replaced configured generations remain session-owned until cleanup succeeds.
    retiring_servers: RwLock<Vec<Arc<ServerState>>>,
}

struct StartupConnections {
    cancel: CancellationToken,
    task: tokio::task::JoinHandle<()>,
}

impl Default for McpRuntime {
    fn default() -> Self {
        Self::empty()
    }
}

struct McpRequestGuard {
    _requests: tokio::sync::OwnedRwLockReadGuard<()>,
    inner: Arc<RuntimeInner>,
}
impl std::fmt::Debug for McpRequestGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("McpRequestGuard")
    }
}
impl Drop for McpRequestGuard {
    fn drop(&mut self) {
        self.inner.active_requests.fetch_sub(1, Ordering::SeqCst);
    }
}

impl McpRuntime {
    #[must_use]
    pub(crate) fn empty() -> Self {
        Self {
            inner: Arc::new(RuntimeInner {
                source: None,
                session_servers: RwLock::new(BTreeMap::new()),
                owned_servers: RwLock::new(BTreeMap::new()),
                closed: AtomicBool::new(false),
                configuration: crate::runtime::activity::OperationBoundary::default(),
                activity_epoch: std::sync::atomic::AtomicU64::new(0),
                active_requests: std::sync::atomic::AtomicUsize::new(0),
                direct_requests: Arc::new(tokio::sync::RwLock::new(())),
                servers: RwLock::new(BTreeMap::new()),
                startup: Mutex::new(None),
                revisions: Mutex::new(management::McpRevisions::default()),
                retiring_servers: RwLock::new(Vec::new()),
            }),
        }
    }

    #[cfg(test)]
    pub(crate) fn shares_runtime_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    pub(crate) fn load_for_session(
        agent_dir: impl Into<std::path::PathBuf>,
        cwd: impl Into<std::path::PathBuf>,
        project_trusted: bool,
        session_servers: Vec<SessionMcpServer>,
    ) -> Result<(Self, Vec<String>, Vec<String>), String> {
        let source = ConfigSource {
            agent_dir: agent_dir.into(),
            cwd: cwd.into(),
            project_trusted,
        };
        let loaded = config::load(&source);
        let mut servers = loaded.servers;
        let mut session_names = Vec::with_capacity(session_servers.len());
        let mut client_configs = BTreeMap::new();
        for descriptor in session_servers {
            let name = descriptor.name().to_string();
            if servers.contains_key(&name) {
                return Err(format!(
                    "Client MCP server `{name}` collides with configured Mimir MCP"
                ));
            }
            let (name, config) = descriptor.into_config();
            session_names.push(name.clone());
            client_configs.insert(name.clone(), config.clone());
            servers.insert(name, config);
        }
        Ok((
            Self::from_servers(source, servers, client_configs),
            loaded.warnings,
            session_names,
        ))
    }

    fn from_servers(
        source: ConfigSource,
        servers: BTreeMap<String, ServerConfig>,
        session_servers: BTreeMap<String, ServerConfig>,
    ) -> Self {
        let servers = servers
            .into_iter()
            .map(|(name, config)| (name.clone(), Arc::new(ServerState::new(name, config))))
            .collect();
        Self {
            inner: Arc::new(RuntimeInner {
                source: Some(source),
                session_servers: RwLock::new(session_servers),
                owned_servers: RwLock::new(BTreeMap::new()),
                closed: AtomicBool::new(false),
                configuration: crate::runtime::activity::OperationBoundary::default(),
                activity_epoch: std::sync::atomic::AtomicU64::new(0),
                active_requests: std::sync::atomic::AtomicUsize::new(0),
                direct_requests: Arc::new(tokio::sync::RwLock::new(())),
                servers: RwLock::new(servers),
                startup: Mutex::new(None),
                revisions: Mutex::new(management::McpRevisions::default()),
                retiring_servers: RwLock::new(Vec::new()),
            }),
        }
    }

    pub(crate) async fn connect_required(&self, names: &[String]) -> Result<(), String> {
        let servers = names
            .iter()
            .map(|name| self.server(name))
            .collect::<Result<Vec<_>, _>>()?;
        let attempts = servers.into_iter().map(|server| async move {
            let cancel = CancellationToken::new();
            server
                .connect_with_deadline(&cancel, None, true)
                .await
                .map(|_| ())
        });
        for attempt in attempts {
            attempt.await?;
        }
        Ok(())
    }

    #[must_use]
    pub(crate) fn configured_names(&self) -> BTreeSet<String> {
        read_lock(&self.inner.servers).keys().cloned().collect()
    }

    /// Configured/client servers, excluding transient SDK `attach_mcp` grants.
    /// Grant ownership is explicit; server names do not identify plugins.
    pub(crate) fn standalone_names(&self) -> BTreeSet<String> {
        let servers = read_lock(&self.inner.servers);
        let owners = read_lock(&self.inner.owned_servers);
        let owned = owners.values().flatten().collect::<BTreeSet<_>>();
        servers
            .keys()
            .filter(|name| !owned.contains(name))
            .cloned()
            .collect()
    }

    pub(crate) fn status(&self) -> Vec<McpServerStatus> {
        let servers = read_lock(&self.inner.servers)
            .values()
            .cloned()
            .collect::<Vec<_>>();
        servers.into_iter().map(|server| server.status()).collect()
    }

    pub(crate) fn start_connecting(&self) {
        let servers = read_lock(&self.inner.servers)
            .values()
            .cloned()
            .collect::<Vec<_>>();
        if servers.is_empty() {
            return;
        }
        let mut startup = lock(&self.inner.startup);
        if startup
            .as_ref()
            .is_some_and(|connections| !connections.task.is_finished())
        {
            return;
        }
        if let Some(previous) = startup.take() {
            previous.cancel.cancel();
        }
        let Ok(admission) = self.admit_direct_request() else {
            return;
        };
        let cancel = CancellationToken::new();
        let connection_cancel = cancel.clone();
        let task = tokio::spawn(async move {
            let _admission = admission;
            connect_all(servers, connection_cancel).await;
        });
        *startup = Some(StartupConnections { cancel, task });
    }

    pub(crate) async fn reload(&self) -> Vec<String> {
        let _configuration = self.inner.configuration.lock().await;
        let clients = read_lock(&self.inner.session_servers).clone();
        self.reconfigure(clients, true)
            .await
            .unwrap_or_else(|error| vec![error])
    }

    /// Explicit Settings apply awaits configured connection attempts. Independent
    /// session and SDK grants are retained unchanged, never reconnected here.
    pub(crate) async fn apply_configured(
        &self,
        context: &mimir_tools::ToolContext,
    ) -> Result<Vec<String>, String> {
        // Caller holds try_management_guard through the entire native operation.
        let clients = read_lock(&self.inner.session_servers).clone();
        let mut diagnostics = self.reconfigure(clients, false).await?;
        let servers = self.configured_servers();
        connect_all(servers.clone(), CancellationToken::new()).await;
        if servers
            .iter()
            .any(|server| server.status().state != McpConnectionState::Connected)
        {
            diagnostics.push("Configured MCP connection failed; check the saved definition and retry reconnect (transport details redacted)".into());
        }
        if !discover_configured_tools(servers, context).await {
            diagnostics.push("Configured MCP tool discovery failed; reconnect after checking the server (details redacted)".into());
        }
        Ok(diagnostics)
    }

    fn configured_servers(&self) -> Vec<Arc<ServerState>> {
        let sessions = read_lock(&self.inner.session_servers);
        let attachments = read_lock(&self.inner.owned_servers)
            .values()
            .flatten()
            .cloned()
            .collect::<BTreeSet<_>>();
        read_lock(&self.inner.servers)
            .iter()
            .filter(|(name, _)| !sessions.contains_key(*name) && !attachments.contains(*name))
            .map(|(_, server)| server.clone())
            .collect()
    }

    pub(crate) async fn reconnect_configured(
        &self,
        name: Option<&str>,
        context: &mimir_tools::ToolContext,
    ) -> Result<(), String> {
        // Caller holds try_management_guard; configured owners cannot change here.
        let mut servers = self.configured_servers();
        if let Some(name) = name {
            servers.retain(|server| server.name == name);
            if servers.is_empty() {
                return Err("MCP reconnect target is not an applied configured server; apply saved configuration first. Transient servers cannot be reconnected by Settings".into());
            }
        }
        // Each native server has its own bounded deadline and awaited cleanup.
        // Do not drop lifecycle futures at a transport's response timeout.
        let reconnect = reconnect_all(&servers).await;
        let discovered = discover_configured_tools(servers, context).await;
        reconnect?;
        if !discovered {
            return Err("Configured MCP tool discovery failed (details redacted)".into());
        }
        Ok(())
    }

    async fn reconfigure(
        &self,
        clients: BTreeMap<String, ServerConfig>,
        background_connect: bool,
    ) -> Result<Vec<String>, String> {
        if self.inner.closed.load(Ordering::Acquire) {
            return Err("MCP runtime is closing".into());
        }
        // Failed cleanup must settle before another generation can accumulate.
        if !self.retire_configured(Vec::new()).await {
            return Err(
                "Previous configured MCP cleanup is still pending; its session owner is retained"
                    .into(),
            );
        }

        let source = self
            .inner
            .source
            .as_ref()
            .ok_or("This MCP runtime has no configuration source")?;
        let inventory =
            config::inventory::load(&source.agent_dir, &source.cwd, source.project_trusted);
        let installed_revision = self.desired_revision(&inventory);
        let mut loaded = inventory.into_loaded();
        let complete_definitions = loaded.warnings.is_empty();
        for (name, config) in &clients {
            if loaded
                .servers
                .insert(name.clone(), config.clone())
                .is_some()
            {
                return Err(format!(
                    "Client MCP server `{name}` collides with configured Mimir MCP"
                ));
            }
        }
        let current = read_lock(&self.inner.servers).clone();
        // Frontend replacement and configuration reload cannot steal SDK grants.
        for names in read_lock(&self.inner.owned_servers).values() {
            for name in names {
                if loaded.servers.contains_key(name) {
                    return Err("MCP server name conflicts with a live attachment".into());
                }
                loaded
                    .servers
                    .insert(name.clone(), current[name].config.clone());
            }
        }
        let next = loaded
            .servers
            .into_iter()
            .map(|(name, config)| {
                let server = current
                    .get(&name)
                    .filter(|server| {
                        server.config == config && !server.retired.load(Ordering::Acquire)
                    })
                    .cloned()
                    .unwrap_or_else(|| Arc::new(ServerState::new(name.clone(), config)));
                (name, server)
            })
            .collect::<BTreeMap<_, _>>();
        self.stop_connecting().await;
        let removed = current
            .into_iter()
            .filter_map(|(name, server)| {
                (!next
                    .get(&name)
                    .is_some_and(|retained| Arc::ptr_eq(retained, &server)))
                .then_some(server)
            })
            .collect();
        // Do not publish or connect a replacement while an old generation still
        // owns unfinished native cleanup. A failed pass retains its exact owner.
        if !self.retire_configured(removed).await {
            return Err("MCP reload cleanup is still pending; its configured generation is retained until awaited settlement".into());
        }
        *write_lock(&self.inner.servers) = next;
        *write_lock(&self.inner.session_servers) = clients;
        // Bind evidence to the exact loaded snapshot, even if a save occurs
        // while connecting. Invalid partial installs cannot claim a full revision.
        lock(&self.inner.revisions).applied = complete_definitions.then_some(installed_revision);
        if background_connect {
            self.start_connecting();
        }
        Ok(loaded.warnings)
    }

    pub(crate) async fn reconnect(
        &self,
        server: Option<&str>,
    ) -> Result<Vec<McpServerStatus>, String> {
        let servers = if let Some(name) = server {
            vec![self.server(name)?]
        } else {
            read_lock(&self.inner.servers).values().cloned().collect()
        };
        tokio::time::timeout(RECONNECT_ALL_TIMEOUT, reconnect_all(&servers))
            .await
            .map_err(|_| "MCP reconnect exceeded its 60-second deadline".to_string())??;
        Ok(servers.into_iter().map(|server| server.status()).collect())
    }

    /// Permanently seal direct admission, independently of temporary configuration
    /// guards. Transport retirement still belongs to awaited shutdown.
    pub(crate) fn close_admission(&self) {
        self.inner.closed.store(true, Ordering::SeqCst);
    }

    async fn retire_configured(&self, removed: Vec<Arc<ServerState>>) -> bool {
        {
            let mut retained = write_lock(&self.inner.retiring_servers);
            for server in removed {
                server.retired.store(true, Ordering::Release);
                if !retained.iter().any(|current| Arc::ptr_eq(current, &server)) {
                    retained.push(server);
                }
            }
        }
        let servers = read_lock(&self.inner.retiring_servers).clone();
        let settled = Arc::new(AtomicBool::new(true));
        let cleanup = settled.clone();
        // Each connection has bounded awaited native cleanup. A transport-level
        // timeout must not drop a batch of cleanup futures and their owners.
        run_lifecycle_tasks(servers, move |server| {
            let cleanup = cleanup.clone();
            async move {
                if !server.disconnect().await {
                    cleanup.store(false, Ordering::Release);
                }
            }
        })
        .await;
        if settled.load(Ordering::Acquire) {
            write_lock(&self.inner.retiring_servers).clear();
            true
        } else {
            false // exact old generations remain retry-owned by this session
        }
    }

    pub(crate) async fn shutdown(&self) -> bool {
        self.close_admission();
        let _configuration = self.inner.configuration.lock().await;
        let servers = read_lock(&self.inner.servers)
            .values()
            .cloned()
            .collect::<Vec<_>>();
        for server in &servers {
            server.retired.store(true, Ordering::Release);
        }
        self.stop_connecting().await;
        // Each server bounds and awaits its own cleanup. An aggregate timeout
        // would abort the JoinSet after disconnect took its client out of the
        // retained server, losing cleanup authority and allowing an early retry.
        self.retire_configured(servers).await
    }

    async fn stop_connecting(&self) {
        let startup = lock(&self.inner.startup).take();
        if let Some(startup) = startup {
            startup.cancel.cancel();
            let _ = startup.task.await;
        }
    }

    pub(super) fn server_exists(&self, name: &str) -> bool {
        read_lock(&self.inner.servers).contains_key(name)
    }

    pub(crate) fn sanitized_servers(&self) -> Vec<McpServerSnapshot> {
        read_lock(&self.inner.servers)
            .values()
            .map(|server| server.snapshot())
            .collect()
    }

    /// Refuse, rather than cancel or wait for, an active direct MCP request.
    /// Hold across configuration apply/reconnect. Drop reopens admission, but
    /// never clears permanent shutdown. This does not replace lifecycle cleanup.
    pub(crate) fn is_quiescent(&self) -> bool {
        self.inner.active_requests.load(Ordering::SeqCst) == 0
            && !self.inner.closed.load(Ordering::SeqCst)
            && self.inner.configuration.is_idle()
    }

    pub(crate) fn activity_epoch(&self) -> u64 {
        self.inner
            .activity_epoch
            .load(Ordering::SeqCst)
            .saturating_add(self.inner.configuration.activity_epoch())
    }

    pub(crate) fn try_configuration_guard(
        &self,
    ) -> Result<tokio::sync::OwnedRwLockWriteGuard<()>, String> {
        let guard = Arc::clone(&self.inner.direct_requests)
            .try_write_owned()
            .map_err(|_| {
                "MCP requests or configuration work are active; retry when idle".to_string()
            })?;
        if self.inner.closed.load(Ordering::Acquire) {
            return Err("MCP runtime is closing".into());
        }
        Ok(guard)
    }

    pub(crate) fn try_management_guard(
        &self,
    ) -> Result<crate::runtime::activity::OperationGuard<'_>, String> {
        self.inner.configuration.try_lock().map_err(|_| "MCP attachment or configuration work is active; wait for its awaited cleanup before applying".into())
    }

    pub(crate) fn try_retirement_guard(&self) -> Result<McpConfigurationGuard<'_>, String> {
        let configuration = self
            .inner
            .configuration
            .idle_guard()
            .ok_or("MCP configuration work is active")?;
        let requests = self.try_configuration_guard()?;
        Ok(McpConfigurationGuard {
            _configuration: configuration,
            _requests: requests,
        })
    }

    fn admit_direct_request(&self) -> Result<McpRequestGuard, String> {
        let guard = Arc::clone(&self.inner.direct_requests)
            .try_read_owned()
            .map_err(|_| {
                "MCP configuration is being applied; retry after it settles".to_string()
            })?;
        if self.inner.closed.load(Ordering::Acquire) {
            return Err("MCP runtime is closing".into());
        }
        self.inner.active_requests.fetch_add(1, Ordering::SeqCst);
        self.inner.activity_epoch.fetch_add(1, Ordering::SeqCst);
        Ok(McpRequestGuard {
            _requests: guard,
            inner: self.inner.clone(),
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the MCP request dispatcher exhaustively covers protocol operation families"
    )]
    pub(crate) async fn plugin_request(
        &self,
        request: mimir_plugin::McpRequest,
        call_context: mimir_plugin::McpCallContext,
        ctx: mimir_tools::ToolContext,
    ) -> Result<mimir_plugin::McpResponse, String> {
        let _admission = self.admit_direct_request()?;
        ctx.extensions.insert(call_context);
        match request {
            mimir_plugin::McpRequest::ListTools { server, cursor } => {
                let server = self.server(&server)?;
                let client = server.client(&ctx).await?;
                let params = PaginatedRequestParams::default().with_cursor(cursor);
                match server
                    .request(
                        &client,
                        ClientRequest::ListToolsRequest(ListToolsRequest::with_param(params)),
                        &ctx,
                    )
                    .await?
                {
                    ServerResult::ListToolsResult(result) => {
                        plugin_response(result, mimir_plugin::McpResponse::Tools)
                    }
                    _ => Err("MCP server returned an unexpected tools response".to_string()),
                }
            }
            mimir_plugin::McpRequest::CallTool {
                server,
                name,
                arguments,
            } => {
                let arguments = plugin_object(arguments)?;
                plugin_response(
                    self.call_tool(&server, name, arguments, &ctx).await?,
                    mimir_plugin::McpResponse::Tool,
                )
            }
            mimir_plugin::McpRequest::ListResources { server, cursor } => plugin_response(
                self.list_resources(&server, cursor, &ctx).await?,
                mimir_plugin::McpResponse::Resources,
            ),
            mimir_plugin::McpRequest::ListResourceTemplates { server, cursor } => plugin_response(
                self.list_resource_templates(&server, cursor, &ctx).await?,
                mimir_plugin::McpResponse::ResourceTemplates,
            ),
            mimir_plugin::McpRequest::ReadResource { server, uri } => plugin_response(
                self.read_resource(&server, uri, &ctx).await?,
                mimir_plugin::McpResponse::ResourceResult,
            ),
            mimir_plugin::McpRequest::SubscribeResource { server, uri } => {
                self.empty_request(
                    &server,
                    ClientRequest::SubscribeRequest(SubscribeRequest::new(
                        SubscribeRequestParams::new(uri),
                    )),
                    &ctx,
                )
                .await?;
                Ok(mimir_plugin::McpResponse::Subscribed)
            }
            mimir_plugin::McpRequest::UnsubscribeResource { server, uri } => {
                self.empty_request(
                    &server,
                    ClientRequest::UnsubscribeRequest(UnsubscribeRequest::new(
                        UnsubscribeRequestParams::new(uri),
                    )),
                    &ctx,
                )
                .await?;
                Ok(mimir_plugin::McpResponse::Unsubscribed)
            }
            mimir_plugin::McpRequest::ListPrompts { server, cursor } => {
                let server = self.server(&server)?;
                let client = server.client(&ctx).await?;
                let params = PaginatedRequestParams::default().with_cursor(cursor);
                match server
                    .request(
                        &client,
                        ClientRequest::ListPromptsRequest(ListPromptsRequest::with_param(params)),
                        &ctx,
                    )
                    .await?
                {
                    ServerResult::ListPromptsResult(result) => {
                        plugin_response(result, mimir_plugin::McpResponse::Prompts)
                    }
                    _ => Err("MCP server returned an unexpected prompts response".to_string()),
                }
            }
            mimir_plugin::McpRequest::GetPrompt {
                server,
                name,
                arguments,
            } => {
                let server = self.server(&server)?;
                let client = server.client(&ctx).await?;
                let params =
                    GetPromptRequestParams::new(name).with_arguments(plugin_object(arguments)?);
                match server
                    .request(
                        &client,
                        ClientRequest::GetPromptRequest(GetPromptRequest::new(params)),
                        &ctx,
                    )
                    .await?
                {
                    ServerResult::GetPromptResult(result) => {
                        plugin_response(result, mimir_plugin::McpResponse::Prompt)
                    }
                    _ => Err("MCP server returned an unexpected prompt response".to_string()),
                }
            }
            mimir_plugin::McpRequest::Direct {
                server,
                method,
                parameters,
            } => {
                let server = self.server(&server)?;
                let client = server.client(&ctx).await?;
                let parameters = crate::agent::guest_interception_codec::json_from_wit(parameters)?;
                let result = server
                    .request(
                        &client,
                        ClientRequest::CustomRequest(rmcp::model::CustomRequest::new(
                            method,
                            Some(parameters),
                        )),
                        &ctx,
                    )
                    .await?;
                plugin_response(result, mimir_plugin::McpResponse::Direct)
            }
        }
    }

    async fn empty_request(
        &self,
        name: &str,
        request: ClientRequest,
        ctx: &mimir_tools::ToolContext,
    ) -> Result<(), String> {
        let server = self.server(name)?;
        let client = server.client(ctx).await?;
        match server.request(&client, request, ctx).await? {
            ServerResult::EmptyResult(_) => Ok(()),
            _ => Err("MCP server returned an unexpected empty response".to_string()),
        }
    }

    pub(super) async fn tools(
        &self,
        name: &str,
        ctx: &mimir_tools::ToolContext,
    ) -> Result<Vec<Tool>, String> {
        let server = self.server(name)?;
        server.tools(ctx).await
    }

    pub(super) async fn instructions(&self, name: &str) -> Option<String> {
        let server = self.server(name).ok()?;
        let client = server.connected().await?;
        let instructions = client.peer.peer_info()?.instructions.clone()?;
        Some(truncate_chars(
            instructions,
            MAX_SERVER_INSTRUCTIONS_CHARS,
            "\n[server instructions truncated]",
        ))
    }

    pub(super) async fn call_tool(
        &self,
        server_name: &str,
        tool_name: String,
        arguments: Map<String, Value>,
        ctx: &mimir_tools::ToolContext,
    ) -> Result<CallToolResult, String> {
        let server = self.server(server_name)?;
        let client = server.client(ctx).await?;
        let params = CallToolRequestParams::new(tool_name).with_arguments(arguments);
        let request = ClientRequest::CallToolRequest(CallToolRequest::new(params));
        let result = server.request(&client, request, ctx).await?;
        match result {
            ServerResult::CallToolResult(result) => Ok(result),
            _ => Err("MCP server returned an unexpected tool response".to_string()),
        }
    }

    pub(super) async fn list_resources(
        &self,
        name: &str,
        cursor: Option<String>,
        ctx: &mimir_tools::ToolContext,
    ) -> Result<ListResourcesResult, String> {
        let server = self.server(name)?;
        let client = server.client(ctx).await?;
        let params = PaginatedRequestParams::default().with_cursor(cursor);
        let request = ClientRequest::ListResourcesRequest(ListResourcesRequest::with_param(params));
        match server.request(&client, request, ctx).await? {
            ServerResult::ListResourcesResult(result) => Ok(result),
            _ => Err("MCP server returned an unexpected resources response".to_string()),
        }
    }

    pub(super) async fn list_resource_templates(
        &self,
        name: &str,
        cursor: Option<String>,
        ctx: &mimir_tools::ToolContext,
    ) -> Result<ListResourceTemplatesResult, String> {
        let server = self.server(name)?;
        let client = server.client(ctx).await?;
        let params = PaginatedRequestParams::default().with_cursor(cursor);
        let request = ClientRequest::ListResourceTemplatesRequest(
            ListResourceTemplatesRequest::with_param(params),
        );
        match server.request(&client, request, ctx).await? {
            ServerResult::ListResourceTemplatesResult(result) => Ok(result),
            _ => Err("MCP server returned an unexpected resource-template response".to_string()),
        }
    }

    pub(super) async fn read_resource(
        &self,
        name: &str,
        uri: String,
        ctx: &mimir_tools::ToolContext,
    ) -> Result<ReadResourceResult, String> {
        let server = self.server(name)?;
        let client = server.client(ctx).await?;
        let request = ClientRequest::ReadResourceRequest(ReadResourceRequest::new(
            ReadResourceRequestParams::new(uri),
        ));
        match server.request(&client, request, ctx).await? {
            ServerResult::ReadResourceResult(result) => Ok(result),
            _ => Err("MCP server returned an unexpected resource response".to_string()),
        }
    }

    fn server(&self, name: &str) -> Result<Arc<ServerState>, String> {
        read_lock(&self.inner.servers)
            .get(name)
            .cloned()
            .ok_or_else(|| format!("Unknown MCP server `{name}`"))
    }
}

fn plugin_object(value: mimir_plugin::json_types::JsonValue) -> Result<Map<String, Value>, String> {
    crate::agent::guest_interception_codec::json_from_wit(value)?
        .as_object()
        .cloned()
        .ok_or_else(|| "MCP operation arguments must be a JSON object".to_string())
}

fn plugin_response<T: serde::Serialize>(
    value: T,
    wrap: impl FnOnce(mimir_plugin::json_types::JsonValue) -> mimir_plugin::McpResponse,
) -> Result<mimir_plugin::McpResponse, String> {
    let value = serde_json::to_value(value)
        .map_err(|error| format!("MCP server returned an invalid response: {error}"))?;
    Ok(wrap(crate::agent::guest_interception_codec::json_to_wit(
        &value,
    )?))
}

struct ServerState {
    name: String,
    config: ServerConfig,
    connection: tokio::sync::Mutex<Option<Arc<Connected>>>,
    connect_lock: tokio::sync::Mutex<()>,
    request_lock: Option<tokio::sync::Mutex<()>>,
    failure: Mutex<Option<ConnectionFailure>>,
    tools: Arc<Mutex<Option<Vec<Tool>>>>,
    retired: AtomicBool,
    cleanup_failed: AtomicBool,
}

struct ConnectionFailure {
    at: Instant,
    error: String,
}

impl ServerState {
    fn new(name: String, config: ServerConfig) -> Self {
        let request_lock = config
            .serialize_requests
            .then(|| tokio::sync::Mutex::new(()));
        Self {
            name,
            config,
            connection: tokio::sync::Mutex::new(None),
            connect_lock: tokio::sync::Mutex::new(()),
            request_lock,
            failure: Mutex::new(None),
            tools: Arc::new(Mutex::new(None)),
            retired: AtomicBool::new(false),
            cleanup_failed: AtomicBool::new(false),
        }
    }

    fn snapshot(&self) -> McpServerSnapshot {
        let connection = self
            .connection
            .try_lock()
            .ok()
            .and_then(|connection| connection.clone())
            .filter(|connection| connection.is_connected());
        let capabilities = connection
            .as_ref()
            .and_then(|connection| connection.peer.peer_info())
            .map(|info| info.capabilities.clone());
        McpServerSnapshot {
            name: self.name.clone(),
            connected: connection.is_some(),
            capabilities,
        }
    }

    fn status(&self) -> McpServerStatus {
        let connected = self
            .connection
            .try_lock()
            .ok()
            .and_then(|connection| connection.clone())
            .is_some_and(|connection| connection.is_connected());
        let connecting = self.connect_lock.try_lock().is_err();
        let failure = lock(&self.failure);
        let (state, error) = if connected {
            (McpConnectionState::Connected, None)
        } else if connecting {
            (McpConnectionState::Connecting, None)
        } else if let Some(failure) = failure.as_ref() {
            (McpConnectionState::Failed, Some(failure.error.clone()))
        } else {
            (McpConnectionState::Disconnected, None)
        };
        McpServerStatus {
            name: self.name.clone(),
            transport: self.config.transport.label(),
            state,
            tool_count: lock(&self.tools).as_ref().map(Vec::len),
            error,
        }
    }

    async fn client(&self, ctx: &mimir_tools::ToolContext) -> Result<Arc<Connected>, String> {
        self.connect_with_deadline(&ctx.cancel_token, ctx.invocation_deadline, false)
            .await
    }

    async fn connect_with_deadline(
        &self,
        cancel: &CancellationToken,
        invocation_deadline: Option<mimir_tools::InvocationDeadline>,
        bypass_cooldown: bool,
    ) -> Result<Arc<Connected>, String> {
        let timeout = invocation_deadline.map_or(self.config.connect_timeout, |deadline| {
            self.config.connect_timeout.min(deadline.remaining())
        });
        if timeout.is_zero() {
            return Err(format!(
                "MCP server `{}` connection deadline expired",
                self.name
            ));
        }
        self.connect_bounded(cancel, timeout, bypass_cooldown).await
    }

    async fn connect_bounded(
        &self,
        cancel: &CancellationToken,
        timeout: Duration,
        bypass_cooldown: bool,
    ) -> Result<Arc<Connected>, String> {
        if self.retired.load(Ordering::Acquire) {
            return Err(format!(
                "MCP server `{}` is no longer configured",
                self.name
            ));
        }
        if let Some(client) = self.connected().await {
            return Ok(client);
        }
        if !bypass_cooldown && let Some(error) = self.recent_failure() {
            return Err(error);
        }

        let deadline = tokio::time::Instant::now() + timeout;
        let _connect = tokio::select! {
            guard = self.connect_lock.lock() => guard,
            () = cancel.cancelled() => {
                return Err(format!("MCP server `{}` connection cancelled", self.name));
            }
            () = tokio::time::sleep_until(deadline) => {
                return Err(format!("MCP server `{}` connection timed out", self.name));
            }
        };
        if self.retired.load(Ordering::Acquire) {
            return Err(format!(
                "MCP server `{}` is no longer configured",
                self.name
            ));
        }
        if let Some(client) = self.connected().await {
            return Ok(client);
        }
        if !bypass_cooldown && let Some(error) = self.recent_failure() {
            return Err(error);
        }

        self.open_connected(cancel, deadline).await
    }

    async fn open_connected(
        &self,
        cancel: &CancellationToken,
        deadline: tokio::time::Instant,
    ) -> Result<Arc<Connected>, String> {
        // A closed peer may still own an unfinished transport close. Never
        // discard that client or open a replacement until its retained task joins.
        let previous = self.connection.lock().await.clone();
        if let Some(previous) = previous
            && !previous.close().await
        {
            return Err(format!(
                "MCP server `{}` previous cleanup is still pending",
                self.name
            ));
        }
        let lifetime = CancellationToken::new();
        let progress = Arc::new(Mutex::new(HashMap::new()));
        let events = ClientEvents::new(Arc::clone(&self.tools), Arc::clone(&progress));
        let http = if matches!(self.config.transport, TransportConfig::Http { .. }) {
            Some(http::OwnedHttpClient::new(lifetime.clone())?)
        } else {
            None
        };
        let connect = self.open(events.clone(), lifetime.clone(), http.clone());
        let mut remember_failure = true;
        let result = tokio::select! {
            result = connect => result,
            () = cancel.cancelled() => {
                remember_failure = false;
                lifetime.cancel();
                Err(format!("MCP server `{}` connection cancelled", self.name))
            }
            () = tokio::time::sleep_until(deadline) => {
                lifetime.cancel();
                Err(format!("MCP server `{}` connection timed out", self.name))
            }
        };
        let running = match result {
            Ok(running) => running,
            Err(mut error) => {
                lifetime.cancel();
                if let Some(http) = &http
                    && let Err(cleanup) = http.cleanup().await
                {
                    self.cleanup_failed.store(true, Ordering::Release);
                    error.push_str("; ");
                    error.push_str(&cleanup);
                }
                if remember_failure {
                    self.set_failure(error.clone());
                }
                return Err(error);
            }
        };
        let client = Arc::new(Connected::new(running, progress, http));
        if self.retired.load(Ordering::Acquire) {
            let _ = client.close().await;
            return Err(format!(
                "MCP server `{}` is no longer configured",
                self.name
            ));
        }
        *self.connection.lock().await = Some(Arc::clone(&client));
        self.clear_failure();
        Ok(client)
    }

    async fn reconnect(&self) -> Result<(), String> {
        let cancel = CancellationToken::new();
        let deadline = tokio::time::Instant::now() + self.config.connect_timeout + SHUTDOWN_TIMEOUT;
        let _connect = tokio::select! {
            guard = self.connect_lock.lock() => guard,
            () = tokio::time::sleep_until(deadline) => {
                return Err(format!("MCP server `{}` reconnect timed out", self.name));
            }
        };
        if self.retired.load(Ordering::Acquire) {
            return Err(format!(
                "MCP server `{}` is no longer configured",
                self.name
            ));
        }
        // Keep cleanup authority in the server even if a close waiter is
        // cancelled. Drop the slot guard before awaiting the retained completion.
        let client = self.connection.lock().await.clone();
        if let Some(client) = client
            && !client.close().await
        {
            return Err(format!(
                "MCP server `{}` reconnect cleanup exceeded its deadline",
                self.name
            ));
        }
        *lock(&self.tools) = None;
        self.clear_failure();
        self.open_connected(&cancel, deadline).await.map(|_| ())
    }

    async fn open(
        &self,
        events: ClientEvents,
        lifetime: CancellationToken,
        http: Option<http::OwnedHttpClient>,
    ) -> Result<RunningService<RoleClient, ClientEvents>, String> {
        match &self.config.transport {
            TransportConfig::Stdio {
                command,
                args,
                env,
                cwd,
            } => {
                let mut command = which_command(command)
                    .map_err(|error| self.error_message("could not start", error))?;
                command.args(args).envs(env);
                if let Some(cwd) = cwd {
                    command.current_dir(cwd);
                }
                let mut command = CommandWrap::from(command);
                #[cfg(unix)]
                command.wrap(ProcessGroup::leader());
                #[cfg(windows)]
                command.wrap(JobObject);
                let (transport, stderr) = TokioChildProcess::builder(command)
                    .stderr(Stdio::piped())
                    .spawn()
                    .map_err(|error| self.error_message("could not start", error))?;
                let mut stderr = stderr.expect("MCP stderr is piped");
                let stderr_lifetime = lifetime.clone();
                let server = self.name.clone();
                tokio::spawn(async move {
                    // Read bounded chunks so noisy servers cannot block or grow memory.
                    let mut buffer = [0_u8; 4096];
                    loop {
                        let result = tokio::select! {
                            () = stderr_lifetime.cancelled() => break,
                            result = stderr.read(&mut buffer) => result,
                        };
                        match result {
                            Ok(0) | Err(_) => break,
                            Ok(size) => tracing::debug!(
                                server, output = %String::from_utf8_lossy(&buffer[..size]),
                                "MCP server stderr"
                            ),
                        }
                    }
                });
                events
                    .serve_with_ct(transport, lifetime)
                    .await
                    .map_err(|error| self.error_message("initialization failed", error))
            }
            TransportConfig::Http { url, headers } => {
                let headers = parse_headers(headers)
                    .map_err(|error| format!("MCP server `{}` {error}", self.name))?;
                let config = StreamableHttpClientTransportConfig::with_uri(url.clone())
                    .custom_headers(headers)
                    .reinit_on_expired_session(false);
                let transport = StreamableHttpClientTransport::with_client(
                    http.expect("HTTP connection owns its client"),
                    config,
                );
                events
                    .serve_with_ct(transport, lifetime)
                    .await
                    .map_err(|error| self.error_message("initialization failed", error))
            }
            TransportConfig::Sse { url, headers } => {
                let headers = parse_headers(headers)
                    .map_err(|error| format!("MCP server `{}` {error}", self.name))?;
                let transport =
                    super::sse::LegacySseTransport::connect(url, headers, lifetime.child_token())
                        .await
                        .map_err(|error| self.error_message("could not start", error))?;
                events
                    .serve_with_ct(transport, lifetime)
                    .await
                    .map_err(|error| self.error_message("initialization failed", error))
            }
        }
    }

    async fn connected(&self) -> Option<Arc<Connected>> {
        self.connection
            .lock()
            .await
            .as_ref()
            .filter(|client| client.is_connected())
            .cloned()
    }

    async fn disconnect(&self) -> bool {
        let _connect = self.connect_lock.lock().await;
        let client = self.connection.lock().await.clone();
        let settled = match client {
            Some(client) => client.close().await,
            None => true,
        };
        if settled {
            self.connection.lock().await.take();
            *lock(&self.tools) = None;
        }
        settled && !self.cleanup_failed.load(Ordering::Acquire)
    }

    async fn evict_if_closed(&self, client: &Arc<Connected>) {
        if client.is_connected() {
            return;
        }
        self.evict(client).await;
    }

    async fn evict(&self, client: &Arc<Connected>) {
        if client.close().await {
            let mut connection = self.connection.lock().await;
            if connection
                .as_ref()
                .is_some_and(|current| Arc::ptr_eq(current, client))
            {
                connection.take();
            }
        }
    }

    async fn request(
        &self,
        client: &Arc<Connected>,
        request: ClientRequest,
        ctx: &mimir_tools::ToolContext,
    ) -> Result<ServerResult, String> {
        let started = tokio::time::Instant::now();
        let deadline =
            ctx.invocation_deadline
                .map_or(started + self.config.request_timeout, |invocation| {
                    invocation
                        .instant()
                        .min(started + self.config.request_timeout)
                });
        if deadline <= started {
            return Err(format!(
                "MCP request to `{}` exceeded its deadline",
                self.name
            ));
        }
        let _request = self.request_guard(&ctx.cancel_token, deadline).await?;
        let task = tokio::spawn(run_request(
            Arc::clone(client),
            request,
            ctx.cancel_token.clone(),
            deadline,
            self.name.clone(),
            self.config.transport.clone(),
            request_progress(ctx),
        ));
        let result = task
            .await
            .map_err(|error| format!("MCP request task failed: {error}"))?;
        if result.is_err() && self.config.transport.is_http() {
            self.evict(client).await;
        } else if result.is_err() {
            self.evict_if_closed(client).await;
        }
        result
    }

    async fn request_guard(
        &self,
        cancel: &CancellationToken,
        deadline: tokio::time::Instant,
    ) -> Result<Option<tokio::sync::MutexGuard<'_, ()>>, String> {
        let Some(lock) = &self.request_lock else {
            return Ok(None);
        };
        tokio::select! {
            guard = lock.lock() => Ok(Some(guard)),
            () = cancel.cancelled() => {
                Err(format!("MCP request to `{}` was cancelled", self.name))
            }
            () = tokio::time::sleep_until(deadline) => {
                Err(format!("MCP request to `{}` exceeded its deadline", self.name))
            }
        }
    }

    async fn tools(&self, ctx: &mimir_tools::ToolContext) -> Result<Vec<Tool>, String> {
        if let Some(tools) = lock(&self.tools).clone() {
            return Ok(tools);
        }
        let client = self.client(ctx).await?;
        let mut tools = Vec::new();
        let mut cursor = None;
        let mut seen = BTreeSet::new();
        for _ in 0..MAX_DISCOVERY_PAGES {
            let params = PaginatedRequestParams::default().with_cursor(cursor.clone());
            let request = ClientRequest::ListToolsRequest(ListToolsRequest::with_param(params));
            let result = self.request(&client, request, ctx).await?;
            let ServerResult::ListToolsResult(ListToolsResult {
                tools: page,
                next_cursor,
                ..
            }) = result
            else {
                return Err("MCP server returned an unexpected tools response".to_string());
            };
            tools.extend(page);
            if tools.len() > MAX_DISCOVERED_TOOLS {
                return Err(format!(
                    "MCP server `{}` exceeds the {MAX_DISCOVERED_TOOLS}-tool discovery limit",
                    self.name
                ));
            }
            let Some(next) = next_cursor else {
                *lock(&self.tools) = Some(tools.clone());
                return Ok(tools);
            };
            if !seen.insert(next.clone()) {
                return Err(format!(
                    "MCP server `{}` repeated a tools pagination cursor",
                    self.name
                ));
            }
            cursor = Some(next);
        }
        Err(format!(
            "MCP server `{}` exceeds the {MAX_DISCOVERY_PAGES}-page discovery limit",
            self.name
        ))
    }

    fn recent_failure(&self) -> Option<String> {
        lock(&self.failure)
            .as_ref()
            .filter(|failure| failure.at.elapsed() < FAILURE_COOLDOWN)
            .map(|failure| failure.error.clone())
    }

    fn set_failure(&self, error: String) {
        *lock(&self.failure) = Some(ConnectionFailure {
            at: Instant::now(),
            error,
        });
    }

    fn clear_failure(&self) {
        *lock(&self.failure) = None;
    }

    fn error_message(&self, context: &str, error: impl std::fmt::Display) -> String {
        let error = self.config.transport.redact_error(error);
        format!("MCP server `{}` {context}: {error}", self.name)
    }
}

enum ConnectionLifetime {
    Running(RunningService<RoleClient, ClientEvents>),
    Closing(tokio::sync::watch::Receiver<Option<bool>>),
}

struct Connected {
    peer: rmcp::Peer<RoleClient>,
    lifetime: tokio::sync::Mutex<ConnectionLifetime>,
    progress: ProgressTargets,
    http: Option<http::OwnedHttpClient>,
}

impl Connected {
    fn new(
        running: RunningService<RoleClient, ClientEvents>,
        progress: ProgressTargets,
        http: Option<http::OwnedHttpClient>,
    ) -> Self {
        Self {
            peer: running.peer().clone(),
            lifetime: tokio::sync::Mutex::new(ConnectionLifetime::Running(running)),
            progress,
            http,
        }
    }

    fn is_connected(&self) -> bool {
        !self.peer.is_transport_closed()
            && self
                .lifetime
                .try_lock()
                .is_ok_and(|lifetime| matches!(*lifetime, ConnectionLifetime::Running(_)))
    }

    async fn close(&self) -> bool {
        let mut completion = {
            let mut lifetime = self.lifetime.lock().await;
            match &*lifetime {
                ConnectionLifetime::Closing(completion) => completion.clone(),
                ConnectionLifetime::Running(_) => {
                    let (sender, completion) = tokio::sync::watch::channel(None);
                    let ConnectionLifetime::Running(mut running) = std::mem::replace(
                        &mut *lifetime,
                        ConnectionLifetime::Closing(completion.clone()),
                    ) else {
                        unreachable!("the running service is taken exactly once")
                    };
                    // RMCP's timed close consumes its JoinHandle even on timeout.
                    // This native task owns the untimed close to actual completion;
                    // every timed/cancelled waiter can later join the same authority.
                    tokio::spawn(async move {
                        sender.send_replace(Some(running.close().await.is_ok()));
                    });
                    completion
                }
            }
        };
        let settled = matches!(
            tokio::time::timeout(SHUTDOWN_TIMEOUT, completion.wait_for(Option::is_some)).await,
            Ok(Ok(result)) if *result == Some(true)
        );
        let http_settled = match &self.http {
            Some(http) => http.cleanup().await.is_ok(),
            None => true,
        };
        settled && http_settled
    }
}

#[derive(Clone)]
struct ClientEvents {
    tools: Arc<Mutex<Option<Vec<Tool>>>>,
    progress: ProgressTargets,
}

impl ClientEvents {
    fn new(tools: Arc<Mutex<Option<Vec<Tool>>>>, progress: ProgressTargets) -> Self {
        Self { tools, progress }
    }

    async fn publish_progress(&self, params: &ProgressNotificationParam) {
        let target = lock(&self.progress).get(&params.progress_token).cloned();
        if let Some(target) = target {
            if let (Some(tool_call_id), Some(events)) = (target.tool_call_id, target.events) {
                events.emit(mimir_agent::events::SessionEvent::Tool(
                    mimir_agent::events::ToolEvent::Progress {
                        id: tool_call_id,
                        text: progress_text(params),
                    },
                ));
            }
            if let Some(context) = target.plugin {
                let _ = context
                    .emit_progress(mimir_plugin::McpProgress {
                        progress: params.progress,
                        total: params.total,
                        message: params.message.clone(),
                    })
                    .await;
            }
        }
    }
}

impl ClientHandler for ClientEvents {
    async fn on_progress(
        &self,
        params: ProgressNotificationParam,
        _context: NotificationContext<RoleClient>,
    ) {
        tracing::debug!(
            name: "mcp.request.progress",
            mcp_progress = params.progress,
            mcp_total = params.total,
            "MCP request progress"
        );
        self.publish_progress(&params).await;
    }

    async fn on_tool_list_changed(&self, _context: NotificationContext<RoleClient>) {
        *lock(&self.tools) = None;
    }
}

async fn run_request(
    client: Arc<Connected>,
    request: ClientRequest,
    cancel: CancellationToken,
    deadline: tokio::time::Instant,
    server: String,
    transport: TransportConfig,
    progress_target: Option<RequestProgress>,
) -> Result<ServerResult, String> {
    let send = client
        .peer
        .send_cancellable_request(request, PeerRequestOptions::default());
    tokio::pin!(send);
    let handle = tokio::select! {
        result = &mut send => result.map_err(|error| {
            let error = transport.redact_error(error);
            format!("MCP request to `{server}` failed: {error}")
        })?,
        () = cancel.cancelled() => {
            return Err(format!("MCP request to `{server}` was cancelled"));
        }
        () = tokio::time::sleep_until(deadline) => {
            return Err(format!("MCP request to `{server}` exceeded its deadline"));
        }
    };
    let _progress = progress_target.map(|target| {
        ProgressRegistration::new(
            Arc::clone(&client.progress),
            handle.progress_token.clone(),
            target,
        )
    });
    let mut handle = RequestGuard::new(handle);
    let response = tokio::select! {
        response = &mut handle.handle_mut().rx => Some(response),
        () = cancel.cancelled() => {
            handle.set_reason("Mimir tool call cancelled");
            None
        },
        () = tokio::time::sleep_until(deadline) => {
            handle.set_reason("Mimir tool call deadline exceeded");
            None
        },
    };
    match response {
        Some(response) => {
            handle.disarm();
            response
                .map_err(|_| format!("MCP server `{server}` closed the request"))?
                .map_err(|error| {
                    let error = transport.redact_error(error);
                    format!("MCP request to `{server}` failed: {error}")
                })
        }
        None if cancel.is_cancelled() => Err(format!("MCP request to `{server}` was cancelled")),
        None => Err(format!("MCP request to `{server}` exceeded its deadline")),
    }
}

type ProgressTargets = Arc<Mutex<HashMap<ProgressToken, RequestProgress>>>;

#[derive(Clone)]
struct RequestProgress {
    tool_call_id: Option<String>,
    events: Option<Arc<mimir_agent::SessionEventEmitter>>,
    plugin: Option<mimir_plugin::McpCallContext>,
}

fn request_progress(ctx: &mimir_tools::ToolContext) -> Option<RequestProgress> {
    let tool_call_id = ctx.tool_call_id.clone();
    let events = ctx.extensions.get::<mimir_agent::SessionEventEmitter>();
    let plugin = ctx
        .extensions
        .get::<mimir_plugin::McpCallContext>()
        .map(|value| (*value).clone());
    (events.is_some() || plugin.is_some()).then_some(RequestProgress {
        tool_call_id,
        events,
        plugin,
    })
}

struct ProgressRegistration {
    targets: ProgressTargets,
    token: ProgressToken,
}

impl ProgressRegistration {
    fn new(targets: ProgressTargets, token: ProgressToken, target: RequestProgress) -> Self {
        lock(&targets).insert(token.clone(), target);
        Self { targets, token }
    }
}

impl Drop for ProgressRegistration {
    fn drop(&mut self) {
        lock(&self.targets).remove(&self.token);
    }
}

fn progress_text(params: &ProgressNotificationParam) -> String {
    let text = params
        .message
        .clone()
        .filter(|message| !message.trim().is_empty())
        .unwrap_or_else(|| match params.total {
            Some(total) => format!("MCP progress: {} of {total}", params.progress),
            None => format!("MCP progress: {}", params.progress),
        });
    truncate_chars(
        text,
        MAX_PROGRESS_MESSAGE_CHARS,
        "\n[MCP progress truncated]",
    )
}

struct RequestGuard {
    handle: Option<rmcp::service::RequestHandle<RoleClient>>,
    reason: &'static str,
}

impl RequestGuard {
    fn new(handle: rmcp::service::RequestHandle<RoleClient>) -> Self {
        Self {
            handle: Some(handle),
            reason: "Mimir stopped waiting for the MCP request",
        }
    }

    fn handle_mut(&mut self) -> &mut rmcp::service::RequestHandle<RoleClient> {
        self.handle.as_mut().expect("request guard is armed")
    }

    fn set_reason(&mut self, reason: &'static str) {
        self.reason = reason;
    }

    fn disarm(&mut self) {
        self.handle.take();
    }
}

impl Drop for RequestGuard {
    fn drop(&mut self) {
        let Some(handle) = self.handle.take() else {
            return;
        };
        let reason = self.reason;
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        runtime.spawn(async move {
            let _ = tokio::time::timeout(
                Duration::from_millis(250),
                handle.cancel(Some(reason.to_string())),
            )
            .await;
        });
    }
}

fn parse_headers(
    headers: &BTreeMap<String, String>,
) -> Result<HashMap<HeaderName, HeaderValue>, String> {
    headers
        .iter()
        .map(|(name, value)| {
            let name = HeaderName::from_bytes(name.as_bytes())
                .map_err(|_| format!("has an invalid HTTP header name `{name}`"))?;
            let value = HeaderValue::from_str(value)
                .map_err(|_| "has an invalid HTTP header value".to_string())?;
            Ok((name, value))
        })
        .collect()
}

fn truncate_chars(mut value: String, maximum: usize, marker: &str) -> String {
    let Some((byte, _)) = value.char_indices().nth(maximum) else {
        return value;
    };
    value.truncate(byte);
    value.push_str(marker);
    value
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn read_lock<T>(lock: &RwLock<T>) -> std::sync::RwLockReadGuard<'_, T> {
    lock.read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn write_lock<T>(lock: &RwLock<T>) -> std::sync::RwLockWriteGuard<'_, T> {
    lock.write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

async fn retire_all(servers: Vec<Arc<ServerState>>) -> bool {
    for server in &servers {
        server.retired.store(true, Ordering::Release);
    }
    let settled = Arc::new(AtomicBool::new(true));
    let cleanup_settled = Arc::clone(&settled);
    let completed = tokio::time::timeout(
        SHUTDOWN_ALL_TIMEOUT,
        run_lifecycle_tasks(servers, move |server| {
            let cleanup_settled = Arc::clone(&cleanup_settled);
            async move {
                if !server.disconnect().await {
                    cleanup_settled.store(false, Ordering::Release);
                }
            }
        }),
    )
    .await
    .is_ok();
    completed && settled.load(Ordering::Acquire)
}

async fn connect_all(servers: Vec<Arc<ServerState>>, cancel: CancellationToken) {
    run_lifecycle_tasks(servers, move |server| {
        let cancel = cancel.clone();
        async move {
            let _ = server.connect_with_deadline(&cancel, None, false).await;
        }
    })
    .await;
}

async fn discover_configured_tools(
    servers: Vec<Arc<ServerState>>,
    context: &mimir_tools::ToolContext,
) -> bool {
    let failed = Arc::new(AtomicBool::new(false));
    let failure = failed.clone();
    let context = context.clone();
    run_lifecycle_tasks(servers, move |server| {
        let failure = failure.clone();
        let context = context.clone();
        async move {
            let snapshot = server.snapshot();
            if snapshot.connected
                && snapshot
                    .capabilities
                    .is_some_and(|caps| caps.tools.is_some())
                && server.tools(&context).await.is_err()
            {
                failure.store(true, Ordering::Release);
            }
        }
    })
    .await;
    !failed.load(Ordering::Acquire)
}

async fn reconnect_all(servers: &[Arc<ServerState>]) -> Result<(), String> {
    let mut pending = servers.iter().cloned();
    let mut tasks = tokio::task::JoinSet::new();
    for server in pending.by_ref().take(MAX_LIFECYCLE_CONCURRENCY) {
        tasks.spawn(async move {
            let name = server.name.clone();
            (name, server.reconnect().await)
        });
    }
    let mut failures = Vec::new();
    while let Some(result) = tasks.join_next().await {
        match result {
            Ok((_, Ok(()))) => {}
            Ok((name, Err(error))) => failures.push((name, error)),
            Err(error) => failures.push(("<task>".to_string(), error.to_string())),
        }
        if let Some(server) = pending.next() {
            tasks.spawn(async move {
                let name = server.name.clone();
                (name, server.reconnect().await)
            });
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        failures.sort_by(|left, right| left.0.cmp(&right.0));
        let details = failures
            .iter()
            .map(|(name, error)| format!("{name}: {error}"))
            .collect::<Vec<_>>()
            .join("; ");
        Err(format!(
            "MCP reconnect failed for {} server(s): {details}",
            failures.len()
        ))
    }
}

async fn run_lifecycle_tasks<I, F, Fut>(servers: I, operation: F)
where
    I: IntoIterator<Item = Arc<ServerState>>,
    F: Fn(Arc<ServerState>) -> Fut + Clone + Send + 'static,
    Fut: Future<Output = ()> + Send + 'static,
{
    let mut pending = servers.into_iter();
    let mut tasks = tokio::task::JoinSet::new();
    for server in pending.by_ref().take(MAX_LIFECYCLE_CONCURRENCY) {
        tasks.spawn(operation.clone()(server));
    }
    while tasks.join_next().await.is_some() {
        if let Some(server) = pending.next() {
            tasks.spawn(operation.clone()(server));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn failed_configured_retirement_keeps_exact_owner_until_awaited_recovery() {
        let runtime = McpRuntime::empty();
        let server = Arc::new(ServerState::new(
            "retained".into(),
            ServerConfig {
                transport: TransportConfig::Stdio {
                    command: "unused".into(),
                    args: vec![],
                    env: BTreeMap::new(),
                    cwd: None,
                },
                connect_timeout: Duration::from_secs(1),
                request_timeout: Duration::from_secs(1),
                serialize_requests: false,
            },
        ));
        let identity = Arc::downgrade(&server);
        server.cleanup_failed.store(true, Ordering::Release);
        assert!(!runtime.retire_configured(vec![server.clone()]).await);
        drop(server);
        assert!(
            identity.upgrade().is_some(),
            "replaced configuration must not orphan failed cleanup"
        );
        assert_eq!(read_lock(&runtime.inner.retiring_servers).len(), 1);
        assert!(!runtime.retire_configured(vec![]).await);
        identity
            .upgrade()
            .unwrap()
            .cleanup_failed
            .store(false, Ordering::Release);
        assert!(runtime.retire_configured(vec![]).await);
        assert!(
            identity.upgrade().is_none(),
            "only successful awaited cleanup releases its owner"
        );
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn stdio_stderr_is_piped_and_drained_before_initialization() {
        let directory = tempfile::tempdir().unwrap();
        let marker = directory.path().join("drained");
        let server = ServerState::new(
            "noisy".to_string(),
            ServerConfig {
                transport: TransportConfig::Stdio {
                    command: "sh".to_string(),
                    args: vec![
                        "-c".to_string(),
                        r#"
                        test -p /dev/stderr || exit 1
                        test /dev/stderr -ef "$MIMIR_TEST_PARENT_STDERR" && exit 1
                        i=0
                        while [ "$i" -lt 4096 ]; do
                            printf '%064d' 0 >&2
                            i=$((i + 1))
                        done
                        printf done > "$MIMIR_TEST_DRAIN_MARKER"
                    "#
                        .to_string(),
                    ],
                    env: BTreeMap::from([
                        (
                            "MIMIR_TEST_DRAIN_MARKER".to_string(),
                            marker.to_string_lossy().into_owned(),
                        ),
                        (
                            "MIMIR_TEST_PARENT_STDERR".to_string(),
                            format!("/proc/{}/fd/2", std::process::id()),
                        ),
                    ]),
                    cwd: None,
                },
                connect_timeout: Duration::from_secs(5),
                request_timeout: Duration::from_secs(1),
                serialize_requests: false,
            },
        );
        // This process exits without answering initialize, after exceeding pipe capacity.
        assert!(
            server
                .connect_bounded(&CancellationToken::new(), Duration::from_secs(5), false,)
                .await
                .is_err()
        );
        assert_eq!(std::fs::read_to_string(marker).unwrap(), "done");
    }

    #[tokio::test]
    async fn retirement_during_hung_initialize_cannot_install_a_late_client() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind listener");
        let address = listener.local_addr().expect("listener address");
        let (accepted_tx, accepted_rx) = tokio::sync::oneshot::channel();
        let listener_task = tokio::spawn(async move {
            let (mut stream, _) = mimir_test_support::accept_request(&listener).await;
            let _ = accepted_tx.send(());
            let mut buffer = [0_u8; 1024];
            while stream.read(&mut buffer).await.unwrap_or_default() != 0 {}
        });
        let server = Arc::new(ServerState::new(
            "hung".to_string(),
            ServerConfig {
                transport: TransportConfig::Http {
                    url: format!("http://{address}/mcp"),
                    headers: BTreeMap::new(),
                },
                connect_timeout: Duration::from_millis(150),
                request_timeout: Duration::from_secs(1),
                serialize_requests: false,
            },
        ));
        let connect_server = Arc::clone(&server);
        let connect = tokio::spawn(async move {
            connect_server
                .connect_bounded(&CancellationToken::new(), Duration::from_millis(150), false)
                .await
        });
        tokio::time::timeout(Duration::from_secs(1), accepted_rx)
            .await
            .expect("server was contacted")
            .expect("accept signal");

        retire_all(vec![Arc::clone(&server)]).await;
        let result = tokio::time::timeout(Duration::from_secs(1), connect)
            .await
            .expect("connect returned")
            .expect("connect task joined");
        assert!(result.is_err());
        assert!(server.retired.load(Ordering::Acquire));
        assert!(server.connection.lock().await.is_none());
        listener_task.abort();
    }

    #[tokio::test]
    async fn cancelled_initialize_does_not_poison_the_shared_server() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind listener");
        let address = listener.local_addr().expect("listener address");
        let (accepted_tx, accepted_rx) = tokio::sync::oneshot::channel();
        let listener_task = tokio::spawn(async move {
            let (mut stream, _) = mimir_test_support::accept_request(&listener).await;
            let _ = accepted_tx.send(());
            let mut buffer = [0_u8; 1024];
            while stream.read(&mut buffer).await.unwrap_or_default() != 0 {}
        });
        let server = Arc::new(ServerState::new(
            "cancelled".to_string(),
            ServerConfig {
                transport: TransportConfig::Http {
                    url: format!("http://{address}/mcp"),
                    headers: BTreeMap::new(),
                },
                connect_timeout: Duration::from_secs(1),
                request_timeout: Duration::from_secs(1),
                serialize_requests: false,
            },
        ));
        let cancel = CancellationToken::new();
        let connect_server = Arc::clone(&server);
        let connect_cancel = cancel.clone();
        let connect = tokio::spawn(async move {
            connect_server
                .connect_bounded(&connect_cancel, Duration::from_secs(1), false)
                .await
        });
        tokio::time::timeout(Duration::from_secs(1), accepted_rx)
            .await
            .expect("server was contacted")
            .expect("accept signal");

        cancel.cancel();
        let result = connect.await.expect("connect task joined");
        let Err(error) = result else {
            panic!("connect should be cancelled")
        };

        assert!(error.contains("connection cancelled"));
        assert!(lock(&server.failure).is_none());
        listener_task.abort();
    }

    #[tokio::test]
    async fn serialized_request_queue_cancels_without_blocking_the_next_call() {
        let server = Arc::new(ServerState::new(
            "serialized".to_string(),
            ServerConfig {
                transport: TransportConfig::Stdio {
                    command: "unused".to_string(),
                    args: Vec::new(),
                    env: BTreeMap::new(),
                    cwd: None,
                },
                connect_timeout: Duration::from_secs(1),
                request_timeout: Duration::from_secs(1),
                serialize_requests: true,
            },
        ));
        let first_cancel = CancellationToken::new();
        let first = server
            .request_guard(
                &first_cancel,
                tokio::time::Instant::now() + Duration::from_secs(1),
            )
            .await
            .expect("first request slot");
        let queued_cancel = CancellationToken::new();
        let queued_server = Arc::clone(&server);
        let queued_token = queued_cancel.clone();
        let queued = tokio::spawn(async move {
            queued_server
                .request_guard(
                    &queued_token,
                    tokio::time::Instant::now() + Duration::from_secs(1),
                )
                .await
                .map(drop)
        });
        tokio::task::yield_now().await;
        assert!(!queued.is_finished());

        queued_cancel.cancel();
        let error = queued
            .await
            .expect("queued request joined")
            .expect_err("queued request should cancel");
        assert!(error.contains("was cancelled"));
        drop(first);

        let next_cancel = CancellationToken::new();
        let next = server
            .request_guard(
                &next_cancel,
                tokio::time::Instant::now() + Duration::from_secs(1),
            )
            .await;
        assert!(next.is_ok());
    }

    #[test]
    fn server_instructions_are_bounded_on_character_boundaries() {
        let instructions = format!("{}x", "a".repeat(MAX_SERVER_INSTRUCTIONS_CHARS));
        let truncated = truncate_chars(
            instructions,
            MAX_SERVER_INSTRUCTIONS_CHARS,
            "\n[server instructions truncated]",
        );
        assert!(truncated.ends_with("[server instructions truncated]"));
        assert_eq!(
            truncated.lines().next().unwrap_or_default().chars().count(),
            MAX_SERVER_INSTRUCTIONS_CHARS
        );
    }

    #[test]
    fn progress_is_bounded_with_an_accurate_marker() {
        let token = ProgressToken(rmcp::model::NumberOrString::Number(7));
        let mut progress = ProgressNotificationParam::new(token, 2.0);
        progress.message = Some(format!("{}x", "a".repeat(MAX_PROGRESS_MESSAGE_CHARS)));

        let text = progress_text(&progress);

        assert!(text.ends_with("[MCP progress truncated]"));
        assert!(!text.contains("server instructions"));
        assert_eq!(
            text.lines().next().unwrap_or_default().chars().count(),
            MAX_PROGRESS_MESSAGE_CHARS
        );
    }

    #[test]
    fn blank_progress_message_falls_back_to_numeric_progress() {
        let token = ProgressToken(rmcp::model::NumberOrString::Number(7));
        let mut progress = ProgressNotificationParam::new(token, 2.0);
        progress.total = Some(5.0);
        progress.message = Some("  ".to_string());

        assert_eq!(progress_text(&progress), "MCP progress: 2 of 5");
    }

    #[tokio::test]
    async fn startup_attempts_every_configured_server() {
        let servers = ["first", "second"]
            .into_iter()
            .map(|name| {
                (
                    name.to_string(),
                    Arc::new(ServerState::new(
                        name.to_string(),
                        ServerConfig {
                            transport: TransportConfig::Stdio {
                                command: format!("mimir-missing-startup-mcp-{name}-8ac7"),
                                args: Vec::new(),
                                env: BTreeMap::new(),
                                cwd: None,
                            },
                            connect_timeout: Duration::from_secs(1),
                            request_timeout: Duration::from_secs(1),
                            serialize_requests: false,
                        },
                    )),
                )
            })
            .collect();
        let runtime = McpRuntime {
            inner: Arc::new(RuntimeInner {
                source: None,
                session_servers: RwLock::new(BTreeMap::new()),
                owned_servers: RwLock::new(BTreeMap::new()),
                closed: AtomicBool::new(false),
                configuration: crate::runtime::activity::OperationBoundary::default(),
                activity_epoch: std::sync::atomic::AtomicU64::new(0),
                active_requests: std::sync::atomic::AtomicUsize::new(0),
                direct_requests: Arc::new(tokio::sync::RwLock::new(())),
                servers: RwLock::new(servers),
                startup: Mutex::new(None),
                revisions: Mutex::new(management::McpRevisions::default()),
                retiring_servers: RwLock::new(Vec::new()),
            }),
        };

        runtime.start_connecting();
        tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                let statuses = runtime.status();
                if statuses
                    .iter()
                    .all(|status| status.state == McpConnectionState::Failed)
                {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("startup connection attempts should finish");

        let statuses = runtime.status();
        assert_eq!(statuses.len(), 2);
        assert!(statuses.iter().all(|status| status.error.is_some()));
    }

    #[tokio::test]
    async fn startup_status_reports_connecting() {
        let server = ServerState::new(
            "slow".to_string(),
            ServerConfig {
                transport: TransportConfig::Stdio {
                    command: "unused".to_string(),
                    args: Vec::new(),
                    env: BTreeMap::new(),
                    cwd: None,
                },
                connect_timeout: Duration::from_secs(1),
                request_timeout: Duration::from_secs(1),
                serialize_requests: false,
            },
        );
        let _connecting = server.connect_lock.lock().await;

        assert_eq!(server.status().state, McpConnectionState::Connecting);
    }

    #[tokio::test]
    async fn shutdown_cancels_startup_initialize_promptly() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind listener");
        let address = listener.local_addr().expect("listener address");
        let (accepted_tx, accepted_rx) = tokio::sync::oneshot::channel();
        let listener_task = tokio::spawn(async move {
            let (mut stream, _) = mimir_test_support::accept_request(&listener).await;
            let _ = accepted_tx.send(());
            let mut buffer = [0_u8; 1024];
            while stream.read(&mut buffer).await.unwrap_or_default() != 0 {}
        });
        let server = Arc::new(ServerState::new(
            "hung".to_string(),
            ServerConfig {
                transport: TransportConfig::Http {
                    url: format!("http://{address}/mcp"),
                    headers: BTreeMap::new(),
                },
                connect_timeout: Duration::from_secs(30),
                request_timeout: Duration::from_secs(1),
                serialize_requests: false,
            },
        ));
        let runtime = McpRuntime {
            inner: Arc::new(RuntimeInner {
                source: None,
                session_servers: RwLock::new(BTreeMap::new()),
                owned_servers: RwLock::new(BTreeMap::new()),
                closed: AtomicBool::new(false),
                configuration: crate::runtime::activity::OperationBoundary::default(),
                activity_epoch: std::sync::atomic::AtomicU64::new(0),
                active_requests: std::sync::atomic::AtomicUsize::new(0),
                direct_requests: Arc::new(tokio::sync::RwLock::new(())),
                servers: RwLock::new(BTreeMap::from([("hung".to_string(), Arc::clone(&server))])),
                startup: Mutex::new(None),
                revisions: Mutex::new(management::McpRevisions::default()),
                retiring_servers: RwLock::new(Vec::new()),
            }),
        };

        runtime.start_connecting();
        tokio::time::timeout(Duration::from_secs(1), accepted_rx)
            .await
            .expect("server was contacted")
            .expect("connection signal was sent");
        let settled = tokio::time::timeout(Duration::from_secs(1), runtime.shutdown())
            .await
            .expect("shutdown should cancel startup initialization");
        assert!(settled);

        assert!(server.retired.load(Ordering::Acquire));
        assert!(server.connection.lock().await.is_none());
        assert!(lock(&runtime.inner.startup).is_none());
        listener_task.abort();
    }

    #[tokio::test]
    async fn correlated_progress_reaches_the_running_tool() {
        let targets = Arc::new(Mutex::new(HashMap::new()));
        let events = ClientEvents::new(Arc::new(Mutex::new(None)), Arc::clone(&targets));
        let agent = mimir_agent::Agent::builder()
            .provider(
                mimir_test_support::NoopProvider::unreachable(
                    "progress test does not call the provider",
                )
                .with_context_window(1_024),
            )
            .build()
            .expect("agent should build");
        let (event_tx, mut event_rx) = tokio::sync::mpsc::channel(1);
        let _observer = agent.observation_broker().observe(
            mimir_agent::ObservationOwner::native("mcp-progress-test"),
            move |observation| {
                let event_tx = event_tx.clone();
                async move {
                    event_tx
                        .send(observation.event)
                        .await
                        .map_err(|error| error.to_string())
                }
            },
        );
        let token = ProgressToken(rmcp::model::NumberOrString::Number(7));
        let registration = ProgressRegistration::new(
            targets,
            token.clone(),
            RequestProgress {
                tool_call_id: Some("tool-7".to_string()),
                events: Some(Arc::new(agent.event_emitter())),
                plugin: None,
            },
        );
        let mut progress = ProgressNotificationParam::new(token, 2.0);
        progress.total = Some(5.0);
        progress.message = Some("Building assets".to_string());

        events.publish_progress(&progress).await;

        agent.observation_broker().drain().await;

        let event = event_rx.recv().await.expect("progress event");
        assert!(matches!(
            event,
            mimir_agent::events::SessionEvent::Tool(
                mimir_agent::events::ToolEvent::Progress { id, text }
            ) if id == "tool-7" && text == "Building assets"
        ));
        drop(registration);
        assert!(lock(&events.progress).is_empty());
    }

    #[tokio::test]
    async fn reconnect_all_attempts_every_server_and_aggregates_failures() {
        let server = |name: &str| {
            Arc::new(ServerState::new(
                name.to_string(),
                ServerConfig {
                    transport: TransportConfig::Stdio {
                        command: format!("mimir-missing-mcp-{name}-8ac7"),
                        args: Vec::new(),
                        env: BTreeMap::new(),
                        cwd: None,
                    },
                    connect_timeout: Duration::from_secs(1),
                    request_timeout: Duration::from_secs(1),
                    serialize_requests: false,
                },
            ))
        };
        let first = server("first");
        let second = server("second");
        let error = reconnect_all(&[Arc::clone(&first), Arc::clone(&second)])
            .await
            .expect_err("both reconnects should fail");
        assert!(error.contains("first:"));
        assert!(error.contains("second:"));
        assert!(lock(&first.failure).is_some());
        assert!(lock(&second.failure).is_some());
    }
}
