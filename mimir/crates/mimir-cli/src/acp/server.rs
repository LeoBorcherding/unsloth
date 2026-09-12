use std::sync::{
    Arc, Mutex as StdMutex,
    atomic::{AtomicBool, Ordering},
};

use agent_client_protocol::{
    Agent, Client, ConnectionTo, Responder, Stdio,
    schema::{
        ProtocolVersion,
        v1::{
            AgentCapabilities, CancelNotification, CloseSessionRequest, CloseSessionResponse,
            DeleteSessionRequest, DeleteSessionResponse, Implementation, InitializeRequest,
            InitializeResponse, ListSessionsRequest, ListSessionsResponse, LoadSessionRequest,
            LoadSessionResponse, McpCapabilities, NewSessionRequest, NewSessionResponse,
            PromptCapabilities, PromptRequest, PromptResponse, ResumeSessionRequest,
            ResumeSessionResponse, SessionCapabilities, SessionCloseCapabilities,
            SessionDeleteCapabilities, SessionListCapabilities, SetSessionConfigOptionRequest,
            SetSessionConfigOptionResponse,
        },
    },
};

use crate::headless::AcpArgs;

use super::{commands, error::invalid_request, sessions::SessionRegistry};

pub(crate) struct ServerState {
    initialized: AtomicBool,

    terminal_supported: AtomicBool,
    form_supported: AtomicBool,
    session_extension: AtomicBool,
    sessions: SessionRegistry,
}

impl ServerState {
    fn new(runtime: crate::runtime::RuntimeHost, args: AcpArgs) -> Self {
        Self {
            initialized: AtomicBool::new(false),

            terminal_supported: AtomicBool::new(false),
            form_supported: AtomicBool::new(false),
            session_extension: AtomicBool::new(false),
            sessions: SessionRegistry::new(runtime, args),
        }
    }

    #[expect(
        clippy::needless_pass_by_value,
        reason = "this boundary consumes an owned request or service snapshot even when the current implementation only inspects or clones its contents"
    )]
    fn initialize(
        &self,
        request: InitializeRequest,
    ) -> agent_client_protocol::Result<InitializeResponse> {
        if self.initialized.swap(true, Ordering::AcqRel) {
            return Err(invalid_request(
                "initialize may only be called once per connection",
            ));
        }

        self.session_extension.store(
            request
                .client_capabilities
                .meta
                .as_ref()
                .and_then(|meta| meta.get(super::extensions::CAPABILITY))
                .and_then(|value| value.get("version"))
                .and_then(serde_json::Value::as_u64)
                == Some(1),
            Ordering::Release,
        );

        self.terminal_supported
            .store(request.client_capabilities.terminal, Ordering::Release);
        self.form_supported.store(
            request
                .client_capabilities
                .elicitation
                .as_ref()
                .is_some_and(|capabilities| capabilities.form.is_some()),
            Ordering::Release,
        );
        let negotiated = if request.protocol_version == ProtocolVersion::V1 {
            request.protocol_version
        } else {
            ProtocolVersion::V1
        };
        Ok(initialize_response(negotiated))
    }

    fn require_initialized(&self) -> agent_client_protocol::Result<()> {
        if self.initialized.load(Ordering::Acquire) {
            Ok(())
        } else {
            Err(invalid_request("connection must be initialized first"))
        }
    }

    fn terminal_supported(&self) -> bool {
        self.terminal_supported.load(Ordering::Acquire)
    }
}

pub(crate) fn initialize_response(protocol_version: ProtocolVersion) -> InitializeResponse {
    InitializeResponse::new(protocol_version)
        .agent_capabilities(
            AgentCapabilities::new()
                .meta(serde_json::Map::from_iter([(
                    super::extensions::CAPABILITY.to_string(),
                    super::extensions::capability(),
                )]))
                .load_session(true)
                .prompt_capabilities(
                    PromptCapabilities::new()
                        .image(true)
                        .audio(false)
                        .embedded_context(true),
                )
                .mcp_capabilities(McpCapabilities::new().http(true).sse(true))
                .session_capabilities(
                    SessionCapabilities::new()
                        .resume(agent_client_protocol::schema::v1::SessionResumeCapabilities::new())
                        .close(SessionCloseCapabilities::new())
                        .list(SessionListCapabilities::new())
                        .delete(SessionDeleteCapabilities::new()),
                ),
        )
        .auth_methods(Vec::new())
        .agent_info(Implementation::new("mimir", env!("CARGO_PKG_VERSION")).title("Mimir"))
}
async fn advertise_live_commands(
    state: Arc<ServerState>,
    connection: ConnectionTo<Client>,
    session_id: agent_client_protocol::schema::v1::SessionId,
) -> agent_client_protocol::Result<()> {
    if state.session_extension.load(Ordering::Acquire) {
        let client = state.sessions.actor(&session_id).await?;
        super::extensions::observe(&client, &connection, session_id.clone())?;
    }

    let mut updates = state.sessions.command_updates(&session_id).await?;
    let snapshot = state.sessions.command_snapshot(&session_id).await?;
    commands::advertise(&connection, session_id.clone(), &snapshot)?;

    let update_connection = connection.clone();
    connection.spawn(async move {
        while updates.changed().await.is_ok() {
            let Ok(snapshot) = state.sessions.command_snapshot(&session_id).await else {
                break;
            };
            commands::advertise(&update_connection, session_id.clone(), &snapshot)?;
        }
        Ok(())
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "ACP protocol registration lists all request handlers in one connection lifecycle"
)]
pub(crate) async fn run(
    runtime: crate::runtime::RuntimeHost,
    args: AcpArgs,
) -> color_eyre::Result<()> {
    let interrupt = tokio::signal::ctrl_c();
    tokio::pin!(interrupt);
    let cwd = std::env::current_dir()?;
    let warnings = tokio::select! {
        biased;
        signal = &mut interrupt => { signal?; return Ok(()); }
        result = runtime.start_plugins(&cwd) => result?,
    };
    for warning in warnings {
        eprintln!("Plugin warning: {warning}");
    }
    let state = Arc::new(ServerState::new(runtime, args));
    let initialize_state = Arc::clone(&state);
    let new_state = Arc::clone(&state);
    let load_state = Arc::clone(&state);
    let resume_state = Arc::clone(&state);
    let close_state = Arc::clone(&state);
    let list_state = Arc::clone(&state);
    let delete_state = Arc::clone(&state);
    let config_state = Arc::clone(&state);

    let prompt_state = Arc::clone(&state);
    let cancel_state = Arc::clone(&state);
    let extension_state = Arc::clone(&state);

    let server = Agent
        .builder()
        .name("mimir-acp-v1")
        .on_receive_request(
            async move |request: super::extensions::Request,
                        responder: Responder<serde_json::Value>,
                        _connection: ConnectionTo<Client>| {
                extension_state.require_initialized()?;
                if !extension_state.session_extension.load(Ordering::Acquire) {
                    return Err(agent_client_protocol::Error::method_not_found());
                }
                let client = extension_state.sessions.actor(&request.session_id).await?;
                responder.respond(super::extensions::handle(&client, request).await?)
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async move |request: InitializeRequest,
                        responder: Responder<InitializeResponse>,
                        _connection: ConnectionTo<Client>| {
                responder.respond(initialize_state.initialize(request)?)
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async move |request: NewSessionRequest,
                        responder: Responder<NewSessionResponse>,
                        connection: ConnectionTo<Client>| {
                new_state.require_initialized()?;
                let response = new_state
                    .sessions
                    .create(
                        request.cwd,
                        &request.additional_directories,
                        &request.mcp_servers,
                        &connection,
                        new_state.terminal_supported(),
                        new_state.form_supported.load(Ordering::Acquire),
                    )
                    .await?;
                let session_id = response.session_id.clone();
                responder.respond(response)?;
                advertise_live_commands(Arc::clone(&new_state), connection, session_id).await
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async move |request: LoadSessionRequest,
                        responder: Responder<LoadSessionResponse>,
                        connection: ConnectionTo<Client>| {
                load_state.require_initialized()?;

                let session_id = request.session_id.clone();
                let options = load_state
                    .sessions
                    .activate_existing(
                        request.session_id,
                        request.cwd,
                        &request.additional_directories,
                        &request.mcp_servers,
                        true,
                        &connection,
                        load_state.terminal_supported(),
                        load_state.form_supported.load(Ordering::Acquire),
                    )
                    .await?;
                responder.respond(LoadSessionResponse::new().config_options(options))?;
                advertise_live_commands(Arc::clone(&load_state), connection, session_id).await
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async move |request: ResumeSessionRequest,
                        responder: Responder<ResumeSessionResponse>,
                        connection: ConnectionTo<Client>| {
                resume_state.require_initialized()?;

                let session_id = request.session_id.clone();
                let options = resume_state
                    .sessions
                    .activate_existing(
                        request.session_id,
                        request.cwd,
                        &request.additional_directories,
                        &request.mcp_servers,
                        false,
                        &connection,
                        resume_state.terminal_supported(),
                        resume_state.form_supported.load(Ordering::Acquire),
                    )
                    .await?;
                responder.respond(ResumeSessionResponse::new().config_options(options))?;
                advertise_live_commands(Arc::clone(&resume_state), connection, session_id).await
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async move |request: CloseSessionRequest,
                        responder: Responder<CloseSessionResponse>,
                        connection: ConnectionTo<Client>| {
                close_state.require_initialized()?;
                responder.respond(
                    close_state
                        .sessions
                        .close(&request.session_id, &connection)
                        .await?,
                )
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async move |request: ListSessionsRequest,
                        responder: Responder<ListSessionsResponse>,
                        _connection: ConnectionTo<Client>| {
                list_state.require_initialized()?;
                responder.respond(
                    list_state
                        .sessions
                        .list(request.cwd, request.cursor)
                        .await?,
                )
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async move |request: DeleteSessionRequest,
                        responder: Responder<DeleteSessionResponse>,
                        _connection: ConnectionTo<Client>| {
                delete_state.require_initialized()?;
                responder.respond(delete_state.sessions.delete(&request.session_id).await?)
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async move |request: SetSessionConfigOptionRequest,
                        responder: Responder<SetSessionConfigOptionResponse>,
                        _connection: ConnectionTo<Client>| {
                config_state.require_initialized()?;
                responder.respond(config_state.sessions.set_config_option(request).await?)
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async move |request: PromptRequest,
                        responder: Responder<PromptResponse>,
                        connection: ConnectionTo<Client>| {
                prompt_state.require_initialized()?;
                let prompt = prompt_state.sessions.acquire_prompt(&request).await?;
                let cancellation = responder.cancellation();
                let token = prompt.cancellation_token();
                let response_slot = Arc::new(StdMutex::new(Some(responder)));
                let task_response_slot = Arc::clone(&response_slot);
                let task_connection = connection.clone();
                let spawned = connection.spawn(async move {
                    let run = prompt.run(request, task_connection);
                    tokio::pin!(run);
                    let result = tokio::select! {
                        biased;
                        () = cancellation.cancelled() => {
                            // Cancel only this frontend request, then retain its future
                            // through settlement and delivery before replying.
                            token.cancel();
                            run.await
                        }
                        result = &mut run => result,
                    };
                    let responder = task_response_slot
                        .lock()
                        .expect("ACP responder mutex poisoned")
                        .take()
                        .expect("spawned ACP prompt owns its responder");
                    responder.respond_with_result(result)
                });
                match spawned {
                    Ok(()) => Ok(()),
                    Err(error) => response_slot
                        .lock()
                        .expect("ACP responder mutex poisoned")
                        .take()
                        .expect("failed ACP prompt spawn retains its responder")
                        .respond_with_error(error),
                }
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_notification(
            async move |notification: CancelNotification, _connection: ConnectionTo<Client>| {
                cancel_state.require_initialized()?;
                cancel_state.sessions.cancel(&notification.session_id).await;
                Ok(())
            },
            agent_client_protocol::on_receive_notification!(),
        );

    let transport_result = tokio::select! {
        biased;
        signal = &mut interrupt => { signal?; Ok(()) }
        result = server.connect_to(Stdio::new()) => result,
    };
    state.sessions.shutdown_all().await;
    transport_result.map_err(|error| color_eyre::eyre::eyre!(error.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initialize_advertises_only_implemented_stable_capabilities() {
        let response = initialize_response(ProtocolVersion::V1);
        assert_eq!(response.protocol_version, ProtocolVersion::V1);
        assert_eq!(response.auth_methods, Vec::new());
        assert_eq!(response.agent_info.expect("agent info").name, "mimir");
        assert!(response.agent_capabilities.load_session);
        assert!(response.agent_capabilities.prompt_capabilities.image);
        assert!(!response.agent_capabilities.prompt_capabilities.audio);
        assert!(
            response
                .agent_capabilities
                .prompt_capabilities
                .embedded_context
        );
        assert!(response.agent_capabilities.mcp_capabilities.http);
        assert!(response.agent_capabilities.mcp_capabilities.sse);
        let sessions = response.agent_capabilities.session_capabilities;
        assert!(sessions.resume.is_some());
        assert!(sessions.close.is_some());
        assert!(sessions.list.is_some());
        assert!(sessions.delete.is_some());
        assert!(sessions.additional_directories.is_none());
    }

    #[test]
    fn unsupported_client_version_negotiates_latest_stable_v1() {
        let state = ServerState::new(
            crate::runtime::RuntimeHost::new(
                crate::config::ConfigStore::for_test(),
                crate::runtime::SessionFrontend::Acp,
            ),
            AcpArgs {
                project_trust_override: None,
            },
        );
        let request: InitializeRequest = serde_json::from_value(serde_json::json!({
            "protocolVersion": 77,
            "clientCapabilities": {}
        }))
        .expect("future version should parse");
        assert_eq!(
            state
                .initialize(request)
                .expect("negotiation")
                .protocol_version,
            ProtocolVersion::V1
        );
    }
}
