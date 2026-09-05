//! Mcp host interface.

use super::{
    GuestStore, MCP_RUNTIME_MAX_OWNED_OPERATIONS, McpRequest, McpResponse, McpTerminal, Ordering,
    Resource, agent_types, host_mcp_runtime,
};

impl host_mcp_runtime::Host for GuestStore {
    fn servers(&mut self) -> Vec<host_mcp_runtime::Server> {
        self.activation()
            .mcp_runtime
            .as_ref()
            .expect("declared MCP Runtime service is available")
            .catalog()
            .into_iter()
            .map(|server| host_mcp_runtime::Server {
                name: server.name,
                connected: server.connected,
                capabilities: server.capabilities.map(|capabilities| {
                    host_mcp_runtime::Capabilities {
                        tools: capabilities.tools,
                        resources: capabilities.resources,
                        resource_subscriptions: capabilities.resource_subscriptions,
                        prompts: capabilities.prompts,
                        completion: capabilities.completion,
                        logging: capabilities.logging,
                    }
                }),
            })
            .collect()
    }
}

impl host_mcp_runtime::HostWithStore<GuestStore> for wasmtime::component::HasSelf<GuestStore> {
    fn list_tools(
        access: wasmtime::component::Access<GuestStore>,
        call_context: super::CallContext,
        server: String,
        cursor: Option<String>,
    ) -> Result<host_mcp_runtime::PendingOperation, String> {
        GuestStore::start_mcp_operation(
            access,
            &call_context,
            McpRequest::ListTools { server, cursor },
        )
    }
    fn call_tool(
        access: wasmtime::component::Access<GuestStore>,
        call_context: super::CallContext,
        server: String,
        name: String,
        arguments: agent_types::JsonValue,
    ) -> Result<host_mcp_runtime::PendingOperation, String> {
        GuestStore::start_mcp_operation(
            access,
            &call_context,
            McpRequest::CallTool {
                server,
                name,
                arguments,
            },
        )
    }
    fn list_resources(
        access: wasmtime::component::Access<GuestStore>,
        call_context: super::CallContext,
        server: String,
        cursor: Option<String>,
    ) -> Result<host_mcp_runtime::PendingOperation, String> {
        GuestStore::start_mcp_operation(
            access,
            &call_context,
            McpRequest::ListResources { server, cursor },
        )
    }
    fn list_resource_templates(
        access: wasmtime::component::Access<GuestStore>,
        call_context: super::CallContext,
        server: String,
        cursor: Option<String>,
    ) -> Result<host_mcp_runtime::PendingOperation, String> {
        GuestStore::start_mcp_operation(
            access,
            &call_context,
            McpRequest::ListResourceTemplates { server, cursor },
        )
    }
    fn read_resource(
        access: wasmtime::component::Access<GuestStore>,
        call_context: super::CallContext,
        server: String,
        uri: String,
    ) -> Result<host_mcp_runtime::PendingOperation, String> {
        GuestStore::start_mcp_operation(
            access,
            &call_context,
            McpRequest::ReadResource { server, uri },
        )
    }
    fn subscribe_resource(
        access: wasmtime::component::Access<GuestStore>,
        call_context: super::CallContext,
        server: String,
        uri: String,
    ) -> Result<host_mcp_runtime::PendingOperation, String> {
        GuestStore::start_mcp_operation(
            access,
            &call_context,
            McpRequest::SubscribeResource { server, uri },
        )
    }
    fn unsubscribe_resource(
        access: wasmtime::component::Access<GuestStore>,
        call_context: super::CallContext,
        server: String,
        uri: String,
    ) -> Result<host_mcp_runtime::PendingOperation, String> {
        GuestStore::start_mcp_operation(
            access,
            &call_context,
            McpRequest::UnsubscribeResource { server, uri },
        )
    }
    fn list_prompts(
        access: wasmtime::component::Access<GuestStore>,
        call_context: super::CallContext,
        server: String,
        cursor: Option<String>,
    ) -> Result<host_mcp_runtime::PendingOperation, String> {
        GuestStore::start_mcp_operation(
            access,
            &call_context,
            McpRequest::ListPrompts { server, cursor },
        )
    }
    fn get_prompt(
        access: wasmtime::component::Access<GuestStore>,
        call_context: super::CallContext,
        server: String,
        name: String,
        arguments: agent_types::JsonValue,
    ) -> Result<host_mcp_runtime::PendingOperation, String> {
        GuestStore::start_mcp_operation(
            access,
            &call_context,
            McpRequest::GetPrompt {
                server,
                name,
                arguments,
            },
        )
    }
    fn direct_call(
        access: wasmtime::component::Access<GuestStore>,
        call_context: super::CallContext,
        server: String,
        method: String,
        parameters: agent_types::JsonValue,
    ) -> Result<host_mcp_runtime::PendingOperation, String> {
        GuestStore::start_mcp_operation(
            access,
            &call_context,
            McpRequest::Direct {
                server,
                method,
                parameters,
            },
        )
    }
}

impl host_mcp_runtime::HostOperation for GuestStore {
    fn cancel(&mut self, operation: Resource<host_mcp_runtime::Operation>) {
        if let Some(operation) = self.mcp_operations.get(&operation.rep()) {
            operation.cancel();
        }
    }

    fn drop(&mut self, operation: Resource<host_mcp_runtime::Operation>) -> wasmtime::Result<()> {
        let operation = self
            .mcp_operations
            .remove(&operation.rep())
            .ok_or_else(|| wasmtime::Error::msg("unknown MCP Runtime operation resource"))?;
        operation.cancel();
        self.dropped_mcp_operations.push(operation);
        Ok(())
    }
}

impl GuestStore {
    pub(super) fn start_mcp_operation(
        mut access: wasmtime::component::Access<GuestStore>,
        call_context: &super::CallContext,
        request: McpRequest,
    ) -> Result<host_mcp_runtime::PendingOperation, String> {
        let store = access.get();
        store
            .dropped_mcp_operations
            .retain(|operation| !operation.is_finished());
        if store.mcp_operations.len() >= MCP_RUNTIME_MAX_OWNED_OPERATIONS {
            return Err("MCP Runtime operation resource limit reached".to_string());
        }
        let operation_context = store.call_context(call_context)?.operation.clone();
        let activation = store.activation().clone();
        let service = activation
            .mcp_runtime
            .as_ref()
            .expect("declared MCP Runtime service is available");
        let sequence = activation.next_operation.fetch_add(1, Ordering::Relaxed);
        let context = operation_context.mcp_call(
            &activation.activation_id,
            sequence,
            tokio_util::sync::CancellationToken::default(),
        );
        let mut operation = service.start(request, context, &activation.runtime)?;
        let rep = store.next_mcp_operation_rep;
        store.next_mcp_operation_rep = store
            .next_mcp_operation_rep
            .checked_add(1)
            .ok_or_else(|| "MCP Runtime operation identity exhausted".to_string())?;
        let progress = operation.take_events();
        let completion = operation.completion();
        store.mcp_operations.insert(rep, operation);
        let progress =
            wasmtime::component::StreamReader::new(&mut access, super::stream::Events(progress))
                .map_err(|error| error.to_string())?;
        let completion = wasmtime::component::FutureReader::new(&mut access, async move {
            Ok::<_, wasmtime::Error>(host_mcp_terminal(completion.await))
        })
        .map_err(|error| error.to_string())?;
        Ok(host_mcp_runtime::PendingOperation {
            operation: Resource::new_own(rep),
            progress,
            completion,
        })
    }
}

fn host_mcp_response(response: McpResponse) -> host_mcp_runtime::Response {
    match response {
        McpResponse::Tools(value) => host_mcp_runtime::Response::Tools(value),
        McpResponse::Tool(value) => host_mcp_runtime::Response::Tool(value),
        McpResponse::Resources(value) => host_mcp_runtime::Response::Resources(value),
        McpResponse::ResourceTemplates(value) => {
            host_mcp_runtime::Response::ResourceTemplates(value)
        }
        McpResponse::Resource(value) => host_mcp_runtime::Response::ResourceResult(value),
        McpResponse::Subscribed => host_mcp_runtime::Response::Subscribed,
        McpResponse::Unsubscribed => host_mcp_runtime::Response::Unsubscribed,
        McpResponse::Prompts(value) => host_mcp_runtime::Response::Prompts(value),
        McpResponse::Prompt(value) => host_mcp_runtime::Response::Prompt(value),
        McpResponse::Direct(value) => host_mcp_runtime::Response::Direct(value),
    }
}

fn host_mcp_terminal(terminal: McpTerminal) -> host_mcp_runtime::Terminal {
    match terminal {
        McpTerminal::Complete(response) => {
            host_mcp_runtime::Terminal::Complete(host_mcp_response(response))
        }
        McpTerminal::Cancelled => host_mcp_runtime::Terminal::Cancelled,
        McpTerminal::Deadline => host_mcp_runtime::Terminal::Deadline,
        McpTerminal::Failed(error) => host_mcp_runtime::Terminal::Failed(error),
    }
}
