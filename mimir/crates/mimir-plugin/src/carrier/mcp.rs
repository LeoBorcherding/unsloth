//! Mcp host interface.

use super::{
    GuestStore, MCP_RUNTIME_MAX_OWNED_OPERATIONS, McpPull, McpRequest, McpResponse, McpTerminal,
    Ordering, Resource, agent_types, host_mcp_runtime,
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

    fn list_tools(
        &mut self,
        server: String,
        cursor: Option<String>,
    ) -> Result<Resource<host_mcp_runtime::Operation>, String> {
        self.start_mcp_operation(McpRequest::ListTools { server, cursor })
    }
    fn call_tool(
        &mut self,
        server: String,
        name: String,
        arguments: agent_types::JsonValue,
    ) -> Result<Resource<host_mcp_runtime::Operation>, String> {
        self.start_mcp_operation(McpRequest::CallTool {
            server,
            name,
            arguments,
        })
    }
    fn list_resources(
        &mut self,
        server: String,
        cursor: Option<String>,
    ) -> Result<Resource<host_mcp_runtime::Operation>, String> {
        self.start_mcp_operation(McpRequest::ListResources { server, cursor })
    }
    fn list_resource_templates(
        &mut self,
        server: String,
        cursor: Option<String>,
    ) -> Result<Resource<host_mcp_runtime::Operation>, String> {
        self.start_mcp_operation(McpRequest::ListResourceTemplates { server, cursor })
    }
    fn read_resource(
        &mut self,
        server: String,
        uri: String,
    ) -> Result<Resource<host_mcp_runtime::Operation>, String> {
        self.start_mcp_operation(McpRequest::ReadResource { server, uri })
    }
    fn subscribe_resource(
        &mut self,
        server: String,
        uri: String,
    ) -> Result<Resource<host_mcp_runtime::Operation>, String> {
        self.start_mcp_operation(McpRequest::SubscribeResource { server, uri })
    }
    fn unsubscribe_resource(
        &mut self,
        server: String,
        uri: String,
    ) -> Result<Resource<host_mcp_runtime::Operation>, String> {
        self.start_mcp_operation(McpRequest::UnsubscribeResource { server, uri })
    }
    fn list_prompts(
        &mut self,
        server: String,
        cursor: Option<String>,
    ) -> Result<Resource<host_mcp_runtime::Operation>, String> {
        self.start_mcp_operation(McpRequest::ListPrompts { server, cursor })
    }
    fn get_prompt(
        &mut self,
        server: String,
        name: String,
        arguments: agent_types::JsonValue,
    ) -> Result<Resource<host_mcp_runtime::Operation>, String> {
        self.start_mcp_operation(McpRequest::GetPrompt {
            server,
            name,
            arguments,
        })
    }
    fn direct_call(
        &mut self,
        server: String,
        method: String,
        parameters: agent_types::JsonValue,
    ) -> Result<Resource<host_mcp_runtime::Operation>, String> {
        self.start_mcp_operation(McpRequest::Direct {
            server,
            method,
            parameters,
        })
    }
}

impl host_mcp_runtime::HostOperation for GuestStore {
    fn pull(
        &mut self,
        operation: Resource<host_mcp_runtime::Operation>,
        limit: u32,
    ) -> Result<host_mcp_runtime::OperationPoll, String> {
        self.mcp_operations
            .get(&operation.rep())
            .ok_or_else(|| "unknown MCP Runtime operation resource".to_string())?
            .pull(limit)
            .map(host_mcp_pull)
    }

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
        &mut self,
        request: McpRequest,
    ) -> Result<Resource<host_mcp_runtime::Operation>, String> {
        self.dropped_mcp_operations
            .retain(|operation| !operation.is_finished());
        if self.mcp_operations.len() >= MCP_RUNTIME_MAX_OWNED_OPERATIONS {
            return Err("MCP Runtime operation resource limit reached".to_string());
        }
        let operation_context = self.operation_context().clone();
        let activation = self.activation().clone();
        let service = activation
            .mcp_runtime
            .as_ref()
            .expect("declared MCP Runtime service is available");
        let sequence = activation.next_operation.fetch_add(1, Ordering::Relaxed);
        let context = operation_context.mcp_call(
            &activation.activation_id,
            sequence,
            crate::McpCancellation::default(),
        );
        let operation = service.start(request, context, &activation.runtime)?;
        let rep = self.next_mcp_operation_rep;
        self.next_mcp_operation_rep = self
            .next_mcp_operation_rep
            .checked_add(1)
            .ok_or_else(|| "MCP Runtime operation identity exhausted".to_string())?;
        self.mcp_operations.insert(rep, operation);
        Ok(Resource::new_own(rep))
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

fn host_mcp_pull(pull: McpPull) -> host_mcp_runtime::OperationPoll {
    match pull {
        McpPull::Pending => host_mcp_runtime::OperationPoll::Pending,
        McpPull::Progress(events) => host_mcp_runtime::OperationPoll::ProgressEvents(
            events
                .into_iter()
                .map(|event| host_mcp_runtime::Progress {
                    progress: event.progress,
                    total: event.total,
                    message: event.message,
                })
                .collect(),
        ),
        McpPull::Terminal(terminal) => host_mcp_runtime::OperationPoll::Terminal(match terminal {
            McpTerminal::Complete(response) => {
                host_mcp_runtime::Terminal::Complete(host_mcp_response(response))
            }
            McpTerminal::Cancelled => host_mcp_runtime::Terminal::Cancelled,
            McpTerminal::Deadline => host_mcp_runtime::Terminal::Deadline,
            McpTerminal::Failed(error) => host_mcp_runtime::Terminal::Failed(error),
        }),
    }
}
