use agent_client_protocol::schema::v1::McpServer;

use crate::mcp::SessionMcpServer;

use super::error::invalid_params;

pub(crate) fn session_mcp_servers(
    servers: &[McpServer],
) -> agent_client_protocol::Result<Vec<SessionMcpServer>> {
    let stdio = servers
        .iter()
        .map(|server| {
            let McpServer::Stdio(server) = server else {
                return Err(invalid_params(
                    "only stdio MCP servers are supported; HTTP and SSE are unavailable",
                ));
            };
            Ok((
                server.name.clone(),
                server.command.clone(),
                server.args.clone(),
                server
                    .env
                    .iter()
                    .map(|variable| (variable.name.clone(), variable.value.clone()))
                    .collect(),
            ))
        })
        .collect::<agent_client_protocol::Result<Vec<_>>>()?;

    SessionMcpServer::new_many(stdio).map_err(invalid_params)
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_client_protocol::schema::v1::{
        EnvVariable, McpServerHttp, McpServerSse, McpServerStdio,
    };

    #[test]
    fn translates_stdio_and_delegates_domain_validation() {
        let executable = std::env::current_exe().expect("test executable path");
        let stdio = McpServer::Stdio(
            McpServerStdio::new("local", executable).env(vec![EnvVariable::new("A", "1")]),
        );

        let translated = session_mcp_servers(&[stdio]).expect("valid stdio server");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].name(), "local");
    }

    #[test]
    fn rejects_http_and_sse_transports() {
        let http = McpServer::Http(McpServerHttp::new("http", "https://example.com/mcp"));
        let sse = McpServer::Sse(McpServerSse::new("sse", "https://example.com/sse"));

        assert!(session_mcp_servers(&[http]).is_err());
        assert!(session_mcp_servers(&[sse]).is_err());
    }

    #[test]
    fn rejects_duplicate_names_and_environment_keys_at_domain_boundary() {
        let executable = std::env::current_exe().expect("test executable path");
        let first = McpServer::Stdio(McpServerStdio::new("local", executable.clone()));
        let second = McpServer::Stdio(McpServerStdio::new("local", executable.clone()));
        assert!(session_mcp_servers(&[first, second]).is_err());

        let duplicate_env = McpServer::Stdio(
            McpServerStdio::new("env", executable)
                .env(vec![EnvVariable::new("A", "1"), EnvVariable::new("A", "2")]),
        );
        assert!(session_mcp_servers(&[duplicate_env]).is_err());
    }
}
