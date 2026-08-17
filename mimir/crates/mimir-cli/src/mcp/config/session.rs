use std::{
    collections::{BTreeMap, HashSet},
    path::PathBuf,
    time::Duration,
};

use super::{ServerConfig, TransportConfig};

const MAX_SERVERS: usize = 16;
const MAX_ARGS: usize = 128;
const MAX_FIELDS: usize = 128;
const MAX_FIELD_BYTES: usize = 16 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SessionMcpTransport {
    Stdio {
        command: PathBuf,
        args: Vec<String>,
        env: Vec<(String, String)>,
    },
    Http {
        url: String,
        headers: Vec<(String, String)>,
    },
    Sse {
        url: String,
        headers: Vec<(String, String)>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SessionMcpServer {
    name: String,
    transport: TransportConfig,
}

impl SessionMcpServer {
    pub(crate) fn validate(
        servers: impl IntoIterator<Item = (String, SessionMcpTransport)>,
    ) -> Result<Vec<Self>, String> {
        let mut names = HashSet::new();
        let mut validated = Vec::new();
        for (name, transport) in servers {
            if validated.len() >= MAX_SERVERS {
                return Err(format!(
                    "session MCP servers exceed the {MAX_SERVERS}-server limit"
                ));
            }
            super::parse::validate_server_name(&name)?;
            if !names.insert(name.clone()) {
                return Err(format!("session MCP server name `{name}` is repeated"));
            }
            let transport = match transport {
                SessionMcpTransport::Stdio { command, args, env } => {
                    if command.as_os_str().as_encoded_bytes().len() > MAX_FIELD_BYTES {
                        return Err(format!("MCP server `{name}` command exceeds safe bounds"));
                    }
                    if !command.is_absolute() || !command.is_file() {
                        return Err(format!(
                            "MCP server `{name}` command must be an existing absolute file"
                        ));
                    }
                    if args.len() > MAX_ARGS || args.iter().any(|value| invalid_value(value)) {
                        return Err(format!("MCP server `{name}` arguments exceed safe bounds"));
                    }
                    TransportConfig::Stdio {
                        command: command.to_string_lossy().into_owned(),
                        args,
                        env: unique_map(&name, "environment", env)?,
                        cwd: None,
                    }
                }
                SessionMcpTransport::Http { url, headers } => TransportConfig::Http {
                    url: validated_url(&name, &url)?,
                    headers: unique_map(&name, "headers", headers)?,
                },
                SessionMcpTransport::Sse { url, headers } => TransportConfig::Sse {
                    url: validated_url(&name, &url)?,
                    headers: unique_map(&name, "headers", headers)?,
                },
            };
            validated.push(Self { name, transport });
        }
        Ok(validated)
    }

    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    pub(in crate::mcp) fn into_config(self) -> (String, ServerConfig) {
        (
            self.name,
            ServerConfig {
                transport: self.transport,
                connect_timeout: Duration::from_secs(30),
                request_timeout: Duration::from_mins(5),
                serialize_requests: false,
            },
        )
    }
}

fn validated_url(name: &str, value: &str) -> Result<String, String> {
    if invalid_value(value) {
        return Err(format!("MCP server `{name}` URL exceeds safe bounds"));
    }
    let url =
        url::Url::parse(value).map_err(|_| format!("MCP server `{name}` has an invalid URL"))?;
    if !matches!(url.scheme(), "http" | "https")
        || !url.has_host()
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return Err(format!(
            "MCP server `{name}` URL must be credential-free HTTP(S)"
        ));
    }
    Ok(url.into())
}

fn unique_map(
    name: &str,
    field: &str,
    values: Vec<(String, String)>,
) -> Result<BTreeMap<String, String>, String> {
    if values.len() > MAX_FIELDS {
        return Err(format!("MCP server `{name}` {field} exceeds safe bounds"));
    }
    let mut map = BTreeMap::new();
    for (key, value) in values {
        if key.is_empty()
            || key.contains(['=', '\0'])
            || invalid_value(&key)
            || invalid_value(&value)
        {
            return Err(format!("MCP server `{name}` {field} exceeds safe bounds"));
        }
        if map.insert(key.clone(), value).is_some() {
            return Err(format!("MCP server `{name}` repeats {field} key `{key}`"));
        }
    }
    Ok(map)
}

fn invalid_value(value: &str) -> bool {
    value.len() > MAX_FIELD_BYTES || value.contains('\0')
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stdio(name: &str) -> (String, SessionMcpTransport) {
        (
            name.to_string(),
            SessionMcpTransport::Stdio {
                command: std::env::current_exe().expect("test executable"),
                args: Vec::new(),
                env: Vec::new(),
            },
        )
    }

    #[test]
    fn validates_all_session_transport_kinds() {
        let servers = SessionMcpServer::validate([
            stdio("local"),
            (
                "remote".into(),
                SessionMcpTransport::Http {
                    url: "https://example.com/mcp".into(),
                    headers: vec![("Authorization".into(), "secret".into())],
                },
            ),
            (
                "events".into(),
                SessionMcpTransport::Sse {
                    url: "https://example.com/events".into(),
                    headers: Vec::new(),
                },
            ),
        ])
        .expect("all transports");
        assert_eq!(servers.len(), 3);
    }

    #[test]
    fn rejects_duplicates_credentials_and_unbounded_fields() {
        assert!(SessionMcpServer::validate([stdio("same"), stdio("same")]).is_err());
        assert!(
            SessionMcpServer::validate([(
                "bad".into(),
                SessionMcpTransport::Http {
                    url: "https://user:password@example.com/mcp".into(),
                    headers: Vec::new(),
                },
            )])
            .is_err()
        );
        assert!(
            SessionMcpServer::validate([(
                "bad-header".into(),
                SessionMcpTransport::Sse {
                    url: "https://example.com/events".into(),
                    headers: vec![("X".into(), "a".repeat(MAX_FIELD_BYTES + 1))],
                },
            )])
            .is_err()
        );
    }
}
