use std::{
    collections::{BTreeMap, HashSet},
    path::PathBuf,
    time::Duration,
};

use super::{ServerConfig, TransportConfig};

const MAX_SERVERS: usize = 16;
const MAX_ARGS: usize = 128;
const MAX_ENV: usize = 128;
const MAX_FIELD_BYTES: usize = 16 * 1024;

/// One validated client-supplied stdio MCP server scoped to a single Mimir session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SessionMcpServer {
    name: String,
    command: PathBuf,
    args: Vec<String>,
    env: BTreeMap<String, String>,
}

impl SessionMcpServer {
    pub(crate) fn new_many(
        servers: impl IntoIterator<Item = (String, PathBuf, Vec<String>, Vec<(String, String)>)>,
    ) -> Result<Vec<Self>, String> {
        let mut names = HashSet::new();
        let mut validated = Vec::new();
        for (name, command, args, env) in servers {
            if validated.len() >= MAX_SERVERS {
                return Err(format!(
                    "session MCP servers exceed the {MAX_SERVERS}-server limit"
                ));
            }
            super::parse::validate_server_name(&name)?;
            if !names.insert(name.clone()) {
                return Err(format!("session MCP server name `{name}` is repeated"));
            }
            if command.as_os_str().as_encoded_bytes().len() > MAX_FIELD_BYTES {
                return Err(format!("MCP server `{name}` command exceeds safe bounds"));
            }
            if !command.is_absolute() {
                return Err(format!(
                    "MCP server `{name}` command must be an absolute path"
                ));
            }
            if !command.is_file() {
                return Err(format!(
                    "MCP server `{name}` command does not name an existing file"
                ));
            }
            if args.len() > MAX_ARGS || args.iter().any(|arg| invalid_bounded_value(arg)) {
                return Err(format!("MCP server `{name}` arguments exceed safe bounds"));
            }
            let mut normalized_env = BTreeMap::new();
            if env.len() > MAX_ENV {
                return Err(format!(
                    "MCP server `{name}` environment exceeds safe bounds"
                ));
            }
            for (key, value) in env {
                if invalid_environment_key(&key)
                    || invalid_bounded_value(&value)
                    || key.contains('=')
                {
                    return Err(format!(
                        "MCP server `{name}` environment exceeds safe bounds"
                    ));
                }
                if normalized_env.insert(key.clone(), value).is_some() {
                    return Err(format!(
                        "MCP server `{name}` repeats environment key `{key}`"
                    ));
                }
            }
            validated.push(Self {
                name,
                command,
                args,
                env: normalized_env,
            });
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
                transport: TransportConfig::Stdio {
                    command: self.command.to_string_lossy().into_owned(),
                    args: self.args,
                    env: self.env,
                    cwd: None,
                },
                connect_timeout: Duration::from_secs(30),
                request_timeout: Duration::from_mins(5),
                allow_in_plan_mode: false,
                serialize_requests: false,
            },
        )
    }
}

fn invalid_bounded_value(value: &str) -> bool {
    value.len() > MAX_FIELD_BYTES || value.contains('\0')
}

fn invalid_environment_key(value: &str) -> bool {
    value.is_empty() || invalid_bounded_value(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_empty_arguments_and_environment_values() {
        let executable = std::env::current_exe().expect("test executable");
        let servers = SessionMcpServer::new_many([(
            "empty-values".to_string(),
            executable,
            vec![String::new()],
            vec![("EMPTY".to_string(), String::new())],
        )])
        .expect("empty process values are valid");
        assert_eq!(servers.len(), 1);
    }

    fn server(name: impl Into<String>) -> (String, PathBuf, Vec<String>, Vec<(String, String)>) {
        (
            name.into(),
            std::env::current_exe().expect("test executable"),
            Vec::new(),
            Vec::new(),
        )
    }

    #[test]
    fn accepts_collection_and_field_boundaries() {
        let mut servers = (0..MAX_SERVERS)
            .map(|index| server(format!("server-{index}")))
            .collect::<Vec<_>>();
        servers[0].0 = "n".repeat(64);
        servers[0].2 = vec!["a".repeat(MAX_FIELD_BYTES); MAX_ARGS];
        servers[0].3 = (0..MAX_ENV)
            .map(|index| (format!("KEY_{index}"), "v".repeat(MAX_FIELD_BYTES)))
            .collect();

        assert_eq!(
            SessionMcpServer::new_many(servers)
                .expect("boundary-sized session MCP declarations should be valid")
                .len(),
            MAX_SERVERS
        );
    }

    #[test]
    fn rejects_values_beyond_collection_and_field_boundaries() {
        assert!(
            SessionMcpServer::new_many(
                (0..=MAX_SERVERS).map(|index| server(format!("server-{index}")))
            )
            .is_err()
        );

        let declaration = server("n".repeat(65));
        assert!(SessionMcpServer::new_many([declaration]).is_err());

        let mut declaration = server("server");
        declaration.1 = PathBuf::from(format!("/{}", "x".repeat(MAX_FIELD_BYTES)));
        let command_error = SessionMcpServer::new_many([declaration])
            .expect_err("overlong command should be rejected");
        assert!(command_error.contains("command exceeds safe bounds"));

        let mut declaration = server("server");
        declaration.2 = vec!["arg".into(); MAX_ARGS + 1];
        assert!(SessionMcpServer::new_many([declaration]).is_err());

        let mut declaration = server("server");
        declaration.2 = vec!["a".repeat(MAX_FIELD_BYTES + 1)];
        assert!(SessionMcpServer::new_many([declaration]).is_err());

        let mut declaration = server("server");
        declaration.3 = (0..=MAX_ENV)
            .map(|index| (format!("KEY_{index}"), "value".into()))
            .collect();
        assert!(SessionMcpServer::new_many([declaration]).is_err());

        let mut declaration = server("server");
        declaration.3 = vec![("KEY".into(), "v".repeat(MAX_FIELD_BYTES + 1))];
        assert!(SessionMcpServer::new_many([declaration]).is_err());
    }

    #[test]
    fn rejects_relative_commands_and_duplicate_names_or_environment() {
        let mut relative = server("relative");
        relative.1 = "tool".into();
        assert!(SessionMcpServer::new_many([relative]).is_err());

        assert!(SessionMcpServer::new_many([server("same"), server("same")]).is_err());

        let mut duplicate_env = server("duplicate-env");
        duplicate_env.3 = vec![("KEY".into(), "one".into()), ("KEY".into(), "two".into())];
        assert!(SessionMcpServer::new_many([duplicate_env]).is_err());
    }
}
