use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::Duration,
};

use serde_json::{Map, Value};

mod parse;
mod session;

use parse::parse_server;
pub(crate) use session::{SessionMcpServer, SessionMcpTransport};

use crate::trust::ProjectResource;
const MAX_SERVERS: usize = 100;

#[derive(Clone, PartialEq, Eq)]
pub(super) struct ServerConfig {
    pub(super) transport: TransportConfig,
    pub(super) connect_timeout: Duration,
    pub(super) request_timeout: Duration,
    pub(super) serialize_requests: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum TransportConfig {
    Stdio {
        command: String,
        args: Vec<String>,
        env: BTreeMap<String, String>,
        cwd: Option<PathBuf>,
    },
    Http {
        url: String,
        headers: BTreeMap<String, String>,
    },
    Sse {
        url: String,
        headers: BTreeMap<String, String>,
    },
}

impl TransportConfig {
    pub(super) const fn label(&self) -> &'static str {
        match self {
            Self::Stdio { .. } => "stdio",
            Self::Http { .. } => "http",
            Self::Sse { .. } => "sse",
        }
    }

    pub(super) fn redact_error(&self, error: impl std::fmt::Display) -> String {
        match self {
            Self::Http { .. } | Self::Sse { .. } => {
                "HTTP transport error (endpoint and headers redacted)".to_string()
            }
            Self::Stdio { env, .. } => {
                let mut error = error.to_string();
                let mut values = env
                    .values()
                    .filter(|value| !value.is_empty())
                    .collect::<Vec<_>>();
                values.sort_unstable_by_key(|value| std::cmp::Reverse(value.len()));
                for value in values {
                    error = error.replace(value, "[REDACTED]");
                }
                error
            }
        }
    }

    pub(super) const fn is_http(&self) -> bool {
        matches!(self, Self::Http { .. } | Self::Sse { .. })
    }
}

#[derive(Clone)]
pub(super) struct ConfigSource {
    pub(super) agent_dir: PathBuf,
    pub(super) cwd: PathBuf,
    pub(super) project_trusted: bool,
}

pub(super) struct LoadedConfig {
    pub(super) servers: BTreeMap<String, ServerConfig>,
    pub(super) warnings: Vec<String>,
}

pub(super) fn load(source: &ConfigSource) -> LoadedConfig {
    let paths = config_paths(source);
    load_paths(paths.iter().map(PathBuf::as_path))
}

fn config_paths(source: &ConfigSource) -> Vec<PathBuf> {
    let mut paths = Vec::with_capacity(4);
    if let Some(home) = dirs::home_dir() {
        paths.push(home.join(".config").join("mcp").join("mcp.json"));
    }
    paths.push(source.agent_dir.join("mcp.json"));
    if source.project_trusted {
        paths.push(ProjectResource::RootMcp.path(&source.cwd));
        paths.push(ProjectResource::MimirMcp.path(&source.cwd));
    }
    paths
}

fn load_paths<'a>(paths: impl IntoIterator<Item = &'a Path>) -> LoadedConfig {
    let mut merged = BTreeMap::<String, Map<String, Value>>::new();
    let mut warnings = Vec::new();
    for path in paths {
        merge_file(path, &mut merged, &mut warnings);
    }

    let mut servers = BTreeMap::new();
    let mut limit_reported = false;
    for (name, raw) in merged {
        match parse_server(&name, &raw, &mut warnings) {
            Ok(Some(server)) => {
                if servers.len() < MAX_SERVERS {
                    servers.insert(name, server);
                } else if !limit_reported {
                    warnings.push(format!(
                        "MCP configuration exceeds the {MAX_SERVERS}-server limit; additional valid servers were ignored"
                    ));
                    limit_reported = true;
                }
            }
            Ok(None) => {}
            Err(error) => warnings.push(format!("MCP server `{name}` is unavailable: {error}")),
        }
    }
    LoadedConfig { servers, warnings }
}

fn merge_file(
    path: &Path,
    merged: &mut BTreeMap<String, Map<String, Value>>,
    warnings: &mut Vec<String>,
) {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
        Err(error) => {
            warnings.push(format!(
                "Could not read MCP config {}: {error}",
                path.display()
            ));
            return;
        }
    };
    let root: Value = match serde_json::from_str(&text) {
        Ok(root) => root,
        Err(error) => {
            warnings.push(format!("Invalid MCP config {}: {error}", path.display()));
            return;
        }
    };
    let Some(entries) = root.get("mcpServers").and_then(Value::as_object) else {
        warnings.push(format!(
            "MCP config {} must contain an `mcpServers` object",
            path.display()
        ));
        return;
    };

    for (name, value) in entries {
        if value.is_null() {
            merged.remove(name);
            continue;
        }
        let Some(fields) = value.as_object() else {
            warnings.push(format!(
                "MCP server `{name}` in {} must be an object",
                path.display()
            ));
            continue;
        };
        let target = merged.entry(name.clone()).or_default();
        for (field, value) in fields {
            if value.is_null() {
                target.remove(field);
            } else {
                target.insert(field.clone(), value.clone());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::tempdir;

    use super::*;

    #[test]
    fn later_files_merge_fields_and_null_removes_inherited_fields() {
        let dir = tempdir().expect("tempdir");
        let first = dir.path().join("first.json");
        let second = dir.path().join("second.json");
        fs::write(
            &first,
            r#"{"mcpServers":{"docs":{"command":"first","args":["one"],"cwd":"/tmp"}}}"#,
        )
        .expect("write first");
        fs::write(
            &second,
            r#"{"mcpServers":{"docs":{"command":"second","cwd":null}}}"#,
        )
        .expect("write second");

        let loaded = load_paths([first.as_path(), second.as_path()]);
        assert!(loaded.warnings.is_empty());
        let server = loaded.servers.get("docs").expect("server");
        let TransportConfig::Stdio {
            command, args, cwd, ..
        } = &server.transport
        else {
            panic!("expected stdio")
        };
        assert_eq!(command, "second");
        assert_eq!(args, &["one"]);
        assert_eq!(cwd, &None);
    }

    #[test]
    fn invalid_server_does_not_hide_valid_siblings() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("mcp.json");
        fs::write(
            &path,
            r#"{"mcpServers":{"good":{"url":"https://example.com/mcp"},"bad name":{"command":"x"}}}"#,
        )
        .expect("write config");

        let loaded = load_paths([path.as_path()]);
        assert_eq!(loaded.servers.keys().collect::<Vec<_>>(), vec!["good"]);
        assert_eq!(loaded.warnings.len(), 1);
    }

    #[test]
    fn disabled_server_removes_effective_entry() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("mcp.json");
        fs::write(
            &path,
            r#"{"mcpServers":{"off":{"command":"ignored","enabled":false}}}"#,
        )
        .expect("write config");
        assert!(load_paths([path.as_path()]).servers.is_empty());
    }

    #[test]
    fn project_layers_are_loaded_only_when_trusted() {
        let source = ConfigSource {
            agent_dir: PathBuf::from("/agent"),
            cwd: PathBuf::from("/work"),
            project_trusted: false,
        };
        let untrusted = config_paths(&source);
        assert_eq!(untrusted.last(), Some(&PathBuf::from("/agent/mcp.json")));

        let trusted = config_paths(&ConfigSource {
            project_trusted: true,
            ..source
        });
        assert!(trusted.ends_with(&[
            PathBuf::from("/work/.mcp.json"),
            PathBuf::from("/work/.mimir/mcp.json"),
        ]));
    }

    #[test]
    fn missing_environment_variable_rejects_only_its_server() {
        let raw = serde_json::from_value::<Map<String, Value>>(serde_json::json!({
            "url": "https://example.com/${MIMIR_TEST_VARIABLE_THAT_DOES_NOT_EXIST_8AC7}"
        }))
        .expect("object");
        let Err(error) = parse_server("docs", &raw, &mut Vec::new()) else {
            panic!("missing environment variable should fail")
        };
        assert!(error.contains("MIMIR_TEST_VARIABLE_THAT_DOES_NOT_EXIST_8AC7"));
    }

    #[test]
    fn unknown_fields_are_reported_without_disabling_server() {
        let raw = serde_json::from_value::<Map<String, Value>>(serde_json::json!({
            "command": "mcp-server",
            "vendorExtension": true
        }))
        .expect("object");
        let mut warnings = Vec::new();
        assert!(
            parse_server("docs", &raw, &mut warnings)
                .expect("valid")
                .is_some()
        );
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("vendorExtension"));
    }

    #[test]
    fn request_serialization_is_explicit_and_defaults_off() {
        let default = serde_json::from_value::<Map<String, Value>>(serde_json::json!({
            "command": "mcp-server"
        }))
        .expect("object");
        let enabled = serde_json::from_value::<Map<String, Value>>(serde_json::json!({
            "command": "mcp-server",
            "serializeRequests": true
        }))
        .expect("object");

        assert!(
            !parse_server("default", &default, &mut Vec::new())
                .expect("valid")
                .expect("enabled")
                .serialize_requests
        );
        assert!(
            parse_server("serialized", &enabled, &mut Vec::new())
                .expect("valid")
                .expect("enabled")
                .serialize_requests
        );
    }

    #[test]
    fn remote_transport_defaults_to_http_and_requires_explicit_sse() {
        let http = serde_json::from_value::<Map<String, Value>>(serde_json::json!({
            "url": "https://example.com/mcp"
        }))
        .expect("object");
        let sse = serde_json::from_value::<Map<String, Value>>(serde_json::json!({
            "url": "https://example.com/events",
            "transport": "sse"
        }))
        .expect("object");

        let http = parse_server("http", &http, &mut Vec::new())
            .expect("valid")
            .expect("enabled");
        let sse = parse_server("sse", &sse, &mut Vec::new())
            .expect("valid")
            .expect("enabled");
        assert!(matches!(http.transport, TransportConfig::Http { .. }));
        assert!(matches!(sse.transport, TransportConfig::Sse { .. }));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
    )]
    fn transport_and_timeout_validation_matrix_covers_invalid_inputs_and_boundaries() {
        let invalid_cases = [
            (
                "neither transport",
                serde_json::json!({}),
                "configure one of `command` or `url`",
            ),
            (
                "both transports",
                serde_json::json!({ "command": "server", "url": "https://example.com/mcp" }),
                "configure either `command` or `url`, not both",
            ),
            (
                "ftp URL scheme",
                serde_json::json!({ "url": "ftp://example.com/mcp" }),
                "URL scheme must be http or https",
            ),
            (
                "file URL scheme",
                serde_json::json!({ "url": "file:///tmp/mcp.sock" }),
                "URL scheme must be http or https",
            ),
            (
                "invalid remote transport",
                serde_json::json!({ "url": "https://example.com/mcp", "transport": "stdio" }),
                "`transport` must be `http` or `sse`",
            ),
            (
                "transport on command",
                serde_json::json!({ "command": "server", "transport": "sse" }),
                "`transport` is only valid with `url`",
            ),
            (
                "zero connect timeout",
                serde_json::json!({ "command": "server", "connectTimeoutMs": 0 }),
                "`connectTimeoutMs` must be between 1 and 1800000 milliseconds",
            ),
            (
                "excessive connect timeout",
                serde_json::json!({ "command": "server", "connectTimeoutMs": 1_800_001 }),
                "`connectTimeoutMs` must be between 1 and 1800000 milliseconds",
            ),
            (
                "zero request timeout",
                serde_json::json!({ "command": "server", "requestTimeoutMs": 0 }),
                "`requestTimeoutMs` must be between 1 and 1800000 milliseconds",
            ),
            (
                "excessive request timeout",
                serde_json::json!({ "command": "server", "requestTimeoutMs": 1_800_001 }),
                "`requestTimeoutMs` must be between 1 and 1800000 milliseconds",
            ),
            (
                "command type",
                serde_json::json!({ "command": 7 }),
                "`command` must be a non-empty string",
            ),
            (
                "URL type",
                serde_json::json!({ "url": true }),
                "`url` must be a non-empty string",
            ),
            (
                "connect timeout type",
                serde_json::json!({ "command": "server", "connectTimeoutMs": "30" }),
                "`connectTimeoutMs` must be a positive integer",
            ),
            (
                "request timeout type",
                serde_json::json!({ "command": "server", "requestTimeoutMs": 1.5 }),
                "`requestTimeoutMs` must be a positive integer",
            ),
            (
                "serialization type",
                serde_json::json!({ "command": "server", "serializeRequests": [] }),
                "`serializeRequests` has the wrong type",
            ),
        ];

        for (case, value, expected_error) in invalid_cases {
            let raw = serde_json::from_value::<Map<String, Value>>(value).expect("object");
            let error = parse_server("diagnostic-case", &raw, &mut Vec::new())
                .err()
                .unwrap_or_else(|| panic!("{case} must be rejected"));
            assert_eq!(error, expected_error, "{case}");
        }

        for (field, millis) in [
            ("connectTimeoutMs", 1),
            ("connectTimeoutMs", 1_800_000),
            ("requestTimeoutMs", 1),
            ("requestTimeoutMs", 1_800_000),
        ] {
            let raw = serde_json::from_value::<Map<String, Value>>(serde_json::json!({
                "command": "server",
                field: millis
            }))
            .expect("object");
            let server = parse_server("timeout-boundary", &raw, &mut Vec::new())
                .expect("boundary must be valid")
                .expect("enabled server");
            let actual = if field == "connectTimeoutMs" {
                server.connect_timeout
            } else {
                server.request_timeout
            };
            assert_eq!(actual, Duration::from_millis(millis), "{field}={millis}");
        }
    }

    #[test]
    fn valid_server_count_is_capped_after_validation() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("mcp.json");
        let mut entries = Map::new();
        for index in 0..105 {
            entries.insert(
                format!("server{index:03}"),
                serde_json::json!({ "command": "mcp-server" }),
            );
        }
        fs::write(
            &path,
            serde_json::to_vec(&serde_json::json!({ "mcpServers": entries }))
                .expect("serialize config"),
        )
        .expect("write config");

        let loaded = load_paths([path.as_path()]);
        assert_eq!(loaded.servers.len(), MAX_SERVERS);
        assert_eq!(
            loaded
                .warnings
                .iter()
                .filter(|warning| warning.contains("server limit"))
                .count(),
            1
        );
    }

    #[test]
    fn http_errors_never_surface_transport_endpoint_or_headers() {
        let transport = TransportConfig::Http {
            url: "https://user:password@example.com/mcp?token=url-secret".to_string(),
            headers: BTreeMap::from([(
                "Authorization".to_string(),
                "Bearer header-secret".to_string(),
            )]),
        };
        let error = transport.redact_error(
            "request to https://user:password@example.com/mcp?token=url-secret failed with Bearer header-secret",
        );
        assert!(!error.contains("password"));
        assert!(!error.contains("url-secret"));
        assert!(!error.contains("header-secret"));
        assert_eq!(
            error,
            "HTTP transport error (endpoint and headers redacted)"
        );
    }

    #[test]
    fn stdio_errors_redact_configured_environment_values() {
        let transport = TransportConfig::Stdio {
            command: "server".to_string(),
            args: Vec::new(),
            env: BTreeMap::from([
                ("TOKEN".to_string(), "stdio-secret".to_string()),
                ("TOKEN_PREFIX".to_string(), "stdio".to_string()),
            ]),
            cwd: None,
        };
        let error = transport.redact_error("server rejected stdio-secret and stdio");
        assert_eq!(error, "server rejected [REDACTED] and [REDACTED]");
    }
}
