use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{Map, Value};

use crate::trust::ProjectResource;
const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_mins(5);
const MAX_REQUEST_TIMEOUT: Duration = Duration::from_mins(30);
const MAX_SERVERS: usize = 100;

#[derive(Clone, PartialEq, Eq)]
pub(super) struct ServerConfig {
    pub(super) transport: TransportConfig,
    pub(super) connect_timeout: Duration,
    pub(super) request_timeout: Duration,
    pub(super) allow_in_plan_mode: bool,
    pub(super) serialize_requests: bool,
}

#[derive(Clone, PartialEq, Eq)]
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
}

impl TransportConfig {
    pub(super) const fn label(&self) -> &'static str {
        match self {
            Self::Stdio { .. } => "stdio",
            Self::Http { .. } => "http",
        }
    }

    pub(super) fn redact_error(&self, error: impl std::fmt::Display) -> String {
        match self {
            Self::Http { .. } => "HTTP transport error (endpoint and headers redacted)".to_string(),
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
        matches!(self, Self::Http { .. })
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

fn parse_server(
    name: &str,
    raw: &Map<String, Value>,
    warnings: &mut Vec<String>,
) -> Result<Option<ServerConfig>, String> {
    validate_server_name(name)?;
    if raw.get("enabled").and_then(Value::as_bool) == Some(false) {
        return Ok(None);
    }
    reject_wrong_type(raw, "enabled", Value::is_boolean)?;

    let known = BTreeSet::from([
        "command",
        "args",
        "env",
        "cwd",
        "url",
        "headers",
        "enabled",
        "connectTimeoutMs",
        "requestTimeoutMs",
        "allowInPlanMode",
        "serializeRequests",
    ]);
    let unknown = raw
        .keys()
        .filter(|field| !known.contains(field.as_str()))
        .cloned()
        .collect::<Vec<_>>();
    if !unknown.is_empty() {
        warnings.push(format!(
            "MCP server `{name}` ignores unknown fields: {}",
            unknown.join(", ")
        ));
    }

    let command = optional_string(raw, "command")?;
    let url = optional_string(raw, "url")?;
    let transport = match (command, url) {
        (Some(command), None) => TransportConfig::Stdio {
            command: expand_env(&command)?,
            args: string_array(raw, "args")?
                .into_iter()
                .map(|arg| expand_env(&arg))
                .collect::<Result<_, _>>()?,
            env: string_map(raw, "env")?
                .into_iter()
                .map(|(key, value)| Ok((key, expand_env(&value)?)))
                .collect::<Result<_, String>>()?,
            cwd: optional_string(raw, "cwd")?
                .map(|cwd| expand_env(&cwd).and_then(|cwd| expand_home(&cwd)))
                .transpose()?
                .map(PathBuf::from),
        },
        (None, Some(url)) => {
            let url = expand_env(&url)?;
            let parsed = url::Url::parse(&url).map_err(|error| format!("invalid URL: {error}"))?;
            if !matches!(parsed.scheme(), "http" | "https") {
                return Err("URL scheme must be http or https".to_string());
            }
            let headers = string_map(raw, "headers")?
                .into_iter()
                .map(|(key, value)| Ok((key, expand_env(&value)?)))
                .collect::<Result<_, String>>()?;
            TransportConfig::Http { url, headers }
        }
        (Some(_), Some(_)) => {
            return Err("configure either `command` or `url`, not both".to_string());
        }
        (None, None) => return Err("configure one of `command` or `url`".to_string()),
    };

    let connect_timeout = timeout(
        raw,
        "connectTimeoutMs",
        DEFAULT_CONNECT_TIMEOUT,
        MAX_REQUEST_TIMEOUT,
    )?;
    let request_timeout = timeout(
        raw,
        "requestTimeoutMs",
        DEFAULT_REQUEST_TIMEOUT,
        MAX_REQUEST_TIMEOUT,
    )?;
    reject_wrong_type(raw, "allowInPlanMode", Value::is_boolean)?;
    reject_wrong_type(raw, "serializeRequests", Value::is_boolean)?;
    Ok(Some(ServerConfig {
        transport,
        connect_timeout,
        request_timeout,
        allow_in_plan_mode: raw
            .get("allowInPlanMode")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        serialize_requests: raw
            .get("serializeRequests")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    }))
}

fn validate_server_name(name: &str) -> Result<(), String> {
    if name.is_empty()
        || name.len() > 64
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return Err("name must contain 1-64 ASCII letters, digits, `_`, or `-`".to_string());
    }
    Ok(())
}

fn timeout(
    raw: &Map<String, Value>,
    field: &str,
    default: Duration,
    maximum: Duration,
) -> Result<Duration, String> {
    let Some(value) = raw.get(field) else {
        return Ok(default);
    };
    let millis = value
        .as_u64()
        .ok_or_else(|| format!("`{field}` must be a positive integer"))?;
    let timeout = Duration::from_millis(millis);
    if timeout.is_zero() || timeout > maximum {
        return Err(format!(
            "`{field}` must be between 1 and {} milliseconds",
            maximum.as_millis()
        ));
    }
    Ok(timeout)
}

fn optional_string(raw: &Map<String, Value>, field: &str) -> Result<Option<String>, String> {
    raw.get(field)
        .map(|value| {
            value
                .as_str()
                .filter(|value| !value.is_empty())
                .map(str::to_string)
                .ok_or_else(|| format!("`{field}` must be a non-empty string"))
        })
        .transpose()
}

fn string_array(raw: &Map<String, Value>, field: &str) -> Result<Vec<String>, String> {
    let Some(value) = raw.get(field) else {
        return Ok(Vec::new());
    };
    value
        .as_array()
        .ok_or_else(|| format!("`{field}` must be an array of strings"))?
        .iter()
        .map(|value| {
            value
                .as_str()
                .map(str::to_string)
                .ok_or_else(|| format!("`{field}` must contain only strings"))
        })
        .collect()
}

fn string_map(raw: &Map<String, Value>, field: &str) -> Result<BTreeMap<String, String>, String> {
    let Some(value) = raw.get(field) else {
        return Ok(BTreeMap::new());
    };
    value
        .as_object()
        .ok_or_else(|| format!("`{field}` must be an object of string values"))?
        .iter()
        .map(|(key, value)| {
            value
                .as_str()
                .map(|value| (key.clone(), value.to_string()))
                .ok_or_else(|| format!("`{field}.{key}` must be a string"))
        })
        .collect()
}

fn reject_wrong_type(
    raw: &Map<String, Value>,
    field: &str,
    predicate: impl FnOnce(&Value) -> bool,
) -> Result<(), String> {
    if raw.get(field).is_some_and(|value| !predicate(value)) {
        Err(format!("`{field}` has the wrong type"))
    } else {
        Ok(())
    }
}

fn expand_env(value: &str) -> Result<String, String> {
    if let Some(name) = value.strip_prefix("$env:")
        && !name.is_empty()
        && !name.contains(['/', '\\', '$', '{', '}'])
    {
        return std::env::var(name)
            .map_err(|_| format!("environment variable `{name}` is not set"));
    }

    let mut output = String::with_capacity(value.len());
    let mut rest = value;
    while let Some(start) = rest.find("${") {
        output.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let Some(end) = after.find('}') else {
            return Err("unterminated environment variable expression".to_string());
        };
        let name = &after[..end];
        if name.is_empty() {
            return Err("environment variable name cannot be empty".to_string());
        }
        let replacement =
            std::env::var(name).map_err(|_| format!("environment variable `{name}` is not set"))?;
        output.push_str(&replacement);
        rest = &after[end + 1..];
    }
    output.push_str(rest);
    Ok(output)
}

fn expand_home(value: &str) -> Result<String, String> {
    if value == "~" {
        return dirs::home_dir()
            .map(|home| home.to_string_lossy().into_owned())
            .ok_or_else(|| "home directory is unavailable".to_string());
    }
    if let Some(suffix) = value
        .strip_prefix("~/")
        .or_else(|| value.strip_prefix("~\\"))
    {
        return dirs::home_dir()
            .map(|home| home.join(suffix).to_string_lossy().into_owned())
            .ok_or_else(|| "home directory is unavailable".to_string());
    }
    Ok(value.to_string())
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
    fn plan_mode_opt_in_is_explicit_and_defaults_off() {
        let default = serde_json::from_value::<Map<String, Value>>(serde_json::json!({
            "command": "mcp-server"
        }))
        .expect("object");
        let enabled = serde_json::from_value::<Map<String, Value>>(serde_json::json!({
            "command": "mcp-server",
            "allowInPlanMode": true
        }))
        .expect("object");

        assert!(
            !parse_server("default", &default, &mut Vec::new())
                .expect("valid")
                .expect("enabled")
                .allow_in_plan_mode
        );
        assert!(
            parse_server("enabled", &enabled, &mut Vec::new())
                .expect("valid")
                .expect("enabled")
                .allow_in_plan_mode
        );
    }

    #[test]
    fn plan_mode_opt_in_rejects_non_boolean_values() {
        let raw = serde_json::from_value::<Map<String, Value>>(serde_json::json!({
            "command": "mcp-server",
            "allowInPlanMode": "yes"
        }))
        .expect("object");

        let Err(error) = parse_server("invalid", &raw, &mut Vec::new()) else {
            panic!("wrong type should fail")
        };
        assert!(error.contains("allowInPlanMode"));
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
    fn transport_exclusivity_and_timeout_cap_are_validated() {
        let both = serde_json::from_value::<Map<String, Value>>(serde_json::json!({
            "command": "server",
            "url": "https://example.com/mcp"
        }))
        .expect("object");
        assert!(parse_server("both", &both, &mut Vec::new()).is_err());

        let excessive = serde_json::from_value::<Map<String, Value>>(serde_json::json!({
            "command": "server",
            "requestTimeoutMs": 1_800_001
        }))
        .expect("object");
        assert!(parse_server("slow", &excessive, &mut Vec::new()).is_err());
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
