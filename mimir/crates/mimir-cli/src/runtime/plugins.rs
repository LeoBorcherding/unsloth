use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

#[cfg(test)]
use mimir_plugin::DiagnosticStage;
use mimir_plugin::{CatalogScan, DiagnosticSeverity, FoundationDiagnostic, Frontend, Package};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value};

use crate::{config::ConfigStore, trust::ProjectResource};

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum PluginUsageGrant {
    #[default]
    Denied,
    CurrentSession,
    Global,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SelectedPlugin {
    pub(crate) package: Package,
    pub(crate) config: Value,
    pub(crate) usage: PluginUsageGrant,
    pub(crate) memory_limit: mimir_plugin::GuestMemoryLimit,
    pub(crate) state_limit: mimir_plugin::PluginStateLimit,
}

/// Effective desired state computed from one fresh catalog and settings scan.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct PluginSelectionPlan {
    selected: Vec<SelectedPlugin>,
    diagnostics: Vec<String>,
    blocked_ids: BTreeSet<String>,
    block_all: bool,
}

impl PluginSelectionPlan {
    pub(crate) fn selected(&self) -> &[SelectedPlugin] {
        &self.selected
    }

    pub(crate) fn diagnostics(&self) -> &[String] {
        &self.diagnostics
    }

    pub(crate) fn blocks_removal(&self, id: &str) -> bool {
        self.block_all || self.blocked_ids.contains(id)
    }
}

/// Keep lifecycle details available for debugging without turning informational
/// service notes into user-facing startup warnings.
#[expect(
    clippy::needless_pass_by_value,
    reason = "startup drains owned diagnostics into frontend-attributed messages"
)]
pub(crate) fn startup_diagnostic(
    diagnostic: FoundationDiagnostic,
    frontend: Frontend,
) -> Option<String> {
    tracing::debug!(diagnostic = %diagnostic.attributed(frontend), "plugin startup diagnostic");
    match diagnostic.severity {
        DiagnosticSeverity::Info => None,
        DiagnosticSeverity::Warning | DiagnosticSeverity::Error => Some(format!(
            "{} {} ({}): {}",
            diagnostic.plugin_id,
            diagnostic.severity.as_str(),
            diagnostic.code,
            diagnostic.message,
        )),
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct SettingsEnvelope {
    enabled: Option<bool>,
    #[serde(default, deserialize_with = "deserialize_config")]
    config: ConfigOverride,
    usage: Option<PluginUsageGrant>,
    #[serde(rename = "memoryLimitMiB")]
    memory_limit: Option<mimir_plugin::GuestMemoryLimit>,
    #[serde(rename = "stateLimitMiB")]
    state_limit: Option<mimir_plugin::PluginStateLimit>,
}

#[derive(Clone, Debug, Default)]
struct PluginSettings {
    entries: BTreeMap<String, SettingsEnvelope>,
    invalid_ids: std::collections::BTreeSet<String>,
    invalid_all: bool,
}

impl PluginSettings {
    fn invalid_for(&self, id: &str) -> bool {
        self.invalid_all || self.invalid_ids.contains(id)
    }
}

#[derive(Clone, Debug, Default)]
struct ConfigOverride(Option<Value>);

fn deserialize_config<'de, D>(deserializer: D) -> Result<ConfigOverride, D::Error>
where
    D: Deserializer<'de>,
{
    Value::deserialize(deserializer).map(|value| ConfigOverride(Some(value)))
}

/// Resolves the effective usage grant from current settings. This deliberately
/// rereads both trusted sources for every authorization decision so revocation
/// applies to already-mounted plugin activations.
pub(crate) fn current_plugin_usage_grant(
    store: &ConfigStore,
    cwd: &Path,
    project_trusted: bool,
    frontend: Frontend,
    plugin_id: &str,
) -> PluginUsageGrant {
    let mut diagnostics = Vec::new();
    let global = read_plugin_settings(&store.settings_path(), frontend, &mut diagnostics, true);
    let project = if project_trusted {
        read_plugin_settings(
            &ProjectResource::Settings.path(cwd),
            frontend,
            &mut diagnostics,
            false,
        )
    } else {
        PluginSettings::default()
    };
    if global.invalid_for(plugin_id) || project.invalid_for(plugin_id) {
        return PluginUsageGrant::Denied;
    }
    let global = global.entries.get(plugin_id);
    let project = project.entries.get(plugin_id);
    let enabled = global.and_then(|entry| entry.enabled).unwrap_or(true)
        && project.and_then(|entry| entry.enabled).unwrap_or(true);
    if !enabled {
        return PluginUsageGrant::Denied;
    }
    project
        .and_then(|entry| entry.usage)
        .or_else(|| global.and_then(|entry| entry.usage))
        .unwrap_or_default()
}

pub(crate) fn select_plugins(
    store: &ConfigStore,
    cwd: &Path,
    project_trusted: bool,
    frontend: Frontend,
    lifetime: mimir_plugin::PluginLifetime,
) -> PluginSelectionPlan {
    PluginSelectionPlan::from_catalog(
        store,
        cwd,
        project_trusted,
        frontend,
        lifetime,
        &CatalogScan::scan(&store.agent_dir().join("plugins")),
    )
}

impl PluginSelectionPlan {
    /// Reuse a request's package discovery for desired and live projections.
    pub(crate) fn from_catalog(
        store: &ConfigStore,
        cwd: &Path,
        project_trusted: bool,
        frontend: Frontend,
        lifetime: mimir_plugin::PluginLifetime,
        catalog: &CatalogScan,
    ) -> Self {
        let catalog_root = store.agent_dir().join("plugins");
        let CatalogScan {
            packages,
            diagnostics: catalog_diagnostics,
        } = catalog;
        let mut blocked_ids = catalog_diagnostics
            .iter()
            .filter_map(|diagnostic| {
                diagnostic.plugin_id.clone().or_else(|| {
                    diagnostic
                        .package_path
                        .file_name()
                        .and_then(|name| name.to_str())
                        .filter(|id| mimir_plugin::valid_plugin_id(id))
                        .map(str::to_owned)
                })
            })
            .collect::<BTreeSet<_>>();
        let mut block_all = catalog_diagnostics.iter().any(|diagnostic| {
            diagnostic.plugin_id.is_none() && diagnostic.package_path == catalog_root
        });
        let mut diagnostics = catalog_diagnostics
            .iter()
            .map(|diagnostic| diagnostic.attributed(frontend))
            .collect::<Vec<_>>();

        let global = read_plugin_settings(&store.settings_path(), frontend, &mut diagnostics, true);
        let project = if project_trusted && lifetime == mimir_plugin::PluginLifetime::Session {
            {
                read_plugin_settings(
                    &ProjectResource::Settings.path(cwd),
                    frontend,
                    &mut diagnostics,
                    false,
                )
            }
        } else {
            PluginSettings::default()
        };

        block_all |= global.invalid_all || project.invalid_all;
        blocked_ids.extend(global.invalid_ids.iter().cloned());
        blocked_ids.extend(project.invalid_ids.iter().cloned());
        let explicitly_disabled = global
            .entries
            .iter()
            .filter_map(|(id, settings)| (settings.enabled == Some(false)).then_some(id.clone()))
            .chain(project.entries.iter().filter_map(|(id, settings)| {
                (settings.enabled == Some(false)).then_some(id.clone())
            }))
            .collect::<BTreeSet<_>>();
        for id in &explicitly_disabled {
            blocked_ids.remove(id);
        }
        let installed = packages
            .iter()
            .map(|package| package.id.as_str())
            .collect::<std::collections::BTreeSet<_>>();
        for (source, settings) in [("global", &global), ("project", &project)] {
            for id in settings
                .entries
                .keys()
                .filter(|id| !installed.contains(id.as_str()))
            {
                diagnostics.push(attributed(
                    id,
                    &catalog_root.join(id),
                    frontend,
                    "settings",
                    &format!("{source} settings reference an absent installed plugin ID"),
                ));
            }
        }

        let mut selected = packages
            .iter()
            .filter(|package| package.lifetime == lifetime)
            .filter_map(|package| {
                select_package(package, frontend, &global, &project, &mut diagnostics)
            })
            .collect::<Vec<_>>();
        selected.sort_by(|left, right| left.package.id.cmp(&right.package.id));
        diagnostics.sort();
        PluginSelectionPlan {
            selected,
            diagnostics,
            blocked_ids,
            block_all,
        }
    }
}

fn select_package(
    package: &Package,
    frontend: Frontend,
    global: &PluginSettings,
    project: &PluginSettings,
    diagnostics: &mut Vec<String>,
) -> Option<SelectedPlugin> {
    if global.invalid_for(&package.id) || project.invalid_for(&package.id) {
        if !package.frontends.contains(&frontend) {
            diagnostics.push(attributed(
                &package.id,
                &package.package_path,
                frontend,
                "selection",
                "package does not apply to this frontend",
            ));
        }
        return None;
    }
    let global = global.entries.get(&package.id);
    let project = project.entries.get(&package.id);
    let enabled = global.and_then(|settings| settings.enabled).unwrap_or(true)
        && project
            .and_then(|settings| settings.enabled)
            .unwrap_or(true);
    let reason = if !enabled {
        Some("disabled by effective settings")
    } else if !package.frontends.contains(&frontend) {
        Some("package does not apply to this frontend")
    } else {
        None
    };
    if let Some(reason) = reason {
        diagnostics.push(attributed(
            &package.id,
            &package.package_path,
            frontend,
            "selection",
            reason,
        ));
        return None;
    }
    let mut config = Value::Object(Map::new());
    if let Some(value) = global.and_then(|settings| settings.config.0.as_ref()) {
        merge_json(&mut config, value);
    }
    if let Some(value) = project.and_then(|settings| settings.config.0.as_ref()) {
        merge_json(&mut config, value);
    }
    config.sort_all_objects();
    Some(SelectedPlugin {
        state_limit: global
            .and_then(|settings| settings.state_limit)
            .unwrap_or_default(),
        memory_limit: global
            .and_then(|settings| settings.memory_limit)
            .unwrap_or_default(),
        package: package.clone(),
        config,
        usage: project
            .and_then(|settings| settings.usage)
            .or_else(|| global.and_then(|settings| settings.usage))
            .unwrap_or_default(),
    })
}

/// Validate and save one source envelope, preserving unrelated settings. Policy
/// precedence remains in `select_plugins`; saving never implies live application.
pub(crate) fn save_plugin_settings(
    store: &ConfigStore,
    cwd: &Path,
    project_trusted: bool,
    document: &crate::config::DocumentSnapshot,
    id: &str,
    value: Value,
) -> Result<(), String> {
    if !mimir_plugin::valid_plugin_id(id) {
        return Err("invalid plugin ID".into());
    }
    let global = document.path()
        == std::path::absolute(store.settings_path()).map_err(|error| error.to_string())?;
    if !global {
        if !project_trusted
            || document.path()
                != std::path::absolute(ProjectResource::Settings.path(cwd))
                    .map_err(|error| error.to_string())?
        {
            return Err("plugin policy target is not a trusted settings source".into());
        }
        let catalog = CatalogScan::scan(&store.agent_dir().join("plugins"));
        if catalog.packages.iter().any(|package| {
            package.id == id && package.lifetime == mimir_plugin::PluginLifetime::Runtime
        }) {
            return Err("runtime-lifetime plugin policy is global only".into());
        }
    }
    let parsed: SettingsEnvelope = serde_json::from_value(value.clone())
        .map_err(|_| "invalid plugin settings envelope".to_string())?;
    if !global && (parsed.memory_limit.is_some() || parsed.state_limit.is_some()) {
        return Err("memoryLimitMiB and stateLimitMiB are global only".into());
    }
    document
        .update(|root| {
            let plugins = root
                .entry("plugins")
                .or_insert_with(|| Value::Object(Map::new()));
            let plugins = plugins
                .as_object_mut()
                .ok_or_else(|| std::io::Error::other("plugins must be an object"))?;
            plugins.insert(id.into(), value);
            Ok(())
        })
        .map_err(|error| error.to_string())?;
    Ok(())
}

fn read_plugin_settings(
    path: &Path,
    frontend: Frontend,
    diagnostics: &mut Vec<String>,
    global: bool,
) -> PluginSettings {
    let source = match fs::read_to_string(path) {
        Ok(source) => source,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return PluginSettings::default();
        }
        Err(error) => {
            diagnostics.push(attributed(
                "<unknown>",
                path,
                frontend,
                "settings",
                &format!("cannot read settings: {error}"),
            ));
            return PluginSettings {
                invalid_all: true,
                ..PluginSettings::default()
            };
        }
    };
    let root: Value = match serde_json::from_str(&source) {
        Ok(root) => root,
        Err(error) => {
            diagnostics.push(attributed(
                "<unknown>",
                path,
                frontend,
                "settings",
                &format!("invalid settings JSON: {error}"),
            ));
            return PluginSettings {
                invalid_all: true,
                ..PluginSettings::default()
            };
        }
    };
    let Some(entries) = root.get("plugins") else {
        return PluginSettings::default();
    };
    let Some(entries) = entries.as_object() else {
        diagnostics.push(attributed(
            "<unknown>",
            path,
            frontend,
            "settings",
            "plugins must be an object keyed by plugin ID",
        ));
        return PluginSettings {
            invalid_all: true,
            ..PluginSettings::default()
        };
    };

    let mut parsed = PluginSettings::default();
    for (id, value) in entries {
        if !mimir_plugin::valid_plugin_id(id) {
            diagnostics.push(attributed(
                id,
                path,
                frontend,
                "settings",
                "settings key is not a valid plugin ID",
            ));
            parsed.invalid_ids.insert(id.clone());
            continue;
        }
        match serde_json::from_value::<SettingsEnvelope>(value.clone()) {
            Ok(envelope) => {
                if !global && (envelope.memory_limit.is_some() || envelope.state_limit.is_some()) {
                    diagnostics.push(attributed(
                        id,
                        path,
                        frontend,
                        "settings",
                        "memoryLimitMiB and stateLimitMiB are host policy; set them in global settings only",
                    ));
                    parsed.invalid_ids.insert(id.clone());
                    continue;
                }
                parsed.entries.insert(id.clone(), envelope);
            }
            Err(error) => {
                diagnostics.push(attributed(
                    id,
                    path,
                    frontend,
                    "settings",
                    &format!("invalid plugin settings: {error}"),
                ));
                parsed.invalid_ids.insert(id.clone());
            }
        }
    }
    parsed
}

fn merge_json(base: &mut Value, overlay: &Value) {
    match (base, overlay) {
        (Value::Object(base), Value::Object(overlay)) => {
            for (key, value) in overlay {
                match base.get_mut(key) {
                    Some(base_value) => merge_json(base_value, value),
                    None => {
                        base.insert(key.clone(), value.clone());
                    }
                }
            }
        }
        (base, overlay) => base.clone_from(overlay),
    }
}

fn attributed(id: &str, path: &Path, frontend: Frontend, stage: &str, message: &str) -> String {
    format!(
        "plugin={id} path={} frontend={} stage={stage}: {message}",
        path.display(),
        frontend.as_str()
    )
}

#[cfg(test)]
mod tests {
    #[test]
    fn management_policy_preserves_settings_and_rejects_stale_or_untrusted_edits() {
        use crate::config::DocumentSnapshot;
        let dir = tempfile::tempdir().unwrap();
        let store = ConfigStore::from_agent_dir(dir.path());
        let document = DocumentSnapshot::read(&store.settings_path()).unwrap();
        document
            .update(|root| {
                root.insert("theme".into(), Value::String("test".into()));
                Ok(())
            })
            .unwrap();
        assert!(
            save_plugin_settings(
                &store,
                dir.path(),
                true,
                &document,
                "com.example.test",
                serde_json::json!({"enabled": false})
            )
            .is_err()
        );
        let document = DocumentSnapshot::read(&store.settings_path()).unwrap();
        save_plugin_settings(
            &store,
            dir.path(),
            true,
            &document,
            "com.example.test",
            serde_json::json!({"enabled": false}),
        )
        .unwrap();
        let saved = DocumentSnapshot::read(&store.settings_path()).unwrap();
        assert_eq!(saved.value()["theme"], "test");
        assert_eq!(
            saved.value()["plugins"]["com.example.test"]["enabled"],
            false
        );
        let project = DocumentSnapshot::read(&ProjectResource::Settings.path(dir.path())).unwrap();
        assert!(
            save_plugin_settings(
                &store,
                dir.path(),
                false,
                &project,
                "com.example.test",
                serde_json::json!({"enabled": true})
            )
            .is_err()
        );
        for policy in [
            serde_json::json!({"memoryLimitMiB": 256}),
            serde_json::json!({"stateLimitMiB": 32}),
        ] {
            assert!(
                save_plugin_settings(
                    &store,
                    dir.path(),
                    true,
                    &project,
                    "com.example.test",
                    policy
                )
                .is_err()
            );
        }
        assert!(!ProjectResource::Settings.path(dir.path()).exists());
    }

    use super::*;
    use std::path::PathBuf;

    #[tokio::test]
    async fn startup_diagnostics_hide_info_but_preserve_readable_warnings_and_errors() {
        let temp = tempfile::tempdir().unwrap();
        let context = mimir_runtime::Context::new();
        let mount = context
            .mount(std::sync::Arc::new(mimir_plugin::FoundationHost::new(
                temp.path().to_path_buf(),
                Frontend::Tui,
                "session",
                temp.path(),
                mimir_tools::prompt_context::PromptContextRegistry::new(),
            )))
            .await
            .unwrap();

        for frontend in [Frontend::Tui, Frontend::Acp, Frontend::Headless] {
            let warnings = [
                (
                    DiagnosticSeverity::Info,
                    "host-system.recovery-boundary",
                    "external effects are not rolled back",
                ),
                (DiagnosticSeverity::Warning, "quota", "cache is almost full"),
                (DiagnosticSeverity::Error, "load", "cannot read source"),
            ]
            .into_iter()
            .filter_map(|(severity, code, message)| {
                startup_diagnostic(
                    FoundationDiagnostic {
                        plugin_id: "com.example.plugin".to_string(),
                        owner: mount.id(),
                        generation: 99,
                        operation_id: "operation-opaque-id".to_string(),
                        severity,
                        code: code.to_string(),
                        message: message.to_string(),
                    },
                    frontend,
                )
            })
            .collect::<Vec<_>>();

            assert_eq!(
                warnings,
                [
                    "com.example.plugin warning (quota): cache is almost full",
                    "com.example.plugin error (load): cannot read source",
                ]
            );
        }
        context.shutdown().await;
    }

    fn install(agent: &Path, id: &str, frontends: Option<&str>) {
        let package = agent.join("plugins").join(id);
        fs::create_dir_all(&package).unwrap();
        let frontends =
            frontends.map_or_else(String::new, |value| format!("frontends = [{value}]\n"));
        fs::write(
            package.join(mimir_plugin::MANIFEST_FILE_NAME),
            format!(
                "manifest_version = 1\nid = {id:?}\nversion = \"1.0.0\"\nartifact = \"plugin.wasm\"\n{frontends}",
            ),
        )
        .unwrap();
        fs::write(package.join("plugin.wasm"), b"component").unwrap();
    }

    #[test]
    fn selection_layers_trusted_settings_and_recursively_merges_config() {
        let temp = tempfile::tempdir().unwrap();
        let agent = temp.path().join("agent");
        let cwd = temp.path().join("project");
        fs::create_dir_all(cwd.join(".mimir")).unwrap();
        install(&agent, "com.example.plugin", None);
        fs::write(agent.join("settings.json"), r#"{"plugins":{"com.example.plugin":{"enabled":true,"config":{"nested":{"left":1},"array":[1]}}}}"#).unwrap();
        fs::write(cwd.join(".mimir/settings.json"), r#"{"plugins":{"com.example.plugin":{"enabled":true,"config":{"nested":{"right":2},"array":[2],"value":null}}}}"#).unwrap();

        let plan = select_plugins(
            &ConfigStore::from_agent_dir(&agent),
            &cwd,
            true,
            Frontend::Tui,
            mimir_plugin::PluginLifetime::Session,
        );

        assert_eq!(plan.selected.len(), 1);
        assert_eq!(
            plan.selected[0].config,
            serde_json::json!({"array":[2],"nested":{"left":1,"right":2},"value":null})
        );
        assert!(plan.diagnostics.is_empty());
    }

    #[test]
    fn memory_limit_is_global_host_policy_and_not_guest_configuration() {
        let temp = tempfile::tempdir().unwrap();
        let agent = temp.path().join("agent");
        let cwd = temp.path().join("project");
        fs::create_dir_all(cwd.join(".mimir")).unwrap();
        install(&agent, "com.example.large", None);
        install(&agent, "com.example.default", None);
        fs::write(
            agent.join("settings.json"),
            r#"{"plugins":{"com.example.large":{"memoryLimitMiB":256,"config":{"x":1}}}}"#,
        )
        .unwrap();
        let select = |trusted| {
            select_plugins(
                &ConfigStore::from_agent_dir(&agent),
                &cwd,
                trusted,
                Frontend::Headless,
                mimir_plugin::PluginLifetime::Session,
            )
        };
        let plan = select(true);
        assert!(plan.diagnostics.is_empty());
        let large = plan
            .selected
            .iter()
            .find(|p| p.package.id == "com.example.large")
            .unwrap();
        assert_eq!(
            large.memory_limit,
            mimir_plugin::GuestMemoryLimit::try_from(256).unwrap()
        );
        assert_eq!(large.config, serde_json::json!({"x":1}));
        assert_eq!(
            plan.selected[0].memory_limit,
            mimir_plugin::GuestMemoryLimit::default()
        );
        fs::write(
            cwd.join(".mimir/settings.json"),
            r#"{"plugins":{"com.example.large":{"memoryLimitMiB":512}}}"#,
        )
        .unwrap();
        assert_eq!(select(false).selected, plan.selected);
        let rejected = select(true);
        assert_eq!(rejected.selected.len(), 1);
        assert!(
            rejected
                .diagnostics
                .iter()
                .any(|d| d.contains("global settings only"))
        );
        assert!(rejected.blocks_removal("com.example.large"));
        fs::write(agent.join("settings.json"), "{}").unwrap();
        assert!(
            select(false)
                .selected
                .iter()
                .all(|p| p.memory_limit == mimir_plugin::GuestMemoryLimit::default())
        );
    }

    #[test]
    fn state_limit_is_global_host_policy_and_preserves_default_siblings() {
        let temp = tempfile::tempdir().unwrap();
        let agent = temp.path().join("agent");
        let cwd = temp.path().join("project");
        fs::create_dir_all(cwd.join(".mimir")).unwrap();
        install(&agent, "com.example.history", None);
        install(&agent, "com.example.default", None);
        fs::write(
            agent.join("settings.json"),
            r#"{"plugins":{"com.example.history":{"stateLimitMiB":32,"config":{"x":1}}}}"#,
        )
        .unwrap();
        let select = |trusted| {
            select_plugins(
                &ConfigStore::from_agent_dir(&agent),
                &cwd,
                trusted,
                Frontend::Headless,
                mimir_plugin::PluginLifetime::Session,
            )
        };
        let plan = select(true);
        assert!(plan.diagnostics.is_empty());
        let history = plan
            .selected
            .iter()
            .find(|p| p.package.id == "com.example.history")
            .unwrap();
        assert_eq!(
            history.state_limit,
            mimir_plugin::PluginStateLimit::try_from(32).unwrap()
        );
        assert_eq!(history.config, serde_json::json!({"x":1}));
        assert_eq!(
            plan.selected[0].state_limit,
            mimir_plugin::PluginStateLimit::default()
        );
        fs::write(
            cwd.join(".mimir/settings.json"),
            r#"{"plugins":{"com.example.history":{"stateLimitMiB":256}}}"#,
        )
        .unwrap();
        assert_eq!(select(false).selected, plan.selected);
        let rejected = select(true);
        assert_eq!(rejected.selected.len(), 1);
        assert!(
            rejected
                .diagnostics
                .iter()
                .any(|d| d.contains("global settings only"))
        );
        assert!(rejected.blocks_removal("com.example.history"));
        fs::write(agent.join("settings.json"), "{}").unwrap();
        assert!(
            select(false)
                .selected
                .iter()
                .all(|p| p.state_limit == mimir_plugin::PluginStateLimit::default())
        );
    }

    #[test]
    fn state_limit_rejects_invalid_values() {
        for value in ["0", "257", "-1", "1.5", "\"32\"", "true"] {
            assert!(
                serde_json::from_str::<SettingsEnvelope>(&format!(
                    r#"{{"stateLimitMiB":{value}}}"#
                ))
                .is_err(),
                "accepted {value}"
            );
        }
        for value in [1, 32, 256] {
            assert!(
                serde_json::from_str::<SettingsEnvelope>(&format!(
                    r#"{{"stateLimitMiB":{value}}}"#
                ))
                .is_ok()
            );
        }
    }

    #[test]
    fn memory_limit_rejects_invalid_values() {
        for value in ["0", "4097", "-1", "1.5", "\"256\"", "true"] {
            assert!(
                serde_json::from_str::<SettingsEnvelope>(&format!(
                    r#"{{"memoryLimitMiB":{value}}}"#
                ))
                .is_err(),
                "accepted {value}"
            );
        }
        for value in [1, 64, 256, 4096] {
            assert!(
                serde_json::from_str::<SettingsEnvelope>(&format!(
                    r#"{{"memoryLimitMiB":{value}}}"#
                ))
                .is_ok()
            );
        }
    }

    #[test]
    fn usage_scope_is_denied_by_default_and_only_explicit_trusted_settings_widen_it() {
        let temp = tempfile::tempdir().unwrap();
        let agent = temp.path().join("agent");
        let cwd = temp.path().join("project");
        fs::create_dir_all(cwd.join(".mimir")).unwrap();
        install(&agent, "com.example.plugin", None);

        let denied = select_plugins(
            &ConfigStore::from_agent_dir(&agent),
            &cwd,
            true,
            Frontend::Tui,
            mimir_plugin::PluginLifetime::Session,
        );
        assert_eq!(denied.selected[0].usage, PluginUsageGrant::Denied);

        fs::write(
            agent.join("settings.json"),
            r#"{"plugins":{"com.example.plugin":{"usage":"current_session"}}}"#,
        )
        .unwrap();
        fs::write(
            cwd.join(".mimir/settings.json"),
            r#"{"plugins":{"com.example.plugin":{"usage":"global"}}}"#,
        )
        .unwrap();
        let untrusted = select_plugins(
            &ConfigStore::from_agent_dir(&agent),
            &cwd,
            false,
            Frontend::Tui,
            mimir_plugin::PluginLifetime::Session,
        );
        assert_eq!(
            untrusted.selected[0].usage,
            PluginUsageGrant::CurrentSession
        );
        let trusted = select_plugins(
            &ConfigStore::from_agent_dir(&agent),
            &cwd,
            true,
            Frontend::Tui,
            mimir_plugin::PluginLifetime::Session,
        );
        assert_eq!(trusted.selected[0].usage, PluginUsageGrant::Global);
    }

    #[test]
    fn usage_scope_revocation_is_visible_without_reselecting_plugins() {
        let temp = tempfile::tempdir().unwrap();
        let agent = temp.path().join("agent");
        let cwd = temp.path().join("project");
        fs::create_dir_all(cwd.join(".mimir")).unwrap();
        install(&agent, "com.example.plugin", None);
        let store = ConfigStore::from_agent_dir(&agent);
        fs::write(
            store.settings_path(),
            r#"{"plugins":{"com.example.plugin":{"usage":"global"}}}"#,
        )
        .unwrap();
        assert_eq!(
            current_plugin_usage_grant(&store, &cwd, true, Frontend::Tui, "com.example.plugin"),
            PluginUsageGrant::Global
        );

        fs::write(
            cwd.join(".mimir/settings.json"),
            r#"{"plugins":{"com.example.plugin":{"usage":"denied"}}}"#,
        )
        .unwrap();
        assert_eq!(
            current_plugin_usage_grant(&store, &cwd, true, Frontend::Tui, "com.example.plugin"),
            PluginUsageGrant::Denied
        );

        fs::write(
            cwd.join(".mimir/settings.json"),
            r#"{"plugins":{"com.example.plugin":{"usage":"current_session"}}}"#,
        )
        .unwrap();
        assert_eq!(
            current_plugin_usage_grant(&store, &cwd, true, Frontend::Tui, "com.example.plugin"),
            PluginUsageGrant::CurrentSession
        );
    }

    #[test]
    fn trusted_project_cannot_override_a_global_disable() {
        let temp = tempfile::tempdir().unwrap();
        let agent = temp.path().join("agent");
        let cwd = temp.path().join("project");
        fs::create_dir_all(cwd.join(".mimir")).unwrap();
        install(&agent, "com.example.plugin", None);
        fs::write(
            agent.join("settings.json"),
            r#"{"plugins":{"com.example.plugin":{"enabled":false}}}"#,
        )
        .unwrap();
        fs::write(
            cwd.join(".mimir/settings.json"),
            r#"{"plugins":{"com.example.plugin":{"enabled":true}}}"#,
        )
        .unwrap();

        let plan = select_plugins(
            &ConfigStore::from_agent_dir(&agent),
            &cwd,
            true,
            Frontend::Headless,
            mimir_plugin::PluginLifetime::Session,
        );

        assert!(plan.selected.is_empty());
        assert_eq!(plan.diagnostics.len(), 1);
        assert!(plan.diagnostics[0].contains("disabled by effective settings"));
    }

    #[test]
    fn untrusted_project_settings_are_ignored_and_absent_ids_are_diagnostic() {
        let temp = tempfile::tempdir().unwrap();
        let agent = temp.path().join("agent");
        let cwd = temp.path().join("project");
        fs::create_dir_all(cwd.join(".mimir")).unwrap();
        install(&agent, "com.example.plugin", None);
        fs::write(
            agent.join("settings.json"),
            r#"{"plugins":{"com.absent.plugin":{"enabled":true}}}"#,
        )
        .unwrap();
        fs::write(
            cwd.join(".mimir/settings.json"),
            r#"{"plugins":{"com.example.plugin":{"enabled":false}}}"#,
        )
        .unwrap();

        let plan = select_plugins(
            &ConfigStore::from_agent_dir(&agent),
            &cwd,
            false,
            Frontend::Headless,
            mimir_plugin::PluginLifetime::Session,
        );

        assert_eq!(plan.selected.len(), 1);
        assert_eq!(plan.diagnostics.len(), 1);
        assert!(plan.diagnostics[0].contains("com.absent.plugin"));
        assert!(plan.diagnostics[0].contains("frontend=headless"));
    }

    #[test]
    fn frontend_applicability_and_strict_settings_are_diagnostic() {
        let temp = tempfile::tempdir().unwrap();
        let agent = temp.path().join("agent");
        install(&agent, "com.example.tui", Some("\"tui\""));
        fs::write(
            agent.join("settings.json"),
            r#"{"plugins":{"com.example.tui":{"enabled":true,"unknown":1}}}"#,
        )
        .unwrap();

        let plan = select_plugins(
            &ConfigStore::from_agent_dir(&agent),
            Path::new("."),
            false,
            Frontend::Acp,
            mimir_plugin::PluginLifetime::Session,
        );

        assert!(plan.selected.is_empty());
        assert_eq!(plan.diagnostics.len(), 2);
        assert!(
            plan.diagnostics
                .iter()
                .all(|diagnostic| diagnostic.contains("frontend=acp"))
        );
    }

    #[test]
    fn invalid_plugin_envelope_is_diagnostic_and_isolates_that_package() {
        let temp = tempfile::tempdir().unwrap();
        let agent = temp.path().join("agent");
        install(&agent, "com.example.plugin", None);
        fs::write(
            agent.join("settings.json"),
            r#"{"plugins":{"com.example.plugin":{"enabled":"false"}}}"#,
        )
        .unwrap();

        let plan = select_plugins(
            &ConfigStore::from_agent_dir(&agent),
            Path::new("."),
            false,
            Frontend::Tui,
            mimir_plugin::PluginLifetime::Session,
        );

        assert!(plan.selected.is_empty());
        assert_eq!(plan.diagnostics.len(), 1);
        assert!(plan.diagnostics[0].contains("plugin=com.example.plugin"));
        assert!(plan.diagnostics[0].contains("stage=settings"));
    }

    #[test]
    fn malformed_settings_file_or_plugins_container_isolates_installed_packages() {
        for source in ["{", r#"{"plugins":[]}"#] {
            let temp = tempfile::tempdir().unwrap();
            let agent = temp.path().join("agent");
            install(&agent, "com.example.plugin", None);
            fs::write(agent.join("settings.json"), source).unwrap();

            let plan = select_plugins(
                &ConfigStore::from_agent_dir(&agent),
                Path::new("."),
                false,
                Frontend::Headless,
                mimir_plugin::PluginLifetime::Session,
            );

            assert!(plan.selected.is_empty(), "{source}");
            assert_eq!(plan.diagnostics.len(), 1, "{source}");
            assert!(plan.diagnostics[0].contains("frontend=headless"));
            assert!(plan.diagnostics[0].contains("stage=settings"));
        }
    }

    #[test]
    fn each_call_rescans_catalog() {
        let temp = tempfile::tempdir().unwrap();
        let agent = temp.path().join("agent");
        let store = ConfigStore::from_agent_dir(&agent);
        let first = select_plugins(
            &store,
            Path::new("."),
            false,
            Frontend::Tui,
            mimir_plugin::PluginLifetime::Session,
        );
        install(&agent, "com.example.later", None);
        let second = select_plugins(
            &store,
            Path::new("."),
            false,
            Frontend::Tui,
            mimir_plugin::PluginLifetime::Session,
        );

        assert!(first.selected.is_empty());
        assert_eq!(second.selected.len(), 1);
        assert_eq!(second.selected[0].package.id, "com.example.later");
    }

    #[test]
    fn runtime_packages_use_global_configuration_and_are_not_selected_per_session() {
        let temp = tempfile::tempdir().unwrap();
        let agent = temp.path().join("agent");
        let cwd = temp.path().join("project");
        fs::create_dir_all(cwd.join(".mimir")).unwrap();
        install(&agent, "example.runtime", None);
        let manifest = agent.join("plugins/example.runtime/mimir-plugin.toml");
        fs::write(
            &manifest,
            format!(
                "{}lifetime = \"runtime\"\n",
                fs::read_to_string(&manifest).unwrap()
            ),
        )
        .unwrap();
        fs::write(
            agent.join("settings.json"),
            r#"{"plugins":{"example.runtime":{"config":{"port":7000}}}}"#,
        )
        .unwrap();
        fs::write(
            cwd.join(".mimir/settings.json"),
            r#"{"plugins":{"example.runtime":{"enabled":false,"config":{"port":8000}}}}"#,
        )
        .unwrap();
        let store = ConfigStore::from_agent_dir(&agent);
        let runtime = select_plugins(
            &store,
            &cwd,
            true,
            Frontend::Tui,
            mimir_plugin::PluginLifetime::Runtime,
        );
        assert_eq!(runtime.selected.len(), 1);
        assert_eq!(runtime.selected[0].config, serde_json::json!({"port":7000}));
        let session = select_plugins(
            &store,
            &cwd,
            true,
            Frontend::Tui,
            mimir_plugin::PluginLifetime::Session,
        );
        assert!(session.selected.is_empty());
    }

    #[test]
    fn attributed_diagnostic_keeps_path_identity_frontend_and_stage() {
        let text = attributed(
            "com.example.plugin",
            &PathBuf::from("/catalog/plugin"),
            Frontend::Tui,
            DiagnosticStage::Manifest.as_str(),
            "bad",
        );
        assert_eq!(
            text,
            "plugin=com.example.plugin path=/catalog/plugin frontend=tui stage=manifest: bad"
        );
    }
}
