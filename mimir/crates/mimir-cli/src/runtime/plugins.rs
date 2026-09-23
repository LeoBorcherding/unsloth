use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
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
    Denied,
    CurrentSession,
    #[default]
    Global,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SelectedPlugin {
    pub(crate) package: Package,
    pub(crate) config: Value,
    pub(crate) usage: PluginUsageGrant,
    pub(crate) memory_limit: mimir_plugin::GuestMemoryLimit,
    /// `None` keeps the runtime default.
    pub(crate) activation_timeout: Option<std::time::Duration>,
    /// Detects a rebuilt artifact without rehashing it.
    pub(crate) artifact: ArtifactStamp,
}

/// Identity of `plugin.wasm` when it was selected: size, modification time
/// and (on Unix) inode. Any rebuild or replacement changes it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ArtifactStamp {
    len: u64,
    modified: Option<std::time::SystemTime>,
    inode: u64,
}

impl ArtifactStamp {
    pub(crate) fn read(path: &Path) -> Self {
        let Ok(metadata) = fs::metadata(path) else {
            return Self::default();
        };
        #[cfg(unix)]
        let inode = std::os::unix::fs::MetadataExt::ino(&metadata);
        #[cfg(not(unix))]
        let inode = 0;
        Self {
            len: metadata.len(),
            modified: metadata.modified().ok(),
            inode,
        }
    }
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

    /// Desired state for the reconciler: invalid sources retain old mounts.
    pub(crate) fn desired(&self) -> super::host::Desired<SelectedPlugin> {
        use super::host::Retained;
        super::host::Desired {
            items: self.selected.clone(),
            retained: if self.block_all {
                Retained::All
            } else {
                Retained::Ids(self.blocked_ids.clone())
            },
            diagnostics: self.diagnostics.clone(),
        }
    }
}

/// Plugin diagnostics, one `<plugin-id>.log` per plugin (`mimir plugin logs`).
pub(crate) fn log_directory(agent_dir: &Path) -> PathBuf {
    agent_dir.join("logs").join("plugins")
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
    #[serde(rename = "activationTimeoutSecs")]
    activation_timeout_secs: Option<u32>,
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
    let global = read_plugin_settings(&store.settings_path(), frontend, &mut diagnostics);
    let project = if project_trusted {
        read_plugin_settings(
            &ProjectResource::Settings.path(cwd),
            frontend,
            &mut diagnostics,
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

        let global = read_plugin_settings(&store.settings_path(), frontend, &mut diagnostics);
        let project = if project_trusted && lifetime == mimir_plugin::PluginLifetime::Session {
            read_plugin_settings(
                &ProjectResource::Settings.path(cwd),
                frontend,
                &mut diagnostics,
            )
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
                select_package(
                    package,
                    frontend,
                    &global,
                    &project,
                    &mut diagnostics,
                    &mut blocked_ids,
                )
            })
            .collect::<Vec<_>>();
        selected.sort_by(|left, right| left.package.id.cmp(&right.package.id));
        reject_service_cycles(&mut selected, frontend, &mut diagnostics);
        diagnostics.sort();
        PluginSelectionPlan {
            selected,
            diagnostics,
            blocked_ids,
            block_all,
        }
    }
}

/// Plugins whose `[services]` depend on each other in a loop can never settle:
/// with `requires` none activates, with `optional` they reactivate forever.
/// Every plugin on such a loop is left out with a diagnostic naming it, as is
/// a second provider of a service.
fn reject_service_cycles(
    selected: &mut Vec<SelectedPlugin>,
    frontend: Frontend,
    diagnostics: &mut Vec<String>,
) {
    // The first plugin (by id) to provide a service keeps it.
    let mut providers = BTreeMap::new();
    let mut duplicates = BTreeSet::new();
    for plugin in selected.iter() {
        for service in &plugin.package.services.provides {
            if let Some(owner) = providers.get(service.as_str()) {
                diagnostics.push(attributed(
                    &plugin.package.id,
                    &plugin.package.package_path,
                    frontend,
                    "services",
                    &format!("service {service} is already provided by {owner}"),
                ));
                duplicates.insert(plugin.package.id.clone());
            } else {
                providers.insert(service.as_str(), plugin.package.id.as_str());
            }
        }
    }
    let uses = |plugin: &SelectedPlugin| {
        let services = &plugin.package.services;
        services
            .requires
            .iter()
            .chain(&services.optional)
            .filter_map(|service| providers.get(service.as_str()).copied())
            .collect::<BTreeSet<_>>()
    };
    let edges = selected
        .iter()
        .map(|plugin| (plugin.package.id.as_str(), uses(plugin)))
        .collect::<BTreeMap<_, _>>();
    let reaches = |from: &str, to: &str| {
        let mut stack = vec![from];
        let mut seen = BTreeSet::new();
        while let Some(id) = stack.pop() {
            for next in edges.get(id).into_iter().flatten().copied() {
                if next == to {
                    return true;
                }
                if seen.insert(next) {
                    stack.push(next);
                }
            }
        }
        false
    };
    let cyclic = edges
        .keys()
        .copied()
        .filter(|id| reaches(id, id))
        .collect::<BTreeSet<_>>();
    let mut cyclic = cyclic
        .into_iter()
        .map(str::to_owned)
        .collect::<BTreeSet<_>>();
    for plugin in selected
        .iter()
        .filter(|plugin| cyclic.contains(&plugin.package.id))
    {
        let others = cyclic
            .iter()
            .filter(|id| {
                **id != plugin.package.id
                    && reaches(id, &plugin.package.id)
                    && reaches(&plugin.package.id, id)
            })
            .map(String::as_str)
            .collect::<Vec<_>>();
        diagnostics.push(attributed(
            &plugin.package.id,
            &plugin.package.package_path,
            frontend,
            "services",
            &format!(
                "[services] form a dependency cycle with {}",
                others.join(", ")
            ),
        ));
    }
    cyclic.extend(duplicates);
    selected.retain(|plugin| !cyclic.contains(&plugin.package.id));
}

/// Check the effective configuration against the manifest's schema.
/// A `configuration_schema` that does not compile is reported by check and
/// install rather than at the first session.
pub(crate) fn check_configuration_schema(package: &Package) -> Result<(), String> {
    package
        .configuration_schema
        .as_ref()
        .map_or(Ok(()), |schema| {
            jsonschema::validator_for(schema)
                .map(drop)
                .map_err(|error| format!("invalid configuration_schema: {error}"))
        })
}

fn validate_configuration(schema: &Value, config: &Value) -> Result<(), String> {
    let validator = jsonschema::validator_for(schema)
        .map_err(|error| format!("invalid configuration_schema: {error}"))?;
    let errors = validator
        .iter_errors(config)
        .map(|error| {
            let path = error.instance_path().to_string();
            if path.is_empty() {
                error.to_string()
            } else {
                format!("{path}: {error}")
            }
        })
        .collect::<Vec<_>>();
    if errors.is_empty() {
        Ok(())
    } else {
        Err(format!("invalid configuration: {}", errors.join("; ")))
    }
}

fn select_package(
    package: &Package,
    frontend: Frontend,
    global: &PluginSettings,
    project: &PluginSettings,
    diagnostics: &mut Vec<String>,
    blocked_ids: &mut BTreeSet<String>,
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
    if let Some(defaults) = &package.configuration {
        merge_json(&mut config, defaults);
    }
    if let Some(value) = global.and_then(|settings| settings.config.0.as_ref()) {
        merge_json(&mut config, value);
    }
    if let Some(value) = project.and_then(|settings| settings.config.0.as_ref()) {
        merge_json(&mut config, value);
    }
    config.sort_all_objects();
    if let Some(schema) = &package.configuration_schema
        && let Err(error) = validate_configuration(schema, &config)
    {
        diagnostics.push(attributed(
            &package.id,
            &package.package_path,
            frontend,
            "configuration",
            &error,
        ));
        // Like invalid settings, a bad configuration keeps the working mount.
        blocked_ids.insert(package.id.clone());
        return None;
    }
    // Trusted project settings override global ones field by field.
    Some(SelectedPlugin {
        memory_limit: project
            .and_then(|settings| settings.memory_limit)
            .or_else(|| global.and_then(|settings| settings.memory_limit))
            .unwrap_or_default(),
        activation_timeout: project
            .and_then(|settings| settings.activation_timeout_secs)
            .or_else(|| global.and_then(|settings| settings.activation_timeout_secs))
            .map(|secs| std::time::Duration::from_secs(u64::from(secs))),
        artifact: ArtifactStamp::read(&package.artifact),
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
    entry: &crate::config::JsonEntry,
    value: Value,
) -> Result<(), String> {
    let id = entry.key();
    let document = entry.document();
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
    serde_json::from_value::<SettingsEnvelope>(value.clone())
        .map_err(|_| "invalid plugin settings envelope".to_string())?;
    entry
        .write(Some(value))
        .map(drop)
        .map_err(|error| error.to_string())
}

fn read_plugin_settings(
    path: &Path,
    frontend: Frontend,
    diagnostics: &mut Vec<String>,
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
                &crate::config::JsonEntry::new(document.clone(), "plugins", "com.example.test"),
                serde_json::json!({"enabled": false})
            )
            .is_err()
        );
        let document = DocumentSnapshot::read(&store.settings_path()).unwrap();
        save_plugin_settings(
            &store,
            dir.path(),
            true,
            &crate::config::JsonEntry::new(document.clone(), "plugins", "com.example.test"),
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
                &crate::config::JsonEntry::new(project.clone(), "plugins", "com.example.test"),
                serde_json::json!({"enabled": true})
            )
            .is_err()
        );
        assert!(!ProjectResource::Settings.path(dir.path()).exists());
        save_plugin_settings(
            &store,
            dir.path(),
            true,
            &crate::config::JsonEntry::new(project.clone(), "plugins", "com.example.test"),
            serde_json::json!({"memoryLimitMiB": 512, "activationTimeoutSecs": 120}),
        )
        .unwrap();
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
    fn manifest_configuration_supplies_defaults_and_a_schema() {
        let temp = tempfile::tempdir().unwrap();
        let agent = temp.path().join("agent");
        install(&agent, "com.example.configured", None);
        let manifest = agent
            .join("plugins/com.example.configured")
            .join(mimir_plugin::MANIFEST_FILE_NAME);
        let mut text = fs::read_to_string(&manifest).unwrap();
        text.push_str(
            "configuration = { greeting = \"Hello\", loud = false }\n\
             [configuration_schema]\ntype = \"object\"\n\
             properties = { greeting = { type = \"string\" }, loud = { type = \"boolean\" } }\n",
        );
        fs::write(&manifest, text).unwrap();
        let select = || {
            select_plugins(
                &ConfigStore::from_agent_dir(&agent),
                temp.path(),
                false,
                Frontend::Headless,
                mimir_plugin::PluginLifetime::Session,
            )
        };

        fs::write(
            agent.join("settings.json"),
            r#"{"plugins":{"com.example.configured":{"config":{"loud":true}}}}"#,
        )
        .unwrap();
        let plan = select();
        assert_eq!(
            plan.selected[0].config,
            serde_json::json!({"greeting":"Hello","loud":true})
        );
        assert!(check_configuration_schema(&plan.selected[0].package).is_ok());
        let mut broken = plan.selected[0].package.clone();
        broken.configuration_schema = Some(serde_json::json!({"type": 5}));
        assert!(check_configuration_schema(&broken).is_err());

        fs::write(
            agent.join("settings.json"),
            r#"{"plugins":{"com.example.configured":{"config":{"loud":"yes"}}}}"#,
        )
        .unwrap();
        let plan = select();
        assert!(plan.selected.is_empty());
        assert!(plan.blocks_removal("com.example.configured"));
        assert!(
            plan.diagnostics
                .iter()
                .any(|diagnostic| diagnostic.contains("stage=configuration")
                    && diagnostic.contains("/loud")),
            "{:?}",
            plan.diagnostics
        );
    }

    #[test]
    fn host_policy_is_per_plugin_and_trusted_project_overrides_global() {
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
        fs::write(
            cwd.join(".mimir/settings.json"),
            r#"{"plugins":{"com.example.large":{"memoryLimitMiB":512,"activationTimeoutSecs":5}}}"#,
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
        let large = |plan: &PluginSelectionPlan| {
            plan.selected
                .iter()
                .find(|p| p.package.id == "com.example.large")
                .cloned()
                .unwrap()
        };
        let untrusted = select(false);
        assert!(untrusted.diagnostics.is_empty());
        assert_eq!(
            large(&untrusted).memory_limit,
            mimir_plugin::GuestMemoryLimit::try_from(256).unwrap()
        );
        assert_eq!(large(&untrusted).activation_timeout, None);
        assert_eq!(large(&untrusted).config, serde_json::json!({"x":1}));
        assert_eq!(
            untrusted.selected[0].memory_limit,
            mimir_plugin::GuestMemoryLimit::default()
        );

        let trusted = select(true);
        assert!(trusted.diagnostics.is_empty());
        assert_eq!(
            large(&trusted).memory_limit,
            mimir_plugin::GuestMemoryLimit::try_from(512).unwrap()
        );
        assert_eq!(
            large(&trusted).activation_timeout,
            Some(std::time::Duration::from_secs(5))
        );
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
    fn usage_scope_is_global_by_default_and_trusted_settings_take_precedence() {
        let temp = tempfile::tempdir().unwrap();
        let agent = temp.path().join("agent");
        let cwd = temp.path().join("project");
        fs::create_dir_all(cwd.join(".mimir")).unwrap();
        install(&agent, "com.example.plugin", None);

        let default = select_plugins(
            &ConfigStore::from_agent_dir(&agent),
            &cwd,
            true,
            Frontend::Tui,
            mimir_plugin::PluginLifetime::Session,
        );
        assert_eq!(default.selected[0].usage, PluginUsageGrant::Global);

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
