//! Shared package source resolution and admission, independent of frontend output.
mod source;

use crate::runtime::RuntimeHost;
use color_eyre::eyre::{Result, bail, eyre};
use mimir_plugin::Package;

pub(crate) async fn install(
    runtime: &RuntimeHost,
    input: &str,
    sha256: Option<&str>,
) -> Result<Package> {
    let resolved = source::resolve(
        input,
        sha256,
        &runtime.config_store().agent_dir().join("cache"),
    )
    .await?;
    let engine = runtime.plugin_engine()?;
    let checked = engine
        .check_package(&resolved.directory)
        .map_err(|error| eyre!("{error}"))?;
    if resolved
        .expected_version
        .as_ref()
        .is_some_and(|version| version != &checked.package.version.to_string())
    {
        bail!("plugin manifest version does not match resolved npm package version");
    }
    engine
        .install_with_receipt(
            &resolved.directory,
            &runtime.config_store().agent_dir().join("plugins"),
            Some(&resolved.receipt),
        )
        .map_err(|error| eyre!("{error}"))
}

#[derive(Debug, Clone)]
pub(crate) struct PluginEdit {
    pub(crate) document: crate::config::DocumentSnapshot,
    pub(crate) id: String,
}

impl PluginEdit {
    pub(crate) fn text(&self) -> String {
        let value = self.document.value()["plugins"][&self.id].clone();
        serde_json::to_string_pretty(&if value.is_null() {
            serde_json::json!({"enabled":true})
        } else {
            value
        })
        .expect("JSON value serializes")
    }
    pub(crate) fn save(
        &self,
        store: &crate::config::ConfigStore,
        cwd: &std::path::Path,
        trusted: bool,
        text: &str,
    ) -> Result<(), String> {
        let value = serde_json::from_str(text).map_err(|_| "invalid plugin JSON".to_string())?;
        crate::runtime::save_plugin_settings(store, cwd, trusted, &self.document, &self.id, value)
    }
    pub(crate) fn set_enabled(
        &self,
        store: &crate::config::ConfigStore,
        cwd: &std::path::Path,
        trusted: bool,
        enabled: bool,
    ) -> Result<(), String> {
        let mut value: serde_json::Value =
            serde_json::from_str(&self.text()).map_err(|_| "invalid plugin JSON".to_string())?;
        value
            .as_object_mut()
            .ok_or("plugin envelope must be an object")?
            .insert("enabled".into(), enabled.into());
        crate::runtime::save_plugin_settings(store, cwd, trusted, &self.document, &self.id, value)
    }
}
