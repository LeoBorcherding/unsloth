//! Preflight and explicit package management, independent of sessions/providers.
mod source;

use crate::runtime::RuntimeHost;
use color_eyre::eyre::{Result, bail, eyre};
use mimir_plugin::{CatalogScan, Frontend, InstallReceipt};
use std::path::Path;

pub(crate) async fn install(
    runtime: &RuntimeHost,
    input: &str,
    sha256: Option<&str>,
) -> Result<()> {
    let resolved = source::resolve(
        input,
        sha256,
        &runtime.config_store().agent_dir().join("cache"),
    )
    .await?;
    let engine = runtime.plugin_engine()?;
    let checked = engine
        .check_package(&resolved.directory)
        .map_err(|e| eyre!("{e}"))?;
    if resolved
        .expected_version
        .as_ref()
        .is_some_and(|version| version != &checked.package.version.to_string())
    {
        bail!("plugin manifest version does not match resolved npm package version");
    }
    let package = engine
        .install_with_receipt(
            &resolved.directory,
            &runtime.config_store().agent_dir().join("plugins"),
            Some(&resolved.receipt),
        )
        .map_err(|e| eyre!("{e}"))?;
    println!(
        "Installed {} {} at {}.",
        package.id,
        package.version,
        package.package_path.display()
    );
    Ok(())
}

pub(crate) fn check(runtime: &RuntimeHost, directory: &Path) -> Result<()> {
    let checked = runtime
        .plugin_engine()?
        .check_package(directory)
        .map_err(|e| eyre!("{e}"))?;
    println!(
        "Compatible: {} {}",
        checked.package.id, checked.package.version
    );
    println!("Imported contracts:");
    for name in checked.imported_interfaces {
        println!("  {name}");
    }
    println!("Exported callback contracts:");
    for name in checked.exported_interfaces {
        println!("  {name}");
    }
    println!(
        "Static compatibility only; runtime service availability depends on frontend and lifetime. No plugin code was activated."
    );
    Ok(())
}

pub(crate) fn list(runtime: &RuntimeHost) -> Result<()> {
    let catalog = CatalogScan::scan(&runtime.config_store().agent_dir().join("plugins"));
    if catalog.packages.is_empty() && catalog.diagnostics.is_empty() {
        println!("No plugins installed.");
    }
    for package in catalog.packages {
        let compatibility = match runtime
            .plugin_engine()?
            .check_package(&package.package_path)
        {
            Ok(_) => "compatible".to_string(),
            Err(error) => format!("incompatible: {error}"),
        };
        let provenance = match InstallReceipt::read(&package.package_path) {
            Ok(Some(receipt)) => format!(
                "{}{}",
                receipt.resolved,
                receipt
                    .archive_sha256
                    .map(|digest| format!(" sha256:{digest}"))
                    .unwrap_or_default()
            ),
            Ok(None) => "local (no receipt)".into(),
            Err(error) => format!("receipt error: {error}"),
        };
        println!(
            "{} {} [{compatibility}] {provenance}",
            package.id, package.version
        );
    }
    for diagnostic in catalog.diagnostics {
        println!("Invalid: {}", diagnostic.attributed(Frontend::Headless));
    }
    Ok(())
}

pub(crate) fn remove(runtime: &RuntimeHost, id: &str) -> Result<()> {
    runtime
        .plugin_engine()?
        .remove_package(id, &runtime.config_store().agent_dir().join("plugins"))
        .map_err(|e| eyre!("{e}"))?;
    println!("Removed {id}. Configuration and plugin state were preserved.");
    Ok(())
}
