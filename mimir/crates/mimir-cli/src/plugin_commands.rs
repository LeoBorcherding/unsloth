//! Preflight and explicit package management, independent of sessions/providers.

use crate::runtime::RuntimeHost;
use color_eyre::eyre::{Result, eyre};
use mimir_plugin::{CatalogScan, Frontend, InstallReceipt};
use std::{io::Write, path::Path};

pub(crate) async fn install(
    runtime: &RuntimeHost,
    input: &str,
    sha256: Option<&str>,
) -> Result<()> {
    let package = crate::extensions::plugins::install(runtime, input, sha256).await?;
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
    crate::runtime::check_configuration_schema(&checked.package).map_err(|e| eyre!("{e}"))?;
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
        let name = package
            .metadata
            .name
            .as_deref()
            .map(|name| format!(" ({name})"))
            .unwrap_or_default();
        println!(
            "{}{name} {} [{compatibility}] {provenance}",
            package.id, package.version
        );
        if let Some(description) = &package.metadata.description {
            println!("  {description}");
        }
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

pub(crate) async fn logs(runtime: &RuntimeHost, id: &str, follow: bool) -> Result<()> {
    if !mimir_plugin::valid_plugin_id(id) {
        return Err(eyre!("invalid plugin ID `{id}`"));
    }
    let path = mimir_plugin::plugin_log_path(
        &crate::runtime::plugin_log_directory(runtime.config_store().agent_dir()),
        id,
    );
    let mut stdout = std::io::stdout();
    let mut offset = 0;
    loop {
        match std::fs::read(&path) {
            Ok(bytes) => {
                // A shorter file was rotated: start over at its beginning.
                if bytes.len() < offset {
                    offset = 0;
                }
                stdout.write_all(&bytes[offset..])?;
                stdout.flush()?;
                offset = bytes.len();
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                if !follow {
                    println!("No log for {id} at {}.", path.display());
                    return Ok(());
                }
            }
            Err(error) => return Err(error.into()),
        }
        if !follow {
            return Ok(());
        }
        tokio::select! {
            () = tokio::time::sleep(std::time::Duration::from_millis(250)) => {}
            _ = tokio::signal::ctrl_c() => return Ok(()),
        }
    }
}
