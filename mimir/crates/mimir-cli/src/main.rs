#![warn(clippy::pedantic)]

use crate::app::App;
use crate::app::events::EventHandler;
use crate::ui::terminal::TerminalHost;

mod acp;

mod agent;
mod app;
mod commands;
mod config;
mod events;
mod file_reference;
mod headless;

mod goal;
mod llm;
mod mcp;
mod observability;

mod oauth;
mod plan;
mod plugin_commands;
mod runtime;
mod session;
mod skills;
mod state;
mod subagents;
mod trust;
mod ui;

#[tokio::main]
async fn main() {
    rustls::crypto::ring::default_provider()
        .install_default()
        .expect("rustls crypto provider should be installed exactly once");
    if let Err(error) = run().await {
        eprintln!("Error: {error}");
        std::process::exit(1);
    }
}

async fn run() -> color_eyre::Result<()> {
    let command = headless::parse_env()?;
    let frontend = match &command {
        headless::Command::Tui { .. } => runtime::SessionFrontend::Tui,
        headless::Command::Acp(_) => runtime::SessionFrontend::Acp,
        _ => runtime::SessionFrontend::Headless,
    };
    let runtime = crate::runtime::RuntimeHost::from_env(frontend);
    let result = match command {
        headless::Command::Tui {
            project_trust_override,
        } => {
            color_eyre::install()?;
            Box::pin(run_tui(runtime.clone(), project_trust_override)).await
        }
        headless::Command::Help => {
            print!("{}", headless::usage());
            Ok(())
        }
        headless::Command::Acp(args) => acp::run(runtime.clone(), args).await,
        headless::Command::Version => {
            println!("{}", headless::version());
            Ok(())
        }
        headless::Command::Run(args) => headless::run(runtime.clone(), args).await,
        headless::Command::PluginInstall { source, sha256 } => {
            plugin_commands::install(&runtime, &source, sha256.as_deref()).await
        }
        headless::Command::PluginCheck(directory) => plugin_commands::check(&runtime, &directory),
        headless::Command::PluginList => plugin_commands::list(&runtime),
        headless::Command::PluginRemove(id) => plugin_commands::remove(&runtime, &id),
        headless::Command::PluginStatePurge(args) => {
            headless::purge_plugin_state(runtime.config_store(), &args)
        }

        headless::Command::ContractDump(args) => {
            headless::dump_contract(runtime.clone(), &args).await
        }
    };
    let cleanup = runtime.shutdown().await;
    result.and(cleanup)
}

async fn run_tui(
    runtime: crate::runtime::RuntimeHost,
    project_trust_override: Option<bool>,
) -> color_eyre::Result<()> {
    let config_store = runtime.config_store().clone();
    let (mut session_config, mut warnings) = crate::session::SessionConfig::new_with_launch_options(
        &config_store,
        project_trust_override,
        crate::trust::ProjectTrustInteraction::Prompt,
    );
    if let Err(error) = crate::ui::theme::set_active_theme_or_default(&session_config.theme_name) {
        session_config.theme_name = crate::ui::theme::active_theme_name();
        warnings.push(format!("Ignoring configured UI theme: {error}"));
    }
    let interrupt = tokio::signal::ctrl_c();
    tokio::pin!(interrupt);
    let plugin_warnings = tokio::select! {
        biased;
        signal = &mut interrupt => { signal?; return Ok(()); }
        result = runtime.start_plugins(&session_config.cwd) => result?,
    };
    warnings.extend(plugin_warnings);
    let mut terminal = TerminalHost::start()?;

    let events = EventHandler::new(terminal.event_reader());
    let (attachment, host_warnings, _) = {
        let opening = runtime.open_controller(
            crate::runtime::SessionHostOpen {
                session_config,
                mode: mimir_agent::SessionMode::Build,
                frontend: crate::runtime::SessionFrontend::Tui,
                interactive: true,
                connection: None,
                resolve_default: false,
                mcp_servers: Vec::new(),
                require_trace: false,
                tool_extensions: mimir_tools::Extensions::default(),
            },
            false,
        );
        tokio::pin!(opening);
        tokio::select! {
            biased;
            signal = &mut interrupt => {
                signal?;
                let (attachment, _, _) = opening.await.map_err(color_eyre::eyre::Error::msg)?;
                let shutdown = attachment.release().await;
                terminal.restore()?;
                if shutdown.is_err() { return Err(color_eyre::eyre::eyre!("TUI setup cleanup did not settle")); }
                return Ok(());
            }
            result = &mut opening => result.map_err(color_eyre::eyre::Error::msg)?,
        }
    };
    let broker = attachment
        .controller
        .attach_tui()
        .await
        .map_err(color_eyre::eyre::Error::msg)?;
    let mut app = App::new_with_session(
        events,
        attachment,
        broker,
        runtime,
        warnings.into_iter().chain(host_warnings).collect(),
    );

    app.schedule_models_dev_refresh();
    let result = Box::pin(app.run(&mut terminal)).await;
    let restore_result = terminal.restore();

    match (result, restore_result) {
        (Err(error), _) => Err(error),
        (Ok(()), Err(error)) => Err(error.into()),
        (Ok(()), Ok(())) => Ok(()),
    }
}
