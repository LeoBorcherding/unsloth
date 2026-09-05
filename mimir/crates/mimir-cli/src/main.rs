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
    let runtime = crate::runtime::RuntimeHost::from_env();
    match headless::parse_env()? {
        headless::Command::Tui {
            project_trust_override,
        } => {
            color_eyre::install()?;
            Box::pin(run_tui(runtime, project_trust_override)).await
        }
        headless::Command::Help => {
            print!("{}", headless::usage());
            Ok(())
        }
        headless::Command::Acp(args) => acp::run(runtime, args).await,
        headless::Command::Version => {
            println!("{}", headless::version());
            Ok(())
        }
        headless::Command::Run(args) => headless::run(runtime, args).await,
        headless::Command::PluginInstall(source) => {
            let package = runtime.install_plugin(&source)?;
            println!(
                "Installed {} {} at {}.",
                package.id,
                package.version,
                package.package_path.display()
            );
            Ok(())
        }
        headless::Command::PluginStatePurge(args) => {
            headless::purge_plugin_state(runtime.config_store(), &args)
        }

        headless::Command::ContractDump(args) => headless::dump_contract(runtime, &args).await,
    }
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
    let mut terminal = TerminalHost::start()?;

    let events = EventHandler::new(terminal.event_reader());
    let event_sender = events.sender();
    let (host, host_warnings) = runtime
        .open_session(crate::runtime::SessionHostOpen {
            session_config,
            mode: mimir_agent::SessionMode::Build,
            frontend: crate::runtime::SessionFrontend::Tui,
            interactive: true,
            connection: None,
            resolve_default: false,
            completion_callback: Some(std::sync::Arc::new(move |completion| {
                let _ = event_sender.send(crate::app::events::Event::App(
                    crate::app::events::AppEvent::SubagentCompleted {
                        session_id: completion.session_id,
                        run_id: completion.run_id,
                    },
                ));
            })),
            mcp_servers: Vec::new(),
            require_trace: false,
            tool_extensions: mimir_tools::Extensions::default(),
        })
        .await?;
    let mut app = App::new_with_host(
        events,
        host,
        runtime,
        warnings.into_iter().chain(host_warnings).collect(),
    );

    app.schedule_models_dev_refresh();
    app.attach_saved_default_model().await;
    let result = Box::pin(app.run(&mut terminal)).await;
    let restore_result = terminal.restore();

    match (result, restore_result) {
        (Err(error), _) => Err(error),
        (Ok(()), Err(error)) => Err(error.into()),
        (Ok(()), Ok(())) => Ok(()),
    }
}
