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
    if let Err(error) = run().await {
        eprintln!("Error: {error}");
        std::process::exit(1);
    }
}

async fn run() -> color_eyre::Result<()> {
    match headless::parse_env()? {
        headless::Command::Tui {
            project_trust_override,
        } => {
            color_eyre::install()?;
            Box::pin(run_tui(project_trust_override)).await
        }
        headless::Command::Help => {
            print!("{}", headless::usage());
            Ok(())
        }
        headless::Command::Acp(args) => acp::run(args).await,
        headless::Command::Version => {
            println!("{}", headless::version());
            Ok(())
        }
        headless::Command::Run(args) => headless::run(args).await,
        headless::Command::ContractDump(args) => headless::dump_contract(&args),
    }
}

async fn run_tui(project_trust_override: Option<bool>) -> color_eyre::Result<()> {
    let config_store = crate::config::ConfigStore::from_env();
    let (session_config, warnings) = crate::session::SessionConfig::new_with_launch_options(
        &config_store,
        project_trust_override,
        crate::trust::ProjectTrustInteraction::Prompt,
    );
    let mut terminal = TerminalHost::start()?;

    let events = EventHandler::new(terminal.event_reader());
    let mut app = App::new_with_config_store(events, session_config, config_store, warnings);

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
