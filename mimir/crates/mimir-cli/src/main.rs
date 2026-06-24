#![warn(clippy::pedantic)]

use crate::app::App;
use crate::app::events::EventHandler;
use crate::ui::terminal::TerminalHost;

mod agent;
mod app;
mod commands;
mod config;
mod file_reference;
mod headless;
mod llm;
mod observability;
mod plan;
mod session;
mod skills;
mod state;
mod trust;
mod ui;

#[tokio::main]
async fn main() -> color_eyre::Result<()> {
    match headless::parse_env()? {
        headless::Command::Tui { yolo } => {
            color_eyre::install()?;
            Box::pin(run_tui(yolo)).await
        }
        headless::Command::Help => {
            print!("{}", headless::usage());
            Ok(())
        }
        headless::Command::Run(args) => headless::run(args).await,
        headless::Command::ContractDump(args) => headless::dump_contract(&args),
    }
}

async fn run_tui(yolo: bool) -> color_eyre::Result<()> {
    let config_store = crate::config::ConfigStore::from_env();
    let (session_config, warnings) = crate::session::SessionConfig::new_with_launch_options(
        &config_store,
        yolo,
        crate::trust::ProjectTrustInteraction::Prompt,
    );
    let mut terminal = TerminalHost::start()?;

    let events = EventHandler::new(terminal.event_reader());
    let mut app = App::new_with_config_store(events, session_config, config_store, warnings);
    app.attach_saved_default_model().await;
    let result = app.run(&mut terminal).await;
    let restore_result = terminal.restore();

    match (result, restore_result) {
        (Err(error), _) => Err(error),
        (Ok(()), Err(error)) => Err(error.into()),
        (Ok(()), Ok(())) => Ok(()),
    }
}
