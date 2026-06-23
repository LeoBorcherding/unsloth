#![warn(clippy::pedantic)]
#![expect(
    clippy::missing_errors_doc,
    reason = "Mimir is a binary crate with app-internal public module seams"
)]
#![expect(
    clippy::must_use_candidate,
    reason = "Mimir's app-internal constructors and accessors are not public API contracts"
)]

use crate::app::App;
use crate::app::events::EventHandler;
use crate::ui::terminal::TerminalHost;

pub mod agent;
pub mod app;
pub mod commands;
pub mod config;
pub mod file_reference;
pub mod headless;
pub mod llm;
pub mod observability;
pub mod plan;
pub mod session;
pub mod state;
pub mod trust;
pub mod ui;

#[tokio::main]
async fn main() -> color_eyre::Result<()> {
    match headless::parse_env()? {
        headless::Command::Tui { yolo } => {
            color_eyre::install()?;
            run_tui(yolo).await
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
