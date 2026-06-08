use crate::app::App;
use crate::ui::terminal::{TerminalHost, TerminalMode};

pub mod app;
pub mod commands;
pub mod llm;
pub mod session;
pub mod state;
pub mod ui;

#[tokio::main]
async fn main() -> color_eyre::Result<()> {
    color_eyre::install()?;
    let mut terminal = TerminalHost::start(TerminalMode::from_env())?;

    let result = App::new().run(&mut terminal).await;
    let restore_result = terminal.restore();

    match (result, restore_result) {
        (Err(error), _) => Err(error),
        (Ok(()), Err(error)) => Err(error.into()),
        (Ok(()), Ok(())) => Ok(()),
    }
}
