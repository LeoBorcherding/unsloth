use crate::app::App;
use crossterm::{
    event::{DisableMouseCapture, EnableMouseCapture},
    execute,
};

pub mod app;
pub mod commands;
pub mod llm;
pub mod session;
pub mod state;
pub mod ui;

#[tokio::main]
async fn main() -> color_eyre::Result<()> {
    color_eyre::install()?;
    let terminal = ratatui::init();
    if let Err(error) = execute!(std::io::stdout(), EnableMouseCapture) {
        ratatui::restore();
        return Err(error.into());
    }

    let result = App::new().run(terminal).await;
    let disable_mouse_result = execute!(std::io::stdout(), DisableMouseCapture);
    ratatui::restore();

    match (result, disable_mouse_result) {
        (Err(error), _) => Err(error),
        (Ok(()), Err(error)) => Err(error.into()),
        (Ok(()), Ok(())) => Ok(()),
    }
}
