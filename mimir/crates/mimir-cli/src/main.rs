use crate::app::App;

pub mod app;
pub mod cersei_session;
pub mod event;
pub mod highlight;
pub mod markdown;
pub mod prompt;
pub mod state;
pub mod ui;

#[tokio::main]
async fn main() -> color_eyre::Result<()> {
    color_eyre::install()?;
    let terminal = ratatui::init();
    let result = App::new().run(terminal).await;
    ratatui::restore();
    result
}
