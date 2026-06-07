use cersei::prelude::{Memory, Message};

use super::SessionConfig;

pub async fn load_messages(config: &SessionConfig) -> color_eyre::Result<Vec<Message>> {
    let memory = cersei::memory::JsonlMemory::with_cwd(&config.dir, &config.cwd);
    Ok(memory.load(&config.id).await?)
}
