use cersei::memory::{JsonlMemory, SessionTranscript};
use cersei::prelude::Message;

use super::SessionConfig;

pub async fn load_transcript(config: &SessionConfig) -> color_eyre::Result<SessionTranscript> {
    let memory = JsonlMemory::with_cwd(&config.dir, &config.cwd);
    Ok(memory.load_transcript(&config.id).await?)
}

pub async fn load_messages(config: &SessionConfig) -> color_eyre::Result<Vec<Message>> {
    Ok(load_transcript(config).await?.active_model_messages(None)?)
}
