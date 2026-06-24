use cersei::memory::{JsonlMemory, SessionTranscript};

use super::SessionConfig;

pub async fn load_transcript(config: &SessionConfig) -> color_eyre::Result<SessionTranscript> {
    let memory = JsonlMemory::with_cwd(&config.dir, &config.cwd);
    Ok(memory.load_transcript(&config.id).await?)
}
