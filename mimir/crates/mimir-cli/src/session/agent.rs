use crate::llm::openai_compatible;
use crate::session::SessionConfig;

const MIMIR_SYSTEM_PROMPT: &str =
    "You are Mimir, a concise coding assistant running inside a terminal UI.";

pub fn build_agent(
    credentials: openai_compatible::Credentials,
    model: &str,
    session: &SessionConfig,
) -> color_eyre::Result<cersei::Agent> {
    let provider = cersei::OpenAi::builder()
        .base_url(credentials.base_url)
        .api_key(credentials.api_key)
        .model(model)
        .build()?;
    let memory = cersei::memory::JsonlMemory::with_cwd(&session.dir, &session.cwd);

    Ok(cersei::Agent::builder()
        .provider(provider)
        .tools(cersei::tools::coding())
        .system_prompt(MIMIR_SYSTEM_PROMPT)
        .permission_policy(cersei::tools::permissions::AllowAll)
        .working_dir(session.cwd.clone())
        .memory(memory)
        .session_id(session.id.clone())
        .build()?)
}
