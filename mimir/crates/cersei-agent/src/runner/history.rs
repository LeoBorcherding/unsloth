use tokio::sync::mpsc;

use crate::{
    Agent,
    events::{LifecycleEvent, SessionEvent},
};
use cersei_memory::SessionLeafTarget;
use cersei_types::Result;

pub(super) async fn load_session_history(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
) -> Result<()> {
    let Some((session_id, count)) = load_persisted_session_history(agent).await? else {
        return Ok(());
    };
    let event = SessionEvent::Lifecycle(LifecycleEvent::Loaded {
        session_id,
        message_count: count,
    });
    let _ = event_tx.send(event.clone()).await;
    agent.emit(&event);
    Ok(())
}

pub(super) async fn load_session_history_silent(agent: &Agent) -> Result<()> {
    load_persisted_session_history(agent).await?;
    Ok(())
}

async fn load_persisted_session_history(agent: &Agent) -> Result<Option<(String, usize)>> {
    if !agent.conversation.messages.lock().is_empty() {
        return Ok(None);
    }

    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(None);
    };

    let history = memory.load(session_id).await?;
    if history.is_empty() {
        restore_persisted_mode_selection(agent).await?;
        return Ok(None);
    }

    let count = history.len();
    agent.restore_status_state(&history);
    *agent.conversation.cumulative_usage.lock() =
        crate::conversation::persisted_usage_from_messages(&history);
    agent.conversation.messages.lock().extend(history);
    restore_persisted_mode_selection(agent).await?;
    Ok(Some((session_id.clone(), count)))
}

pub(super) async fn persist_session_history(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
) -> Result<()> {
    checkpoint_session_history(agent).await?;
    let Some(session_id) = &agent.conversation.session_id else {
        return Ok(());
    };

    let event = SessionEvent::Lifecycle(LifecycleEvent::Saved {
        session_id: session_id.clone(),
    });
    let _ = event_tx.send(event.clone()).await;
    agent.emit(&event);
    Ok(())
}

pub(super) async fn checkpoint_session_history(agent: &Agent) -> Result<()> {
    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(());
    };

    let messages = agent.conversation.messages.lock().clone();
    memory.store(session_id, &messages).await?;
    Ok(())
}

pub(super) async fn restore_persisted_mode_selection(agent: &Agent) -> Result<()> {
    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(());
    };
    if !memory.supports_ordered_transcripts() {
        return Ok(());
    }

    let target = memory.active_leaf_target(session_id).await?;
    let transcript = memory.load_transcript(session_id).await?;
    restore_mode_selection_from_transcript(agent, &transcript, &target)?;
    Ok(())
}

pub(super) fn restore_mode_selection_from_transcript(
    agent: &Agent,
    transcript: &cersei_memory::SessionTranscript,
    target: &SessionLeafTarget,
) -> Result<()> {
    match transcript.active_mode_selection(target)? {
        Some(selection) => {
            agent.set_mode(selection.selected().session_mode());
            agent.remember_mode_selection(selection);
        }
        None => agent.clear_mode_selection(),
    }
    Ok(())
}
