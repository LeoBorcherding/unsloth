use cersei_types::{CerseiError, Result};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{Agent, events::AgentControl};

pub(super) fn install_active_run_cancel(agent: &Agent) -> Result<CancellationToken> {
    let run_cancel = CancellationToken::new();
    let mut active_run_cancel = agent.runtime.active_run_cancel.lock();
    if active_run_cancel.is_some() {
        return Err(CerseiError::AlreadyRunning);
    }
    *active_run_cancel = Some(run_cancel.clone());
    Ok(run_cancel)
}

pub(super) fn combined_cancellation(
    global_cancel: CancellationToken,
    run_cancel: CancellationToken,
) -> CancellationToken {
    let combined = CancellationToken::new();
    let child = combined.clone();
    tokio::spawn(async move {
        tokio::select! {
            () = global_cancel.cancelled() => child.cancel(),
            () = run_cancel.cancelled() => child.cancel(),
        }
    });
    combined
}

pub(super) struct ActiveRunGuard<'a> {
    agent: &'a Agent,
}

impl<'a> ActiveRunGuard<'a> {
    pub(super) const fn new(agent: &'a Agent) -> Self {
        Self { agent }
    }
}

impl Drop for ActiveRunGuard<'_> {
    fn drop(&mut self) {
        self.agent.runtime.active_run_cancel.lock().take();
    }
}

pub(super) fn handle_control_messages(
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
) -> Result<()> {
    if let Ok(AgentControl::Cancel) = control_rx.try_recv() {
        run_cancel.cancel();
        return Err(CerseiError::Cancelled);
    }

    if run_cancel.is_cancelled() {
        return Err(CerseiError::Cancelled);
    }
    Ok(())
}
