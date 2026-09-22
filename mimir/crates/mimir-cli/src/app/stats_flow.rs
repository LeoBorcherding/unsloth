use crate::{
    app::events::{AppEvent, Event},
    state::{Overlay, StatsOverlay},
};

use super::App;

impl App {
    pub(super) fn open_stats(&mut self) {
        self.state.view.overlay = Overlay::Stats(Box::new(StatsOverlay::loading()));
        self.state.set_status("Usage statistics");
        self.refresh_open_stats();
    }

    pub(super) fn refresh_open_stats(&mut self) {
        if !matches!(self.state.view.overlay, Overlay::Stats(_)) {
            return;
        }
        if self.pending_stats_request.is_some() {
            self.stats_refresh_dirty = true;
            return;
        }
        self.stats_refresh_dirty = false;
        let request_id = self.next_background_request_id();
        self.pending_stats_request = Some(request_id);
        let sender = self.events.sender();
        let usage =
            mimir_memory::UsageService::new(self.config_store.config_store().usage_journal_path());
        let root_session_id = self.session_id().to_string();
        tokio::spawn(async move {
            // TurnCompleted can arrive immediately before the journal append becomes readable.
            tokio::task::yield_now().await;
            let result = usage
                .snapshot(&root_session_id, chrono::Utc::now(), &chrono::Local)
                .await
                .map_err(|error| error.to_string());
            let _ = sender.send(Event::App(AppEvent::StatsLoaded {
                request_id,
                result: Box::new(result),
            }));
        });
    }

    pub(super) fn handle_stats_loaded(
        &mut self,
        request_id: u64,
        result: Result<mimir_memory::UsageSnapshot, String>,
    ) {
        if self.pending_stats_request != Some(request_id) {
            return;
        }
        self.pending_stats_request = None;
        let refresh = std::mem::take(&mut self.stats_refresh_dirty);
        let Overlay::Stats(stats) = &mut self.state.view.overlay else {
            return;
        };
        match result {
            Ok(snapshot) => {
                stats.snapshot = Some(snapshot);
                stats.error = None;
                self.state.set_status("Usage statistics");
            }
            Err(error) => {
                stats.snapshot = None;
                stats.error = Some(error);
                self.state.set_status("Usage statistics unavailable");
            }
        }
        self.state.request_redraw();
        if refresh {
            self.refresh_open_stats();
        }
    }
}
