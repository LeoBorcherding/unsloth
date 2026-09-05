use crate::{
    app::events::{AppEvent, Event},
    state::{Overlay, StatsOverlay},
};

use super::App;

impl App {
    pub(super) fn open_stats(&mut self) {
        let request_id = self.next_background_request_id();
        self.pending_stats_request = Some(request_id);
        self.state.view.overlay = Overlay::Stats(Box::new(StatsOverlay::loading()));
        self.state.set_status("Usage statistics");
        let sender = self.events.sender();
        let journal =
            mimir_memory::UsageJournal::new(self.config_store.config_store().usage_journal_path());
        tokio::spawn(async move {
            let result = journal.load().await.map_err(|error| error.to_string());
            let _ = sender.send(Event::App(AppEvent::StatsLoaded { request_id, result }));
        });
    }

    pub(super) fn handle_stats_loaded(
        &mut self,
        request_id: u64,
        result: Result<Vec<mimir_memory::UsageRecord>, String>,
    ) {
        if self.pending_stats_request != Some(request_id) {
            return;
        }
        self.pending_stats_request = None;
        let Overlay::Stats(stats) = &mut self.state.view.overlay else {
            return;
        };
        match result {
            Ok(records) => {
                stats.snapshot = Some(mimir_memory::aggregate_usage(
                    &records,
                    chrono::Utc::now(),
                    &chrono::Local,
                ));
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
    }
}
