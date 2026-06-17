use crate::session::ModelSettings;
use crate::state::{ModelOverlay, Overlay};

use super::App;

impl App {
    pub(super) fn open_model_settings(&mut self) {
        self.state.view.overlay = Overlay::Model(Box::new(ModelOverlay::new(
            self.session_config.model.clone(),
        )));
        self.state.set_status("Model settings");
    }

    pub(super) async fn apply_model_settings(&mut self, settings: ModelSettings) {
        if self.session_config.model == settings {
            self.state.set_status("Model settings");
            self.sync_model_overlay();
            return;
        }

        self.session_config.model = settings;
        #[cfg(not(test))]
        let save_result = crate::config::save_global_model_settings(&self.session_config.model);
        #[cfg(test)]
        let save_result: std::io::Result<()> = Ok(());
        if let Err(error) = self.rebuild_connected_agent().await {
            self.state
                .set_status(format!("Model settings error: {error}"));
        } else if let Err(error) = save_result {
            self.state
                .set_status(format!("Model settings save error: {error}"));
        } else {
            self.state.set_status("Model settings applied");
        }
        self.sync_model_overlay();
    }

    fn sync_model_overlay(&mut self) {
        if let Overlay::Model(overlay) = &mut self.state.view.overlay {
            overlay.settings = self.session_config.model.clone();
        }
    }
}
