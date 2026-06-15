use std::path::{Path, PathBuf};

use notify::{RecursiveMode, Watcher};
use tokio::sync::mpsc;

use crate::plan::PlanArtifactSnapshot;

use super::events::{AppEvent, Event};

#[derive(Debug, Default)]
pub(super) struct PlanArtifactWatcher {
    watcher: Option<notify::RecommendedWatcher>,
    path: Option<PathBuf>,
    generation: u64,
}

impl PlanArtifactWatcher {
    #[cfg(test)]
    pub(super) const fn generation(&self) -> u64 {
        self.generation
    }

    pub(super) fn accepts_event(&self, generation: u64, path: &Path) -> bool {
        self.generation == generation && self.path.as_deref() == Some(path)
    }

    pub(super) fn watch(
        &mut self,
        artifact: &PlanArtifactSnapshot,
        sender: mpsc::UnboundedSender<Event>,
    ) -> Result<(), String> {
        let path = artifact.path().to_path_buf();
        if self.path.as_deref() == Some(path.as_path()) && self.watcher.is_some() {
            return Ok(());
        }

        self.clear();
        self.generation = self.generation.saturating_add(1);
        let generation = self.generation;
        let target = path.clone();
        let event_sender = sender;
        let mut watcher = notify::recommended_watcher(
            move |result: notify::Result<notify::Event>| match result {
                Ok(event) if event_touches_path(&event, &target) => {
                    send_app_event(
                        &event_sender,
                        AppEvent::PlanArtifactChanged {
                            generation,
                            path: target.clone(),
                        },
                    );
                }
                Ok(_) => {}
                Err(error) => {
                    send_app_event(
                        &event_sender,
                        AppEvent::PlanArtifactWatchFailed {
                            generation,
                            path: target.clone(),
                            message: error.to_string(),
                        },
                    );
                }
            },
        )
        .map_err(|error| error.to_string())?;

        let Some(parent) = path.parent() else {
            return Err(format!("plan path has no parent: {}", path.display()));
        };
        watcher
            .watch(parent, RecursiveMode::NonRecursive)
            .map_err(|error| error.to_string())?;

        self.path = Some(path);
        self.watcher = Some(watcher);
        Ok(())
    }

    pub(super) fn clear(&mut self) {
        self.watcher = None;
        self.path = None;
        self.generation = self.generation.saturating_add(1);
    }
}

fn send_app_event(sender: &mpsc::UnboundedSender<Event>, app_event: AppEvent) {
    let _ = sender.send(Event::App(app_event));
}

fn event_touches_path(event: &notify::Event, target: &Path) -> bool {
    event.paths.iter().any(|path| {
        path == target
            || path
                .file_name()
                .is_some_and(|file_name| Some(file_name) == target.file_name())
    })
}

#[cfg(test)]
mod tests {
    use notify::{Event, EventKind};

    use super::*;

    #[test]
    fn matches_target_path_and_editor_replacement_paths() {
        let target = PathBuf::from("/tmp/plan.md");
        let exact = Event::new(EventKind::Any).add_path(target.clone());
        let replacement = Event::new(EventKind::Any).add_path(PathBuf::from("/tmp/.plan.md.swp"));
        let renamed = Event::new(EventKind::Any)
            .add_path(PathBuf::from("/tmp/.plan.md.tmp"))
            .add_path(target.clone());

        assert!(event_touches_path(&exact, &target));
        assert!(event_touches_path(&renamed, &target));
        assert!(!event_touches_path(&replacement, &target));
    }
}
