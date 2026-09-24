//! Synchronous invocation-bound tool update publication.

use std::sync::{Arc, Mutex};

use mimir_types::ToolRowStyle;

use crate::ShellOutputStream;

/// One invocation-bound update. The host supplies tool-call attribution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolUpdate {
    Progress(String),
    Output {
        stream: ShellOutputStream,
        bytes: Vec<u8>,
    },
    /// Replaces how the call's row reads; the latest style persists with the call.
    Style(ToolRowStyle),
}

/// Generic update sink installed by the session event pipeline.
#[derive(Clone)]
pub struct ToolUpdateEmitter {
    callback: Arc<dyn Fn(ToolUpdate) + Send + Sync>,
    accepting: Arc<Mutex<bool>>,
    style: Arc<Mutex<Option<ToolRowStyle>>>,
}

impl ToolUpdateEmitter {
    pub fn new(callback: impl Fn(ToolUpdate) + Send + Sync + 'static) -> Self {
        Self {
            callback: Arc::new(callback),
            accepting: Arc::new(Mutex::new(true)),
            style: Arc::default(),
        }
    }

    /// Publishes an update while this invocation's sink is open.
    ///
    /// # Panics
    /// Panics if the callback panics or a previous callback panic poisoned the sink lock.
    pub fn emit(&self, update: ToolUpdate) {
        let accepting = self.accepting.lock().expect("tool update emitter lock");
        if *accepting {
            if let ToolUpdate::Style(style) = &update {
                *self.style.lock().expect("tool row style lock") = Some(style.clone());
            }
            (self.callback)(update);
        }
    }

    /// The latest row style this invocation published.
    ///
    /// # Panics
    /// Panics if a previous publication panic poisoned the style lock.
    #[must_use]
    pub fn style(&self) -> Option<ToolRowStyle> {
        self.style.lock().expect("tool row style lock").clone()
    }

    /// Permanently closes this invocation's sink and drains admitted publication.
    ///
    /// # Panics
    /// Panics if a previous callback panic poisoned the sink lock.
    pub fn close(&self) {
        *self.accepting.lock().expect("tool update emitter lock") = false;
    }
}

#[cfg(test)]
mod tests {
    use std::{
        sync::{
            Arc, Barrier,
            atomic::{AtomicUsize, Ordering},
            mpsc,
        },
        time::Duration,
    };

    use super::*;

    #[test]
    fn close_waits_for_admitted_publication_and_excludes_late_updates() {
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let published = Arc::new(AtomicUsize::new(0));
        let emitter = Arc::new(ToolUpdateEmitter::new({
            let entered = Arc::clone(&entered);
            let release = Arc::clone(&release);
            let published = Arc::clone(&published);
            move |_| {
                entered.wait();
                release.wait();
                published.fetch_add(1, Ordering::SeqCst);
            }
        }));

        let publishing = {
            let emitter = Arc::clone(&emitter);
            std::thread::spawn(move || emitter.emit(ToolUpdate::Progress("admitted".into())))
        };
        entered.wait();

        let (closed, close_finished) = mpsc::channel();
        let closing = {
            let emitter = Arc::clone(&emitter);
            std::thread::spawn(move || {
                emitter.close();
                closed.send(()).unwrap();
            })
        };
        assert!(
            close_finished
                .recv_timeout(Duration::from_millis(50))
                .is_err()
        );

        release.wait();
        publishing.join().unwrap();
        closing.join().unwrap();
        close_finished.recv().unwrap();
        assert_eq!(published.load(Ordering::SeqCst), 1);

        emitter.emit(ToolUpdate::Progress("late".into()));
        assert_eq!(published.load(Ordering::SeqCst), 1);
    }
}
