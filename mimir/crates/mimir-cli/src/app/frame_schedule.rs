// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::time::{Duration, Instant};

#[derive(Debug, Default)]
pub(super) struct FrameSchedule {
    deadline: Option<Instant>,
}

impl FrameSchedule {
    pub(super) fn request(&mut self, deadline: Instant) {
        self.deadline = Some(
            self.deadline
                .map_or(deadline, |current| current.min(deadline)),
        );
    }

    pub(super) const fn deadline(&self) -> Option<Instant> {
        self.deadline
    }

    pub(super) fn take_due(&mut self, now: Instant) -> bool {
        if self.deadline.is_some_and(|deadline| deadline <= now) {
            self.deadline = None;
            true
        } else {
            false
        }
    }
}

pub(super) async fn wait_until(deadline: Option<Instant>) {
    if let Some(deadline) = deadline {
        tokio::time::sleep_until(tokio::time::Instant::from_std(deadline)).await;
    } else {
        std::future::pending::<()>().await;
    }
}

const RESIZE_RENDER_INTERVAL: Duration = Duration::from_millis(75);

#[derive(Debug, Default)]
pub(super) struct ResizeRedraw {
    pending: bool,
    last_rendered_at: Option<Instant>,
    deadline: Option<Instant>,
}

impl ResizeRedraw {
    pub(super) fn request(&mut self, now: Instant) -> bool {
        self.pending = true;
        let deadline = self
            .last_rendered_at
            .map_or(now, |last| last + RESIZE_RENDER_INTERVAL);
        if deadline <= now {
            self.deadline = None;
            true
        } else {
            self.deadline = Some(deadline);
            false
        }
    }

    pub(super) const fn deadline(&self) -> Option<Instant> {
        self.deadline
    }

    pub(super) const fn blocks_draw(&self) -> bool {
        self.pending && self.deadline.is_some()
    }

    pub(super) fn take_due(&mut self, now: Instant) -> bool {
        if self.deadline.is_some_and(|deadline| deadline <= now) {
            self.deadline = None;
            true
        } else {
            false
        }
    }

    pub(super) fn mark_rendered(&mut self, now: Instant) {
        if self.pending {
            self.pending = false;
            self.deadline = None;
            self.last_rendered_at = Some(now);
        }
    }
}

/// When the start screen's sloth closes and opens its eyes, from the first frame.
const SLOTH_BLINKS: [(Duration, Duration); 2] = [
    (Duration::from_millis(1_200), Duration::from_millis(1_350)),
    (Duration::from_millis(3_600), Duration::from_millis(3_750)),
];

/// Asks for one frame per change, and for none once the sloth rests.
#[derive(Debug, Default)]
pub(super) struct SlothBlink {
    started_at: Option<Instant>,
    eyes_closed: bool,
}

impl SlothBlink {
    pub(super) fn start(&mut self, now: Instant) {
        self.started_at = Some(now);
    }

    pub(super) fn stop(&mut self) {
        *self = Self::default();
    }

    pub(super) const fn eyes_closed(&self) -> bool {
        self.eyes_closed
    }

    pub(super) fn next_change(&self, now: Instant) -> Option<Instant> {
        let started_at = self.started_at?;
        SLOTH_BLINKS
            .iter()
            .flat_map(|(close, open)| [started_at + *close, started_at + *open])
            .find(|change| *change > now)
    }

    /// Returns whether the eyes changed.
    pub(super) fn tick(&mut self, now: Instant) -> bool {
        let eyes_closed = self.started_at.is_some_and(|started_at| {
            let elapsed = now.saturating_duration_since(started_at);
            SLOTH_BLINKS
                .iter()
                .any(|(close, open)| (*close..*open).contains(&elapsed))
        });
        std::mem::replace(&mut self.eyes_closed, eyes_closed) != eyes_closed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sloth_blinks_twice_then_asks_for_no_more_frames() {
        let start = Instant::now();
        let mut blink = SlothBlink::default();
        assert_eq!(blink.next_change(start), None);

        blink.start(start);
        assert!(!blink.tick(start));
        let mut now = start;
        let mut eyes = Vec::new();
        while let Some(change) = blink.next_change(now) {
            now = change;
            assert!(blink.tick(now));
            eyes.push(blink.eyes_closed());
        }
        assert_eq!(eyes, [true, false, true, false]);
        assert!(now - start < Duration::from_secs(4));
        assert!(!blink.tick(now + Duration::from_secs(60)));
    }
}
