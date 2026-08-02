use std::time::Instant;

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

const RESIZE_RENDER_INTERVAL: std::time::Duration = std::time::Duration::from_millis(75);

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

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn schedule_coalesces_to_earliest_deadline_and_is_silent_when_empty() {
        let now = Instant::now();
        let mut schedule = FrameSchedule::default();
        assert_eq!(schedule.deadline(), None);
        schedule.request(now + Duration::from_millis(100));
        schedule.request(now + Duration::from_millis(16));
        schedule.request(now + Duration::from_millis(50));
        assert_eq!(schedule.deadline(), Some(now + Duration::from_millis(16)));
        assert!(!schedule.take_due(now));
        assert!(schedule.take_due(now + Duration::from_millis(16)));
        assert_eq!(schedule.deadline(), None);
    }

    #[test]
    fn resize_redraw_is_immediate_then_rate_limited_with_a_final_frame() {
        let now = Instant::now();
        let mut resize = ResizeRedraw::default();

        assert!(resize.request(now));
        resize.mark_rendered(now);

        assert!(!resize.request(now + Duration::from_millis(1)));
        assert!(resize.blocks_draw());
        assert_eq!(resize.deadline(), Some(now + RESIZE_RENDER_INTERVAL));
        let just_before_deadline = (now + RESIZE_RENDER_INTERVAL)
            .checked_sub(Duration::from_millis(1))
            .expect("resize deadline exceeds one millisecond");
        assert!(!resize.take_due(just_before_deadline));
        assert!(resize.take_due(now + RESIZE_RENDER_INTERVAL));
        assert!(!resize.blocks_draw());

        resize.mark_rendered(now + RESIZE_RENDER_INTERVAL);
        assert_eq!(resize.deadline(), None);
    }
}
