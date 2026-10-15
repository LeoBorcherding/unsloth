//! Conversation retention, deliberately independent of model/request protection.
//! Native supplies an idle generation; callers never derive it from transcript silence.

pub const RETENTION_NS: u64 = 30 * 60 * 1_000_000_000;

#[derive(Default)]
pub struct Retention {
    eligible: Option<(u64, u64)>,
    pub cleanup_failed: bool,
}

impl Retention {
    /// Any view/admission interrupts the continuous interval immediately, even if
    /// a view opens and closes between maintenance ticks.
    pub fn interrupt(&mut self) {
        self.eligible = None;
    }

    /// `idle_epoch` is absent while any authoritative native exclusion is busy.
    /// A changed generation also resets elapsed time, including busy->idle work
    /// that occurred entirely between observations. Returns only a candidate:
    /// native must atomically recheck the epoch and close the owning attachment.
    pub fn observe(
        &mut self,
        clock: impl FnOnce() -> u64,
        viewed: bool,
        idle_epoch: Option<u64>,
    ) -> Option<u64> {
        if viewed || self.cleanup_failed {
            self.interrupt();
            return None;
        }
        let Some(epoch) = idle_epoch else {
            self.interrupt();
            return None;
        };
        // Sample after this owner's native observation, never reuse the start
        // of a maintenance pass across another owner's awaited cleanup.
        let now = clock();
        let (since, previous) = *self.eligible.get_or_insert((now, epoch));
        if previous != epoch || now < since {
            self.eligible = Some((now, epoch));
            return None;
        }
        (now - since >= RETENTION_NS).then_some(epoch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    impl Retention {
        fn at(&mut self, now: u64, viewed: bool, epoch: Option<u64>) -> Option<u64> {
            self.observe(|| now, viewed, epoch)
        }
    }

    #[test]
    fn retained_attachments_interrupt_retirement_until_every_completion_is_reconciled() {
        use std::rc::Rc;

        // The pump retains the same Rc for every command, not just commands
        // with delivery receipts. Moving it into a completion still owns work.
        let attachment = Rc::new(());
        let pending = || Rc::strong_count(&attachment) > 1;
        let mut retention = Retention::default();
        assert!(!pending());
        assert_eq!(retention.at(0, pending(), Some(7)), None);
        let unpolled = attachment.clone();
        let other = attachment.clone();
        assert_eq!(retention.at(RETENTION_NS, pending(), Some(7)), None);
        let completed = unpolled;
        assert!(pending(), "a native result still needs reconciliation");
        drop(completed);
        assert!(pending(), "another completion is still owed");
        drop(other);
        assert!(!pending());
        assert_eq!(retention.at(RETENTION_NS, pending(), Some(7)), None);
        assert_eq!(retention.at(2 * RETENTION_NS - 1, pending(), Some(7)), None);
        assert_eq!(retention.at(2 * RETENTION_NS, pending(), Some(7)), Some(7));
    }

    #[test]
    fn awaited_cleanup_does_not_backdate_another_owners_new_idle_interval() {
        use std::cell::Cell;
        let clock = Cell::new(0);
        let mut first = Retention::default();
        let mut second = Retention::default();
        first.observe(|| clock.get(), false, Some(1));
        second.observe(|| clock.get(), false, None); // still working
        clock.set(RETENTION_NS);
        assert_eq!(first.observe(|| clock.get(), false, Some(1)), Some(1));
        // Hold first's cleanup while second finishes. The observation clock is
        // sampled per owner only after that owner's native quiescence is read.
        clock.set(RETENTION_NS + 120_000_000_000);
        assert_eq!(second.observe(|| clock.get(), false, Some(2)), None);
        clock.set(RETENTION_NS * 2);
        assert_eq!(second.observe(|| clock.get(), false, Some(2)), None);
        clock.set(RETENTION_NS * 2 + 120_000_000_000 - 1);
        assert_eq!(second.observe(|| clock.get(), false, Some(2)), None);
        clock.set(RETENTION_NS * 2 + 120_000_000_000);
        assert_eq!(second.observe(|| clock.get(), false, Some(2)), Some(2));
    }

    #[test]
    fn exactly_thirty_continuous_minutes_not_creation_age_or_transcript_age() {
        let mut retention = Retention::default();
        assert_eq!(retention.at(RETENTION_NS * 5, true, Some(1)), None);
        let start = RETENTION_NS * 7;
        assert_eq!(retention.at(start, false, Some(1)), None);
        assert_eq!(retention.at(start + RETENTION_NS - 1, false, Some(1)), None);
        assert_eq!(retention.at(start + RETENTION_NS, false, Some(1)), Some(1));
    }

    #[test]
    fn any_view_or_busy_transition_starts_a_fresh_interval() {
        let mut retention = Retention::default();
        retention.at(0, false, Some(1));
        retention.at(RETENTION_NS - 1, true, Some(1));
        assert_eq!(retention.at(RETENTION_NS, false, Some(1)), None);
        retention.at(RETENTION_NS * 2 - 1, false, None);
        assert_eq!(retention.at(RETENTION_NS * 2, false, Some(2)), None);
        assert_eq!(retention.at(RETENTION_NS * 3 - 1, false, Some(2)), None);
        assert_eq!(retention.at(RETENTION_NS * 3, false, Some(2)), Some(2));
    }

    #[test]
    fn transient_busy_work_between_ticks_and_transient_view_reset() {
        let mut retention = Retention::default();
        retention.at(0, false, Some(1));
        assert_eq!(retention.at(RETENTION_NS, false, Some(2)), None);
        retention.interrupt(); // view arrived and left between observations
        assert_eq!(retention.at(RETENTION_NS * 2, false, Some(2)), None);
        assert_eq!(retention.at(RETENTION_NS * 3, false, Some(2)), Some(2));
    }

    #[test]
    fn cleanup_failure_is_not_success_or_an_automatic_retry_loop() {
        let mut retention = Retention::default();
        retention.at(0, false, Some(1));
        retention.cleanup_failed = true;
        assert_eq!(retention.at(RETENTION_NS * 100, false, Some(1)), None);
    }
}
