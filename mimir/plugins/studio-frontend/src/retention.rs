//! Conversation retention, deliberately independent of model/request protection.
//! Native supplies an idle generation; callers never derive it from transcript silence.

pub const RETENTION_NS: u64 = 30 * 60 * 1_000_000_000;

#[derive(Default)]
pub struct Retention {
    eligible: Option<(u64, u64)>,
}

impl Retention {
    /// Any view/admission interrupts the continuous interval immediately, even if
    /// a view opens and closes between maintenance ticks.
    pub fn interrupt(&mut self) {
        self.eligible = None;
    }

    /// Called only for an unviewed, unretained owner. `idle_epoch` is absent while
    /// any authoritative native exclusion is busy. A changed generation also resets
    /// elapsed time, including busy->idle work that occurred entirely between
    /// observations. Returns only a candidate: native must atomically recheck the
    /// epoch and close the owning attachment.
    pub fn observe(&mut self, now: u64, idle_epoch: Option<u64>) -> Option<u64> {
        let Some(epoch) = idle_epoch else {
            self.interrupt();
            return None;
        };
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

    #[test]
    fn exactly_thirty_continuous_minutes_not_creation_age_or_transcript_age() {
        let mut retention = Retention::default();
        let start = RETENTION_NS * 7;
        assert_eq!(retention.observe(start, Some(1)), None);
        assert_eq!(retention.observe(start + RETENTION_NS - 1, Some(1)), None);
        assert_eq!(retention.observe(start + RETENTION_NS, Some(1)), Some(1));
    }

    #[test]
    fn any_view_or_busy_transition_starts_a_fresh_interval() {
        let mut retention = Retention::default();
        retention.observe(0, Some(1));
        retention.interrupt(); // viewed at RETENTION_NS - 1
        assert_eq!(retention.observe(RETENTION_NS, Some(1)), None);
        retention.observe(RETENTION_NS * 2 - 1, None);
        assert_eq!(retention.observe(RETENTION_NS * 2, Some(2)), None);
        assert_eq!(retention.observe(RETENTION_NS * 3 - 1, Some(2)), None);
        assert_eq!(retention.observe(RETENTION_NS * 3, Some(2)), Some(2));
    }

    #[test]
    fn transient_busy_work_between_ticks_and_transient_view_reset() {
        let mut retention = Retention::default();
        retention.observe(0, Some(1));
        assert_eq!(retention.observe(RETENTION_NS, Some(2)), None);
        retention.interrupt(); // view arrived and left between observations
        assert_eq!(retention.observe(RETENTION_NS * 2, Some(2)), None);
        assert_eq!(retention.observe(RETENTION_NS * 3, Some(2)), Some(2));
    }
}
