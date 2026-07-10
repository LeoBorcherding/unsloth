//! Turn-limit policy for bounded agent runs.

use std::num::NonZeroU32;

/// Defines a soft wrap-up boundary and its bounded grace allowance.
///
/// The soft limit changes request-local guidance but does not remove tools.
/// Runs may continue through `grace_turns` and stop before a request beyond
/// [`Self::hard_limit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TurnLimit {
    soft_limit: NonZeroU32,
    grace_turns: u32,
}

impl TurnLimit {
    /// Creates a turn limit from its soft boundary and grace allowance.
    #[must_use]
    pub const fn new(soft_limit: NonZeroU32, grace_turns: u32) -> Self {
        Self {
            soft_limit,
            grace_turns,
        }
    }

    /// Returns the turn where wrap-up guidance begins.
    #[must_use]
    pub const fn soft_limit(self) -> u32 {
        self.soft_limit.get()
    }

    /// Returns the number of turns allowed after the soft boundary.
    #[must_use]
    pub const fn grace_turns(self) -> u32 {
        self.grace_turns
    }

    /// Returns the last turn a bounded run may request.
    #[must_use]
    pub const fn hard_limit(self) -> u32 {
        self.soft_limit().saturating_add(self.grace_turns)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hard_limit_includes_the_grace_allowance() {
        let limit = TurnLimit::new(NonZeroU32::new(30).expect("nonzero"), 5);

        assert_eq!(limit.soft_limit(), 30);
        assert_eq!(limit.grace_turns(), 5);
        assert_eq!(limit.hard_limit(), 35);
    }

    #[test]
    fn hard_limit_saturates() {
        let limit = TurnLimit::new(NonZeroU32::MAX, 5);

        assert_eq!(limit.hard_limit(), u32::MAX);
    }
}
