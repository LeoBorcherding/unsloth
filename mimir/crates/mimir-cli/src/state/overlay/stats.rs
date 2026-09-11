use mimir_memory::{UsagePeriods, UsageSnapshot, UsageTotals};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StatsTab {
    #[default]
    Overview,
    Models,
}

impl StatsTab {
    pub const fn next(self) -> Self {
        match self {
            Self::Overview => Self::Models,
            Self::Models => Self::Overview,
        }
    }

    pub const fn previous(self) -> Self {
        self.next()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StatsPeriod {
    #[default]
    Overall,
    Session,
    Week,
    Month,
}

impl StatsPeriod {
    pub const ALL: [Self; 4] = [Self::Overall, Self::Session, Self::Week, Self::Month];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Overall => "All time",
            Self::Session => "Session",
            Self::Week => "This week",
            Self::Month => "This month",
        }
    }

    pub const fn next(self) -> Self {
        match self {
            Self::Overall => Self::Session,
            Self::Session => Self::Week,
            Self::Week => Self::Month,
            Self::Month => Self::Overall,
        }
    }

    #[cfg(test)]
    pub const fn previous(self) -> Self {
        match self {
            Self::Overall => Self::Month,
            Self::Session => Self::Overall,
            Self::Week => Self::Session,
            Self::Month => Self::Week,
        }
    }

    pub const fn totals(self, periods: &UsagePeriods) -> &UsageTotals {
        match self {
            Self::Overall => &periods.overall,
            Self::Session => &periods.session,
            Self::Week => &periods.week,
            Self::Month => &periods.month,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct StatsOverlay {
    pub snapshot: Option<UsageSnapshot>,
    pub error: Option<String>,
    pub tab: StatsTab,
    pub period: StatsPeriod,
    pub model_index: usize,
}

impl StatsOverlay {
    pub fn loading() -> Self {
        Self::default()
    }

    #[cfg(test)]
    pub fn loaded(snapshot: UsageSnapshot) -> Self {
        Self {
            snapshot: Some(snapshot),
            ..Self::default()
        }
    }

    pub fn select_next_tab(&mut self) {
        self.tab = self.tab.next();
        self.model_index = 0;
    }

    pub fn select_previous_tab(&mut self) {
        self.tab = self.tab.previous();
        self.model_index = 0;
    }

    pub fn select_period(&mut self, period: StatsPeriod) {
        self.period = period;
        self.model_index = 0;
    }

    pub fn select_next_period(&mut self) {
        self.select_period(self.period.next());
    }

    #[cfg(test)]
    pub fn select_previous_period(&mut self) {
        self.select_period(self.period.previous());
    }

    pub fn scroll_models(&mut self, rows: isize) {
        let count = self.snapshot.as_ref().map_or(0, |snapshot| {
            snapshot
                .models
                .iter()
                .filter(|model| self.period.totals(&model.periods).requests > 0)
                .count()
        });
        let max_index = count.saturating_sub(1);
        self.model_index = self.model_index.saturating_add_signed(rows).min(max_index);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tabs_periods_and_model_scroll_wrap_cleanly() {
        let mut stats = StatsOverlay::loaded(UsageSnapshot {
            models: vec![
                mimir_memory::ModelUsage {
                    periods: UsagePeriods {
                        overall: UsageTotals {
                            requests: 1,
                            ..UsageTotals::default()
                        },
                        ..UsagePeriods::default()
                    },
                    ..mimir_memory::ModelUsage::default()
                },
                mimir_memory::ModelUsage {
                    periods: UsagePeriods {
                        overall: UsageTotals {
                            requests: 1,
                            ..UsageTotals::default()
                        },
                        ..UsagePeriods::default()
                    },
                    ..mimir_memory::ModelUsage::default()
                },
            ],
            ..UsageSnapshot::default()
        });
        stats.select_previous_period();
        assert_eq!(stats.period, StatsPeriod::Month);
        stats.select_next_period();
        assert_eq!(stats.period, StatsPeriod::Overall);
        stats.select_next_tab();
        assert_eq!(stats.tab, StatsTab::Models);
        stats.scroll_models(20);
        assert_eq!(stats.model_index, 1);
        stats.select_period(StatsPeriod::Session);
        assert_eq!(stats.model_index, 0);
        stats.scroll_models(-20);
        assert_eq!(stats.model_index, 0);
    }
}
