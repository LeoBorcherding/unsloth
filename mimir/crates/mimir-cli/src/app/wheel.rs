//! Mouse-wheel scrolling that stays precise for single notches and speeds up
//! for flings.

use std::time::{Duration, Instant};

/// A pause this long ends a fling; the next notch moves one row again.
const STREAK_GAP: Duration = Duration::from_millis(150);
/// Some terminals (Ghostty) report one notch as several events a few
/// milliseconds apart. Each scrolls a row, but they must not read as a fling.
const SAME_NOTCH: Duration = Duration::from_millis(6);
/// The recent intervals averaged into the fling speed.
const HISTORY: usize = 3;
const MAX_ROWS_PER_EVENT: f64 = 6.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Direction {
    Up,
    Down,
}

#[derive(Default)]
pub(super) struct WheelScroll {
    /// The previous event, including repeated reports of one notch.
    last_event: Option<(Direction, Instant)>,
    /// When the current notch began; fling speed is measured between notches.
    notch_at: Option<Instant>,
    intervals: Vec<Duration>,
    /// Fractional rows owed by the acceleration curve.
    carry: f64,
}

impl WheelScroll {
    /// Rows one wheel event received at `at` should scroll.
    pub(super) fn rows(&mut self, direction: Direction, at: Instant) -> u16 {
        let since_event = self
            .last_event
            .replace((direction, at))
            .filter(|(last, _)| *last == direction)
            .map(|(_, last)| at.saturating_duration_since(last));
        let (Some(since_event), Some(notch_at)) = (since_event, self.notch_at) else {
            return self.restart(at);
        };
        if since_event > STREAK_GAP {
            return self.restart(at);
        }
        if since_event < SAME_NOTCH {
            return 1;
        }
        self.notch_at = Some(at);
        if self.intervals.len() == HISTORY {
            self.intervals.remove(0);
        }
        self.intervals.push(at.saturating_duration_since(notch_at));
        let count = u32::try_from(self.intervals.len()).expect("bounded by HISTORY");
        let average = self.intervals.iter().sum::<Duration>() / count;
        // A notch every 100 ms is velocity 1. The curve stays near one row for
        // relaxed scrolling and bends up for tight bursts.
        let velocity = 0.1 / average.as_secs_f64();
        let multiplier = 0.8f64.mul_add((velocity / 3.0).exp() - 1.0, 1.0);
        self.carry += multiplier.min(MAX_ROWS_PER_EVENT);
        let rows = self.carry.trunc();
        self.carry -= rows;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a whole number from 1 to MAX_ROWS_PER_EVENT"
        )]
        let rows = rows as u16;
        rows
    }

    fn restart(&mut self, at: Instant) -> u16 {
        self.notch_at = Some(at);
        self.intervals.clear();
        self.carry = 0.0;
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ticks(
        wheel: &mut WheelScroll,
        direction: Direction,
        start: Instant,
        every_ms: u64,
        count: u64,
    ) -> Vec<u16> {
        (0..count)
            .map(|index| wheel.rows(direction, start + Duration::from_millis(index * every_ms)))
            .collect()
    }

    #[test]
    fn deliberate_notches_scroll_one_row_each() {
        let mut wheel = WheelScroll::default();
        let rows = ticks(&mut wheel, Direction::Up, Instant::now(), 200, 5);
        assert_eq!(rows, [1, 1, 1, 1, 1]);
    }

    #[test]
    fn a_fling_accelerates_to_the_cap() {
        let mut wheel = WheelScroll::default();
        let rows = ticks(&mut wheel, Direction::Down, Instant::now(), 10, 12);
        assert_eq!(rows[0], 1);
        assert!(rows.windows(2).all(|pair| pair[0] <= pair[1]), "{rows:?}");
        assert_eq!(*rows.last().unwrap(), 6);
    }

    #[test]
    fn moderate_scrolling_stays_near_one_row() {
        let mut wheel = WheelScroll::default();
        let total: u16 = ticks(&mut wheel, Direction::Down, Instant::now(), 100, 10)
            .iter()
            .sum();
        assert!((10..=14).contains(&total), "{total}");
    }

    #[test]
    fn repeated_reports_of_one_notch_do_not_accelerate() {
        let mut wheel = WheelScroll::default();
        let start = Instant::now();
        // Three notches 120 ms apart, each reported three times 4 ms apart.
        let rows: Vec<u16> = (0..3u64)
            .flat_map(|notch| (0..3u64).map(move |report| notch * 120 + report * 4))
            .map(|ms| wheel.rows(Direction::Up, start + Duration::from_millis(ms)))
            .collect();
        assert_eq!(rows, [1; 9]);
    }

    #[test]
    fn reversing_or_pausing_restarts_at_one_row() {
        let mut wheel = WheelScroll::default();
        let start = Instant::now();
        let fling = ticks(&mut wheel, Direction::Down, start, 10, 8);
        assert!(*fling.last().unwrap() > 1);
        assert_eq!(
            wheel.rows(Direction::Up, start + Duration::from_millis(80)),
            1
        );
        ticks(
            &mut wheel,
            Direction::Up,
            start + Duration::from_millis(90),
            10,
            8,
        );
        assert_eq!(
            wheel.rows(Direction::Up, start + Duration::from_millis(400)),
            1
        );
    }
}
