use std::time::{Duration, Instant};

use ratatui::termina::{
    Event,
    event::{KeyCode, Modifiers as KeyModifiers},
};

const BURST_GAP: Duration = Duration::from_millis(8);

/// Raw pastes use Enter for line breaks. Delay only an Enter after a fast
/// character burst until the next event distinguishes a paste from submission.
#[derive(Default)]
pub(super) struct PasteBurst {
    last_character: Option<Instant>,
    multiline: bool,
    pending_enter: Option<(Event, Instant)>,
}

impl PasteBurst {
    pub(super) fn poll_timeout(&self, normal: Duration) -> Duration {
        self.pending_enter
            .as_ref()
            .map_or(normal, |(_, at)| BURST_GAP.saturating_sub(at.elapsed()))
    }

    pub(super) fn flush(&mut self, now: Instant) -> Vec<(Event, Instant)> {
        if self
            .pending_enter
            .as_ref()
            .is_some_and(|(_, at)| now.duration_since(*at) >= BURST_GAP)
        {
            self.last_character = None;
            self.multiline = false;
            return self.pending_enter.take().into_iter().collect();
        }
        Vec::new()
    }

    pub(super) fn push(&mut self, event: Event, now: Instant) -> Vec<(Event, Instant)> {
        let mut output = self.flush(now);
        let plain = match &event {
            Event::Key(key)
                if key.modifiers == KeyModifiers::NONE || key.modifiers == KeyModifiers::SHIFT =>
            {
                Some(key.code)
            }
            _ => None,
        };
        let contiguous = self
            .last_character
            .is_some_and(|last| now.duration_since(last) <= BURST_GAP);
        if let Some((enter, at)) = self.pending_enter.take() {
            if matches!(plain, Some(KeyCode::Char(_) | KeyCode::Enter)) {
                self.multiline = true;
                output.push((Event::Paste("\n".into()), at));
            } else {
                output.push((enter, at));
            }
        }
        match plain {
            Some(KeyCode::Char(_)) => {
                if !contiguous {
                    self.multiline = false;
                }
                self.last_character = Some(now);
                output.push((event, now));
            }
            Some(KeyCode::Enter) if contiguous && self.multiline => {
                self.last_character = Some(now);
                output.push((Event::Paste("\n".into()), now));
            }
            Some(KeyCode::Enter) if contiguous => {
                self.pending_enter = Some((event, now));
            }
            _ => {
                self.last_character = None;
                self.multiline = false;
                output.push((event, now));
            }
        }
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::termina::event::KeyEvent;

    fn key(code: KeyCode) -> Event {
        Event::Key(KeyEvent::new(code, KeyModifiers::NONE))
    }

    #[test]
    fn raw_multiline_burst_turns_enter_into_paste_but_keeps_later_submit() {
        let mut burst = PasteBurst::default();
        let now = Instant::now();
        for ch in "abc".chars() {
            assert_eq!(burst.push(key(KeyCode::Char(ch)), now).len(), 1);
        }
        assert!(burst.push(key(KeyCode::Enter), now).is_empty());
        let output = burst.push(key(KeyCode::Char('d')), now + Duration::from_millis(1));
        assert!(matches!(&output[0].0, Event::Paste(text) if text == "\n"));
        assert!(matches!(&output[1].0, Event::Key(key) if key.code == KeyCode::Char('d')));
        assert!(
            matches!(&burst.push(key(KeyCode::Enter), now + Duration::from_millis(2))[0].0, Event::Paste(text) if text == "\n")
        );
        assert!(
            matches!(&burst.push(key(KeyCode::Enter), now + Duration::from_millis(20))[0].0, Event::Key(key) if key.code == KeyCode::Enter)
        );
    }

    #[test]
    fn short_first_lines_need_a_following_burst_character_to_become_paste() {
        for first in ["a", "ab"] {
            let mut burst = PasteBurst::default();
            let now = Instant::now();
            for ch in first.chars() {
                burst.push(key(KeyCode::Char(ch)), now);
            }
            assert!(burst.push(key(KeyCode::Enter), now).is_empty());
            let output = burst.push(key(KeyCode::Char('c')), now + Duration::from_millis(1));
            assert!(matches!(&output[0].0, Event::Paste(text) if text == "\n"));
            assert!(matches!(&output[1].0, Event::Key(key) if key.code == KeyCode::Char('c')));
            let output = burst.push(key(KeyCode::Enter), now + Duration::from_millis(20));
            assert!(matches!(&output[0].0, Event::Key(key) if key.code == KeyCode::Enter));
        }
        let mut burst = PasteBurst::default();
        let now = Instant::now();
        burst.push(key(KeyCode::Char('a')), now);
        let output = burst.push(key(KeyCode::Enter), now + Duration::from_millis(100));
        assert!(matches!(&output[0].0, Event::Key(key) if key.code == KeyCode::Enter));
        let output = burst.push(key(KeyCode::Char('b')), now + Duration::from_millis(101));
        assert_eq!(output.len(), 1);
        assert!(matches!(&output[0].0, Event::Key(key) if key.code == KeyCode::Char('b')));
    }

    #[test]
    fn single_line_typing_enter_and_shortcuts_are_not_swallowed() {
        let mut burst = PasteBurst::default();
        let now = Instant::now();
        for ch in "abc".chars() {
            burst.push(key(KeyCode::Char(ch)), now);
        }
        assert!(burst.push(key(KeyCode::Enter), now).is_empty());
        assert!(burst.flush(now + Duration::from_millis(7)).is_empty());
        assert!(
            matches!(&burst.flush(now + BURST_GAP)[0].0, Event::Key(key) if key.code == KeyCode::Enter)
        );
        for ch in "abc".chars() {
            burst.push(key(KeyCode::Char(ch)), now);
        }
        assert!(burst.push(key(KeyCode::Enter), now).is_empty());
        let output = burst.push(key(KeyCode::Escape), now);
        assert_eq!(output.len(), 2);
        assert!(matches!(&output[0].0, Event::Key(key) if key.code == KeyCode::Enter));
        assert!(matches!(&output[1].0, Event::Key(key) if key.code == KeyCode::Escape));
    }
}
