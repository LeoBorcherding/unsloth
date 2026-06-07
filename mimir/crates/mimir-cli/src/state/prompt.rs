use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::style::{Color, Modifier, Style};
use ratatui_textarea::{Input, Key, TextArea};

const CURSOR_GOLD: Color = Color::Rgb(201, 162, 77);

#[derive(Debug, Clone)]
pub struct PromptEditor {
    textarea: TextArea<'static>,
    history: Vec<String>,
    history_index: Option<usize>,
    draft_before_history: Option<String>,
}

impl PromptEditor {
    pub fn new() -> Self {
        Self::with_lines(vec![String::new()], None)
    }

    pub fn with_text(text: &str) -> Self {
        Self::with_lines(lines_from_text(text), None)
    }

    pub fn masked(mask: char) -> Self {
        Self::with_lines(vec![String::new()], Some(mask))
    }

    fn with_lines(lines: Vec<String>, mask: Option<char>) -> Self {
        Self {
            textarea: configured_textarea(lines, mask),
            history: Vec::new(),
            history_index: None,
            draft_before_history: None,
        }
    }

    pub const fn textarea(&self) -> &TextArea<'static> {
        &self.textarea
    }

    pub fn mask_char(&self) -> Option<char> {
        self.textarea.mask_char()
    }

    pub fn history(&self) -> &[String] {
        &self.history
    }

    pub fn is_empty(&self) -> bool {
        self.text().is_empty()
    }

    pub const fn is_browsing_history(&self) -> bool {
        self.history_index.is_some()
    }

    pub fn can_browse_history(&self) -> bool {
        !self.history.is_empty() && (self.is_empty() || self.is_browsing_history())
    }

    pub fn text(&self) -> String {
        self.textarea.lines().join("\n")
    }

    pub fn line_count(&self) -> usize {
        self.textarea.lines().len()
    }

    pub fn clear(&mut self) {
        let mask = self.textarea.mask_char();
        self.textarea = configured_textarea(vec![String::new()], mask);
        self.history_index = None;
        self.draft_before_history = None;
    }

    pub fn insert_str(&mut self, text: &str) {
        self.leave_history_browse();
        self.textarea.insert_str(text);
    }

    pub fn insert_newline(&mut self) {
        self.leave_history_browse();
        self.textarea.insert_newline();
    }

    pub fn handle_key(&mut self, key_event: KeyEvent) -> bool {
        self.leave_history_browse();
        self.textarea.input(input_from_key_event(key_event))
    }

    pub fn submit(&mut self) -> Option<String> {
        let submitted = self.text().trim().to_string();
        self.clear();
        if submitted.is_empty() {
            return None;
        }

        self.history.push(submitted.clone());
        Some(submitted)
    }

    pub fn history_previous(&mut self) {
        if self.history.is_empty() {
            return;
        }

        if self.history_index.is_none() {
            self.draft_before_history = Some(self.text());
        }

        let index = self
            .history_index
            .map(|index| index.saturating_sub(1))
            .unwrap_or(self.history.len() - 1);
        self.history_index = Some(index);
        self.set_text(&self.history[index].clone());
    }

    pub fn history_next(&mut self) {
        let Some(index) = self.history_index else {
            return;
        };

        if index + 1 < self.history.len() {
            let next = index + 1;
            self.history_index = Some(next);
            self.set_text(&self.history[next].clone());
        } else {
            let draft = self.draft_before_history.take().unwrap_or_default();
            self.history_index = None;
            self.set_text(&draft);
        }
    }

    fn set_text(&mut self, text: &str) {
        let mask = self.textarea.mask_char();
        self.textarea = configured_textarea(lines_from_text(text), mask);
    }

    fn leave_history_browse(&mut self) {
        self.history_index = None;
        self.draft_before_history = None;
    }
}

impl Default for PromptEditor {
    fn default() -> Self {
        Self::new()
    }
}

fn configured_textarea(lines: Vec<String>, mask: Option<char>) -> TextArea<'static> {
    let mut textarea = TextArea::new(lines);
    if let Some(mask) = mask {
        textarea.set_mask_char(mask);
    }
    textarea.set_cursor_line_style(Style::default());
    textarea.set_cursor_style(
        Style::default()
            .fg(Color::Black)
            .bg(CURSOR_GOLD)
            .add_modifier(Modifier::BOLD),
    );
    textarea
}

fn lines_from_text(text: &str) -> Vec<String> {
    if text.is_empty() {
        vec![String::new()]
    } else {
        text.lines().map(ToString::to_string).collect()
    }
}

const fn input_from_key_event(key_event: KeyEvent) -> Input {
    Input {
        key: key_from_code(key_event.code),
        ctrl: key_event.modifiers.contains(KeyModifiers::CONTROL),
        alt: key_event.modifiers.contains(KeyModifiers::ALT),
        shift: key_event.modifiers.contains(KeyModifiers::SHIFT),
    }
}

const fn key_from_code(code: KeyCode) -> Key {
    match code {
        KeyCode::Char(character) => Key::Char(character),
        KeyCode::Backspace => Key::Backspace,
        KeyCode::Enter => Key::Enter,
        KeyCode::Left => Key::Left,
        KeyCode::Right => Key::Right,
        KeyCode::Up => Key::Up,
        KeyCode::Down => Key::Down,
        KeyCode::Tab | KeyCode::BackTab => Key::Tab,
        KeyCode::Delete => Key::Delete,
        KeyCode::Home => Key::Home,
        KeyCode::End => Key::End,
        KeyCode::PageUp => Key::PageUp,
        KeyCode::PageDown => Key::PageDown,
        KeyCode::Esc => Key::Esc,
        KeyCode::F(number) => Key::F(number),
        _ => Key::Null,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crossterm::event::{KeyCode, KeyModifiers};

    #[test]
    fn submit_trims_and_records_history() {
        let mut prompt = PromptEditor::new();
        prompt.insert_str("  hello agent  ");

        let submitted = prompt.submit();

        assert_eq!(submitted.as_deref(), Some("hello agent"));
        assert!(prompt.is_empty());
        assert_eq!(prompt.history(), ["hello agent"]);
    }

    #[test]
    fn multiline_submit_preserves_internal_newline() {
        let mut prompt = PromptEditor::new();
        prompt.insert_str("first");
        prompt.insert_newline();
        prompt.insert_str("second");

        let submitted = prompt.submit();

        assert_eq!(submitted.as_deref(), Some("first\nsecond"));
    }

    #[test]
    fn handle_key_supports_utf8_input() {
        let mut prompt = PromptEditor::new();

        prompt.handle_key(KeyEvent::new(KeyCode::Char('é'), KeyModifiers::NONE));

        assert_eq!(prompt.text(), "é");
    }

    #[test]
    fn handle_key_supports_backspace() {
        let mut prompt = PromptEditor::new();
        prompt.insert_str("ab");

        prompt.handle_key(KeyEvent::new(KeyCode::Backspace, KeyModifiers::NONE));

        assert_eq!(prompt.text(), "a");
    }

    #[test]
    fn history_navigation_restores_empty_draft() {
        let mut prompt = PromptEditor::new();
        prompt.insert_str("first");
        prompt.submit();

        prompt.history_previous();
        assert_eq!(prompt.text(), "first");

        prompt.history_next();
        assert!(prompt.is_empty());
    }
}
