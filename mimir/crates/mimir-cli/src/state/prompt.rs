// Mimir adapted paste numbering under Apache-2.0. See crates/mimir-cli/NOTICE.

use std::{
    borrow::Cow,
    collections::{HashMap, VecDeque},
};

use ratatui::style::{Color, Modifier, Style};
use ratatui_textarea::{Input, Key, TextArea};

const CURSOR_GOLD: Color = Color::Rgb(201, 162, 77);
/// Mirrors ChatGPT's threshold for hiding large pasted text behind a placeholder.
pub(crate) const LARGE_PASTE_CHAR_THRESHOLD: usize = 1000;

#[derive(Debug, Clone, PartialEq, Eq)]
struct PendingPaste {
    placeholder: String,
    text: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TextEdit {
    key: TextEditKey,
    modifiers: TextEditModifiers,
}

impl TextEdit {
    pub(crate) const fn new(key: TextEditKey, modifiers: TextEditModifiers) -> Self {
        Self { key, modifiers }
    }

    pub(crate) const fn plain_char(character: char) -> Self {
        Self::new(
            TextEditKey::Char(character),
            TextEditModifiers::new(false, false, false),
        )
    }

    pub(crate) const fn is_backspace(self) -> bool {
        matches!(self.key, TextEditKey::Backspace)
    }

    pub(crate) const fn is_plain_char(self, expected: char) -> bool {
        matches!(self.key, TextEditKey::Char(character) if character == expected)
            && !self.modifiers.ctrl
            && !self.modifiers.alt
            && !self.modifiers.shift
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TextEditKey {
    Backspace,
    Char(char),
    Delete,
    Down,
    End,
    Enter,
    F(u8),
    Home,
    Left,
    Null,
    PageDown,
    PageUp,
    Right,
    Tab,
    Up,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TextEditModifiers {
    ctrl: bool,
    alt: bool,
    shift: bool,
}

impl TextEditModifiers {
    pub(crate) const fn new(ctrl: bool, alt: bool, shift: bool) -> Self {
        Self { ctrl, alt, shift }
    }
}

#[derive(Debug, Clone)]
pub struct PromptEditor {
    textarea: TextArea<'static>,
    history: Vec<String>,
    history_index: Option<usize>,
    draft_before_history: Option<String>,
    pending_pastes: Vec<PendingPaste>,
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
            pending_pastes: Vec::new(),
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
        self.pending_pastes.clear();
    }

    pub fn insert_str(&mut self, text: &str) {
        self.leave_history_browse();
        self.textarea.insert_str(text);
    }

    pub fn insert_paste(&mut self, text: &str) {
        let text = normalize_paste_newlines(text);
        let char_count = text.chars().count();
        if char_count > LARGE_PASTE_CHAR_THRESHOLD {
            self.leave_history_browse();
            self.prune_missing_pending_pastes();
            let placeholder = self.next_large_paste_placeholder(char_count);
            self.textarea.insert_str(&placeholder);
            self.pending_pastes.push(PendingPaste {
                placeholder,
                text: text.into_owned(),
            });
            return;
        }

        self.insert_str(&text);
    }

    pub fn insert_newline(&mut self) {
        self.leave_history_browse();
        self.textarea.insert_newline();
    }

    pub(crate) fn apply_edit(&mut self, edit: TextEdit) -> bool {
        self.leave_history_browse();
        let handled = self.textarea.input(input_from_text_edit(edit));
        self.prune_missing_pending_pastes();
        handled
    }

    pub fn submit(&mut self) -> Option<String> {
        let submitted = self.expanded_text().trim().to_string();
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
            .map_or(self.history.len() - 1, |index| index.saturating_sub(1));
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
        self.pending_pastes.clear();
    }

    fn leave_history_browse(&mut self) {
        self.history_index = None;
        self.draft_before_history = None;
    }

    fn expanded_text(&self) -> String {
        expand_pending_pastes(&self.text(), &self.pending_pastes)
    }

    fn next_large_paste_placeholder(&self, char_count: usize) -> String {
        let base = format!("[Pasted Content {char_count} chars]");
        let prefix = format!("{base} #");
        let mut max_suffix = 0usize;

        for paste in &self.pending_pastes {
            if paste.placeholder == base {
                max_suffix = max_suffix.max(1);
                continue;
            }
            if let Some(suffix) = paste.placeholder.strip_prefix(&prefix)
                && let Ok(value) = suffix.parse::<usize>()
            {
                max_suffix = max_suffix.max(value);
            }
        }

        if max_suffix == 0 {
            base
        } else {
            format!("{base} #{}", max_suffix + 1)
        }
    }

    fn prune_missing_pending_pastes(&mut self) {
        if self.pending_pastes.is_empty() {
            return;
        }

        let text = self.text();
        self.pending_pastes
            .retain(|paste| text.contains(&paste.placeholder));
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

pub(crate) fn normalize_paste_newlines(text: &str) -> Cow<'_, str> {
    if text.contains('\r') {
        Cow::Owned(text.replace("\r\n", "\n").replace('\r', "\n"))
    } else {
        Cow::Borrowed(text)
    }
}

fn expand_pending_pastes(text: &str, pending_pastes: &[PendingPaste]) -> String {
    if pending_pastes.is_empty() {
        return text.to_string();
    }

    let mut pending_by_placeholder = HashMap::<&str, VecDeque<&str>>::new();
    for paste in pending_pastes {
        pending_by_placeholder
            .entry(&paste.placeholder)
            .or_default()
            .push_back(&paste.text);
    }

    let mut placeholders = pending_by_placeholder
        .keys()
        .map(|placeholder| (*placeholder).to_string())
        .collect::<Vec<_>>();
    placeholders.sort_unstable_by_key(|placeholder| std::cmp::Reverse(placeholder.len()));

    let mut expanded = String::with_capacity(text.len());
    let mut cursor = 0usize;
    while cursor < text.len() {
        let replacement = placeholders.iter().find_map(|placeholder| {
            text[cursor..].starts_with(placeholder).then(|| {
                pending_by_placeholder
                    .get_mut(placeholder.as_str())
                    .and_then(VecDeque::pop_front)
                    .map(|actual| (placeholder.as_str(), actual))
            })?
        });

        if let Some((placeholder, actual)) = replacement {
            expanded.push_str(actual);
            cursor += placeholder.len();
        } else if let Some(character) = text[cursor..].chars().next() {
            expanded.push(character);
            cursor += character.len_utf8();
        } else {
            break;
        }
    }

    expanded
}

const fn input_from_text_edit(edit: TextEdit) -> Input {
    Input {
        key: key_from_text_edit_key(edit.key),
        ctrl: edit.modifiers.ctrl,
        alt: edit.modifiers.alt,
        shift: edit.modifiers.shift,
    }
}

const fn key_from_text_edit_key(key: TextEditKey) -> Key {
    match key {
        TextEditKey::Char(character) => Key::Char(character),
        TextEditKey::Backspace => Key::Backspace,
        TextEditKey::Enter => Key::Enter,
        TextEditKey::Left => Key::Left,
        TextEditKey::Right => Key::Right,
        TextEditKey::Up => Key::Up,
        TextEditKey::Down => Key::Down,
        TextEditKey::Tab => Key::Tab,
        TextEditKey::Delete => Key::Delete,
        TextEditKey::Home => Key::Home,
        TextEditKey::End => Key::End,
        TextEditKey::PageUp => Key::PageUp,
        TextEditKey::PageDown => Key::PageDown,
        TextEditKey::F(number) => Key::F(number),
        TextEditKey::Null => Key::Null,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn paste_normalizes_carriage_returns() {
        let mut prompt = PromptEditor::new();

        prompt.insert_paste("first\rsecond\r\nthird");

        assert_eq!(prompt.text(), "first\nsecond\nthird");
    }

    #[test]
    fn large_paste_uses_placeholder_and_expands_on_submit() {
        let mut prompt = PromptEditor::new();
        let large = "x".repeat(LARGE_PASTE_CHAR_THRESHOLD + 10);
        let placeholder = format!("[Pasted Content {} chars]", large.chars().count());

        prompt.insert_paste(&large);

        assert_eq!(prompt.text(), placeholder);
        let submitted = prompt.submit();
        assert_eq!(submitted.as_deref(), Some(large.as_str()));
    }

    #[test]
    fn duplicate_large_paste_placeholders_get_suffixes() {
        let mut prompt = PromptEditor::new();
        let large = "x".repeat(LARGE_PASTE_CHAR_THRESHOLD + 10);
        let base = format!("[Pasted Content {} chars]", large.chars().count());

        prompt.insert_paste(&large);
        prompt.insert_str(" ");
        prompt.insert_paste(&large);

        assert_eq!(prompt.text(), format!("{base} {base} #2"));
        let submitted = prompt.submit();
        let expected = format!("{large} {large}");
        assert_eq!(submitted.as_deref(), Some(expected.as_str()));
    }

    #[test]
    fn edited_large_paste_placeholder_drops_pending_payload() {
        let mut prompt = PromptEditor::new();
        let large = "x".repeat(LARGE_PASTE_CHAR_THRESHOLD + 10);

        prompt.insert_paste(&large);
        prompt.apply_edit(TextEdit::new(
            TextEditKey::Backspace,
            TextEditModifiers::new(false, false, false),
        ));

        let submitted = prompt.submit().expect("edited placeholder text remains");
        assert_ne!(submitted, large);
        assert!(submitted.contains("[Pasted Content"));
    }

    #[test]
    fn clear_resets_large_paste_placeholders() {
        let mut prompt = PromptEditor::new();
        let large = "x".repeat(LARGE_PASTE_CHAR_THRESHOLD + 10);
        let base = format!("[Pasted Content {} chars]", large.chars().count());

        prompt.insert_paste(&large);
        prompt.clear();
        prompt.insert_paste(&large);

        assert_eq!(prompt.text(), base);
    }

    #[test]
    fn handle_key_supports_utf8_input() {
        let mut prompt = PromptEditor::new();

        prompt.apply_edit(TextEdit::plain_char('é'));

        assert_eq!(prompt.text(), "é");
    }

    #[test]
    fn handle_key_supports_backspace() {
        let mut prompt = PromptEditor::new();
        prompt.insert_str("ab");

        prompt.apply_edit(TextEdit::new(
            TextEditKey::Backspace,
            TextEditModifiers::new(false, false, false),
        ));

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
