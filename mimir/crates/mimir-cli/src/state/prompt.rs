// Mimir adapted paste numbering under Apache-2.0. See crates/mimir-cli/NOTICE.

use std::{
    borrow::Cow,
    collections::{HashMap, VecDeque},
    ops::Range,
    path::PathBuf,
};

use cersei::{LineRange, RunReference, RunReferenceKind};
use ratatui::{
    buffer::CellWidth,
    style::{Color, Modifier, Style},
};
use ratatui_textarea::{CursorMove, DataCursor, Input, Key, TextArea, WrapMode};
use textwrap::Options;

const CURSOR_GOLD: Color = Color::Rgb(201, 162, 77);
/// Mirrors ChatGPT's threshold for hiding large pasted text behind a placeholder.
pub(crate) const LARGE_PASTE_CHAR_THRESHOLD: usize = 1000;

#[derive(Debug, Clone, PartialEq, Eq)]
struct PendingPaste {
    placeholder: String,
    text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubmittedPrompt {
    text: String,
    references: Vec<RunReference>,
}

impl SubmittedPrompt {
    pub(crate) fn new(text: String, references: Vec<RunReference>) -> Self {
        Self { text, references }
    }

    pub(crate) fn text(&self) -> &str {
        &self.text
    }

    pub(crate) fn into_agent_input(self) -> cersei::RunInput {
        cersei::RunInput::new(self.text).with_references(self.references)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReferenceToken {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) raw_query: String,
    pub(crate) search_query: String,
    quoted: bool,
}

impl ReferenceToken {
    pub(crate) fn new(start: usize, end: usize, raw_query: String) -> Self {
        Self::with_quote_style(start, end, raw_query, false)
    }

    fn quoted(start: usize, end: usize, raw_query: String) -> Self {
        Self::with_quote_style(start, end, raw_query, true)
    }

    fn with_quote_style(start: usize, end: usize, raw_query: String, quoted: bool) -> Self {
        let (search_query, _) = raw_query_path_and_range(&raw_query);
        let search_query = search_query.to_string();
        Self {
            start,
            end,
            raw_query,
            search_query,
            quoted,
        }
    }

    pub(crate) fn line_range_suffix(&self) -> &str {
        self.raw_query
            .split_once('#')
            .map_or("", |(_, suffix)| suffix)
    }

    const fn is_quoted(&self) -> bool {
        self.quoted
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PromptReference {
    range: Range<usize>,
    visible_path: String,
    path: PathBuf,
    kind: RunReferenceKind,
    line_range: Option<LineRange>,
}

impl PromptReference {
    fn to_run_reference(&self, text: &str) -> Option<RunReference> {
        let visible_text = text.get(self.range.clone())?.to_string();
        let mut reference = RunReference::new(visible_text, self.path.clone(), self.kind);
        if let Some(line_range) = self.line_range {
            reference = reference.with_line_range(line_range);
        }
        Some(reference)
    }

    fn sync_from_text(&mut self, text: &str) -> bool {
        let Some(visible_text) = text.get(self.range.clone()) else {
            return false;
        };
        let Some((visible_path, line_range)) = parse_visible_reference(visible_text) else {
            return false;
        };
        if visible_path != self.visible_path {
            return false;
        }
        self.line_range = line_range;
        true
    }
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

    #[cfg(test)]
    pub(crate) const fn backspace() -> Self {
        Self::new(
            TextEditKey::Backspace,
            TextEditModifiers::new(false, false, false),
        )
    }

    #[cfg(test)]
    pub(crate) const fn delete() -> Self {
        Self::new(
            TextEditKey::Delete,
            TextEditModifiers::new(false, false, false),
        )
    }

    pub(crate) const fn is_backspace(self) -> bool {
        matches!(self.key, TextEditKey::Backspace)
    }

    pub(crate) const fn is_tab(self) -> bool {
        matches!(self.key, TextEditKey::Tab)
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
    references: Vec<PromptReference>,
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
            references: Vec::new(),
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

    pub fn visual_line_count(&self, width: u16) -> usize {
        let width = usize::from(width.max(1));
        self.textarea
            .lines()
            .iter()
            .map(|line| visual_line_count(line, width))
            .sum()
    }

    pub fn clear(&mut self) {
        let mask = self.textarea.mask_char();
        self.textarea = configured_textarea(vec![String::new()], mask);
        self.history_index = None;
        self.draft_before_history = None;
        self.pending_pastes.clear();
        self.references.clear();
    }

    pub fn replace_text(&mut self, text: &str) {
        self.set_text(text);
        self.history_index = None;
        self.draft_before_history = None;
    }

    pub fn insert_str(&mut self, text: &str) {
        self.leave_history_browse();
        let old_text = self.text();
        self.textarea.insert_str(text);
        self.sync_references_after_text_change(&old_text);
    }

    pub fn insert_paste(&mut self, text: &str) {
        let text = normalize_paste_newlines(text);
        let char_count = text.chars().count();
        if char_count > LARGE_PASTE_CHAR_THRESHOLD {
            self.leave_history_browse();
            self.prune_missing_pending_pastes();
            let placeholder = self.next_large_paste_placeholder(char_count);
            let old_text = self.text();
            self.textarea.insert_str(&placeholder);
            self.pending_pastes.push(PendingPaste {
                placeholder,
                text: text.into_owned(),
            });
            self.sync_references_after_text_change(&old_text);
            return;
        }

        self.insert_str(&text);
    }

    pub fn insert_newline(&mut self) {
        self.leave_history_browse();
        let old_text = self.text();
        self.textarea.insert_newline();
        self.sync_references_after_text_change(&old_text);
    }

    pub(crate) fn apply_edit(&mut self, edit: TextEdit) -> bool {
        self.leave_history_browse();
        if let Some(range) = self.pending_paste_range_for_edit(edit) {
            self.replace_range(range.start, range.end, "");
            return true;
        }
        let old_text = self.text();
        let handled = self.textarea.input(input_from_text_edit(edit));
        self.prune_missing_pending_pastes();
        self.sync_references_after_text_change(&old_text);
        handled
    }

    pub fn insert_reference(
        &mut self,
        token: &ReferenceToken,
        path: PathBuf,
        kind: RunReferenceKind,
        suffix: &str,
    ) {
        self.leave_history_browse();
        let visible_path = visible_path_for_reference(&path, kind);
        let line_range = suffix.parse().ok();
        let replacement = reference_text_for_path(&visible_path, token.is_quoted(), suffix);
        let reference_range = token.start..token.start + replacement.len();
        self.replace_range(token.start, token.end, &replacement);
        self.references.push(PromptReference {
            range: reference_range.clone(),
            visible_path,
            path,
            kind,
            line_range,
        });
        self.references
            .sort_unstable_by_key(|reference| reference.range.start);
        if matches!(kind, RunReferenceKind::Directory) && replacement.ends_with('"') {
            self.move_cursor_to_byte_offset(reference_range.end.saturating_sub(1));
        }
    }

    pub fn active_reference_token(&self) -> Option<ReferenceToken> {
        active_reference_token(&self.text(), self.cursor_byte_offset()?)
    }

    pub fn submit(&mut self) -> Option<SubmittedPrompt> {
        let text = self.text();
        let submitted = self.expanded_text().trim().to_string();
        let references = references_for_submission(&text, &self.references);
        self.clear();
        if submitted.is_empty() {
            return None;
        }

        self.history.push(submitted.clone());
        Some(SubmittedPrompt::new(submitted, references))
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
        self.references.clear();
    }

    fn leave_history_browse(&mut self) {
        self.history_index = None;
        self.draft_before_history = None;
    }

    fn expanded_text(&self) -> String {
        expand_pending_pastes(&self.text(), &self.pending_pastes)
    }

    fn cursor_byte_offset(&self) -> Option<usize> {
        let DataCursor(row, col) = self.textarea.cursor();
        byte_offset_for_cursor(self.textarea.lines(), row, col)
    }

    fn replace_range(&mut self, start: usize, end: usize, replacement: &str) {
        let old_text = self.text();
        let Some((row, col)) = cursor_for_byte_offset(self.textarea.lines(), start) else {
            return;
        };
        self.textarea.move_cursor(CursorMove::Jump(
            u16::try_from(row).unwrap_or(u16::MAX),
            u16::try_from(col).unwrap_or(u16::MAX),
        ));
        let delete_chars = old_text[start..end].chars().count();
        self.textarea.delete_str(delete_chars);
        self.textarea.insert_str(replacement);
        self.prune_missing_pending_pastes();
        self.sync_references_after_text_change(&old_text);
    }

    fn move_cursor_to_byte_offset(&mut self, offset: usize) {
        if let Some((row, col)) = cursor_for_byte_offset(self.textarea.lines(), offset) {
            self.textarea.move_cursor(CursorMove::Jump(
                u16::try_from(row).unwrap_or(u16::MAX),
                u16::try_from(col).unwrap_or(u16::MAX),
            ));
        }
    }

    fn sync_references_after_text_change(&mut self, old_text: &str) {
        if self.references.is_empty() {
            return;
        }
        let new_text = self.text();
        let Some(diff) = TextDiff::between(old_text, &new_text) else {
            return;
        };
        let inserted_text = new_text.get(diff.new_changed.clone()).unwrap_or("");
        for reference in &mut self.references {
            diff.apply_to_range(&mut reference.range, inserted_text);
        }
        self.references
            .retain_mut(|reference| reference.sync_from_text(&new_text));
    }

    fn pending_paste_range_for_edit(&self, edit: TextEdit) -> Option<Range<usize>> {
        let cursor = self.cursor_byte_offset()?;
        match edit.key {
            TextEditKey::Backspace if !edit.modifiers.ctrl && !edit.modifiers.alt => {
                self.pending_paste_range_touching(cursor, PasteEditDirection::Backward)
            }
            TextEditKey::Delete if !edit.modifiers.ctrl && !edit.modifiers.alt => {
                self.pending_paste_range_touching(cursor, PasteEditDirection::Forward)
            }
            _ => None,
        }
    }

    fn pending_paste_range_touching(
        &self,
        cursor: usize,
        direction: PasteEditDirection,
    ) -> Option<Range<usize>> {
        if self.pending_pastes.is_empty() {
            return None;
        }

        let text = self.text();
        pending_paste_matches(&text, &self.pending_pastes)
            .into_iter()
            .find(|found| direction.touches(cursor, &found.range))
            .map(|found| found.range)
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
        let mut visible_counts = vec![0usize; self.pending_pastes.len()];
        for found in pending_paste_matches(&text, &self.pending_pastes) {
            visible_counts[found.paste_index] += 1;
        }

        let mut paste_index = 0usize;
        self.pending_pastes.retain(|_| {
            let keep = visible_counts.get_mut(paste_index).is_some_and(|count| {
                if *count == 0 {
                    return false;
                }
                *count -= 1;
                true
            });
            paste_index += 1;
            keep
        });
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PendingPasteMatch {
    paste_index: usize,
    range: Range<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TextDiff {
    old_changed: Range<usize>,
    new_changed: Range<usize>,
}

impl TextDiff {
    fn between(old_text: &str, new_text: &str) -> Option<Self> {
        if old_text == new_text {
            return None;
        }

        let mut prefix = 0usize;
        for ((old_index, old_char), (new_index, new_char)) in
            old_text.char_indices().zip(new_text.char_indices())
        {
            if old_char != new_char {
                break;
            }
            prefix = old_index
                .saturating_add(old_char.len_utf8())
                .min(new_index.saturating_add(new_char.len_utf8()));
        }

        let mut old_suffix = old_text.len();
        let mut new_suffix = new_text.len();
        while old_suffix > prefix && new_suffix > prefix {
            let Some(old_char) = old_text[..old_suffix].chars().next_back() else {
                break;
            };
            let Some(new_char) = new_text[..new_suffix].chars().next_back() else {
                break;
            };
            if old_char != new_char {
                break;
            }
            old_suffix -= old_char.len_utf8();
            new_suffix -= new_char.len_utf8();
        }

        Some(Self {
            old_changed: prefix..old_suffix,
            new_changed: prefix..new_suffix,
        })
    }

    fn apply_to_range(&self, range: &mut Range<usize>, inserted_text: &str) {
        let old_len = self.old_changed.end.saturating_sub(self.old_changed.start);
        let new_len = self.new_changed.end.saturating_sub(self.new_changed.start);
        let delta = isize::try_from(new_len).unwrap_or(isize::MAX)
            - isize::try_from(old_len).unwrap_or(isize::MAX);
        let insertion = self.old_changed.is_empty();

        if insertion && self.old_changed.start == range.end {
            if inserted_text.starts_with('#') {
                range.end = shift_offset(range.end, delta);
            } else if !inserted_text
                .chars()
                .next()
                .is_some_and(char::is_whitespace)
            {
                range.end = range.start;
            }
            return;
        }

        if self.old_changed.end <= range.start {
            range.start = shift_offset(range.start, delta);
            range.end = shift_offset(range.end, delta);
            return;
        }

        if self.old_changed.start >= range.end
            && !(insertion && self.old_changed.start == range.end)
        {
            return;
        }

        if self.old_changed.start <= range.start {
            range.start = self.new_changed.start;
        }
        range.end = shift_offset(range.end, delta).max(range.start);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PasteEditDirection {
    Backward,
    Forward,
}

impl PasteEditDirection {
    const fn touches(self, cursor: usize, range: &Range<usize>) -> bool {
        match self {
            Self::Backward => range.start < cursor && cursor <= range.end,
            Self::Forward => range.start <= cursor && cursor < range.end,
        }
    }
}

fn pending_paste_matches(text: &str, pending_pastes: &[PendingPaste]) -> Vec<PendingPasteMatch> {
    if pending_pastes.is_empty() {
        return Vec::new();
    }

    let mut placeholders = pending_pastes
        .iter()
        .enumerate()
        .map(|(index, paste)| (index, paste.placeholder.as_str()))
        .collect::<Vec<_>>();
    placeholders.sort_unstable_by_key(|(_, placeholder)| std::cmp::Reverse(placeholder.len()));

    let mut found = Vec::new();
    let mut cursor = 0usize;
    while cursor < text.len() {
        if let Some((paste_index, placeholder)) = placeholders
            .iter()
            .find(|(_, placeholder)| text[cursor..].starts_with(*placeholder))
        {
            let end = cursor + placeholder.len();
            found.push(PendingPasteMatch {
                paste_index: *paste_index,
                range: cursor..end,
            });
            cursor = end;
        } else if let Some(character) = text[cursor..].chars().next() {
            cursor += character.len_utf8();
        } else {
            break;
        }
    }

    found
}

impl Default for PromptEditor {
    fn default() -> Self {
        Self::new()
    }
}

fn configured_textarea(lines: Vec<String>, mask: Option<char>) -> TextArea<'static> {
    let mut textarea = TextArea::new(lines);
    textarea.set_wrap_mode(WrapMode::WordOrGlyph);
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

fn visual_line_count(line: &str, width: usize) -> usize {
    if line.is_empty() || usize::from(line.cell_width()) <= width {
        return 1;
    }

    textwrap::wrap(line, Options::new(width)).len().max(1)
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

fn active_reference_token(text: &str, cursor: usize) -> Option<ReferenceToken> {
    if cursor > text.len() || !text.is_char_boundary(cursor) {
        return None;
    }
    let mut active = None;
    for (index, character) in text.char_indices() {
        if index > cursor {
            break;
        }
        if character == '@'
            && is_reference_token_start(text, index)
            && let Some(token) = reference_token_at(text, index, cursor)
            && token.start <= cursor
            && cursor <= token.end
        {
            active = Some(token);
        }
    }
    active
}

fn is_reference_token_start(text: &str, index: usize) -> bool {
    index == 0
        || text[..index]
            .chars()
            .next_back()
            .is_some_and(char::is_whitespace)
}

fn reference_token_at(text: &str, start: usize, cursor: usize) -> Option<ReferenceToken> {
    let after_at = start + '@'.len_utf8();
    if text[after_at..].starts_with('"') {
        return quoted_reference_token_at(text, start, cursor);
    }

    let token_end = text[after_at..]
        .char_indices()
        .find_map(|(index, character)| character.is_whitespace().then_some(after_at + index))
        .unwrap_or(text.len());
    if cursor > token_end {
        return None;
    }
    Some(ReferenceToken::new(
        start,
        token_end,
        text[after_at..token_end].to_string(),
    ))
}

fn quoted_reference_token_at(text: &str, start: usize, cursor: usize) -> Option<ReferenceToken> {
    let path_start = start + "@\"".len();
    let closing_quote = text[path_start..]
        .char_indices()
        .find_map(|(index, character)| (character == '"').then_some(path_start + index));
    let Some(closing_quote) = closing_quote else {
        if cursor < path_start {
            return None;
        }
        return Some(ReferenceToken::quoted(
            start,
            cursor,
            text[path_start..cursor].to_string(),
        ));
    };

    let suffix_end = reference_suffix_end(text, closing_quote + '"'.len_utf8());
    if cursor > suffix_end {
        return None;
    }

    let mut raw_query = text[path_start..closing_quote].to_string();
    raw_query.push_str(&text[closing_quote + '"'.len_utf8()..suffix_end]);
    Some(ReferenceToken::quoted(start, suffix_end, raw_query))
}

fn reference_suffix_end(text: &str, offset: usize) -> usize {
    if !text[offset..].starts_with('#') {
        return offset;
    }
    text[offset..]
        .char_indices()
        .skip(1)
        .find_map(|(index, character)| character.is_whitespace().then_some(offset + index))
        .unwrap_or(text.len())
}

fn references_for_submission(text: &str, references: &[PromptReference]) -> Vec<RunReference> {
    let mut references = references.iter().collect::<Vec<_>>();
    references.sort_unstable_by_key(|reference| reference.range.start);
    references
        .into_iter()
        .filter_map(|reference| reference.to_run_reference(text))
        .collect()
}

fn parse_visible_reference(token: &str) -> Option<(String, Option<LineRange>)> {
    let raw = token.strip_prefix('@')?;
    if let Some(quoted) = raw.strip_prefix('"') {
        let quote = quoted.find('"')?;
        let path = quoted[..quote].to_string();
        let suffix = &quoted[quote + '"'.len_utf8()..];
        if suffix.is_empty() {
            return Some((path, None));
        }
        let suffix = suffix.strip_prefix('#')?;
        return Some((path, suffix.parse().ok()));
    }

    let (path, line_range) = raw_query_path_and_range(raw);
    Some((path.to_string(), line_range))
}

fn raw_query_path_and_range(raw_query: &str) -> (&str, Option<LineRange>) {
    let Some((path, suffix)) = raw_query.split_once('#') else {
        return (raw_query, None);
    };
    (path, suffix.parse().ok())
}

fn visible_path_for_reference(path: &std::path::Path, kind: RunReferenceKind) -> String {
    let mut visible_path = path.to_string_lossy().into_owned();
    if matches!(kind, RunReferenceKind::Directory) && !visible_path.ends_with('/') {
        visible_path.push('/');
    }
    visible_path
}

fn reference_text_for_path(visible_path: &str, quoted: bool, suffix: &str) -> String {
    let suffix = if suffix.is_empty() {
        String::new()
    } else {
        format!("#{suffix}")
    };
    if (quoted || visible_path.chars().any(char::is_whitespace)) && !visible_path.contains('"') {
        format!("@\"{visible_path}\"{suffix}")
    } else {
        format!("@{visible_path}{suffix}")
    }
}

fn shift_offset(offset: usize, delta: isize) -> usize {
    if delta >= 0 {
        offset.saturating_add(delta.unsigned_abs())
    } else {
        offset.saturating_sub(delta.unsigned_abs())
    }
}

fn byte_offset_for_cursor(lines: &[String], row: usize, col: usize) -> Option<usize> {
    let mut offset = 0usize;
    for (line_index, line) in lines.iter().enumerate() {
        if line_index == row {
            return line_byte_for_char(line, col).map(|line_offset| offset + line_offset);
        }
        offset = offset.saturating_add(line.len()).saturating_add(1);
    }
    None
}

fn cursor_for_byte_offset(lines: &[String], offset: usize) -> Option<(usize, usize)> {
    let mut remaining = offset;
    for (row, line) in lines.iter().enumerate() {
        if remaining <= line.len() {
            return Some((row, line[..remaining].chars().count()));
        }
        remaining = remaining.checked_sub(line.len().saturating_add(1))?;
    }
    None
}

fn line_byte_for_char(line: &str, col: usize) -> Option<usize> {
    if col == line.chars().count() {
        return Some(line.len());
    }
    line.char_indices().nth(col).map(|(index, _)| index)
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
    use std::path::Path;

    use super::*;

    fn large_paste(character: char) -> String {
        character
            .to_string()
            .repeat(LARGE_PASTE_CHAR_THRESHOLD + 10)
    }

    fn move_cursor_to_byte_offset(prompt: &mut PromptEditor, offset: usize) {
        let (row, col) = cursor_for_byte_offset(prompt.textarea.lines(), offset)
            .expect("test cursor offset should be valid");
        prompt.textarea.move_cursor(CursorMove::Jump(
            u16::try_from(row).expect("test row should fit u16"),
            u16::try_from(col).expect("test column should fit u16"),
        ));
    }

    #[test]
    fn submit_trims_and_records_history() {
        let mut prompt = PromptEditor::new();
        prompt.insert_str("  hello agent  ");

        let submitted = prompt.submit();

        assert_eq!(
            submitted.as_ref().map(SubmittedPrompt::text),
            Some("hello agent")
        );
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

        assert_eq!(
            submitted.as_ref().map(SubmittedPrompt::text),
            Some("first\nsecond")
        );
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
        let large = large_paste('x');
        let placeholder = format!("[Pasted Content {} chars]", large.chars().count());

        prompt.insert_paste(&large);

        assert_eq!(prompt.text(), placeholder);
        let submitted = prompt.submit();
        assert_eq!(
            submitted.as_ref().map(SubmittedPrompt::text),
            Some(large.as_str())
        );
    }

    #[test]
    fn duplicate_large_paste_placeholders_get_suffixes() {
        let mut prompt = PromptEditor::new();
        let large = large_paste('x');
        let base = format!("[Pasted Content {} chars]", large.chars().count());

        prompt.insert_paste(&large);
        prompt.insert_str(" ");
        prompt.insert_paste(&large);

        assert_eq!(prompt.text(), format!("{base} {base} #2"));
        let submitted = prompt.submit();
        let expected = format!("{large} {large}");
        assert_eq!(
            submitted.as_ref().map(SubmittedPrompt::text),
            Some(expected.as_str())
        );
    }

    #[test]
    fn backspace_at_end_of_large_paste_placeholder_deletes_whole_placeholder() {
        let mut prompt = PromptEditor::new();
        let large = large_paste('x');

        prompt.insert_paste(&large);
        prompt.apply_edit(TextEdit::backspace());

        assert_eq!(prompt.text(), "");
        assert!(prompt.pending_pastes.is_empty());
        assert!(prompt.submit().is_none());
    }

    #[test]
    fn backspace_inside_large_paste_placeholder_deletes_whole_placeholder() {
        let mut prompt = PromptEditor::new();
        let large = large_paste('x');

        prompt.insert_paste(&large);
        let cursor = prompt
            .text()
            .find("Content")
            .expect("placeholder should contain Content");
        move_cursor_to_byte_offset(&mut prompt, cursor);
        prompt.apply_edit(TextEdit::backspace());

        assert_eq!(prompt.text(), "");
        assert!(prompt.pending_pastes.is_empty());
    }

    #[test]
    fn delete_at_start_of_large_paste_placeholder_deletes_whole_placeholder() {
        let mut prompt = PromptEditor::new();
        let large = large_paste('x');

        prompt.insert_paste(&large);
        move_cursor_to_byte_offset(&mut prompt, 0);
        prompt.apply_edit(TextEdit::delete());

        assert_eq!(prompt.text(), "");
        assert!(prompt.pending_pastes.is_empty());
    }

    #[test]
    fn deleting_duplicate_large_paste_placeholder_keeps_other_payload() {
        let mut prompt = PromptEditor::new();
        let first = large_paste('x');
        let second = large_paste('y');
        let base = format!("[Pasted Content {} chars]", first.chars().count());

        prompt.insert_paste(&first);
        prompt.insert_str(" ");
        prompt.insert_paste(&second);
        move_cursor_to_byte_offset(&mut prompt, base.len());
        prompt.apply_edit(TextEdit::backspace());

        assert_eq!(prompt.text(), format!(" {base} #2"));
        assert_eq!(prompt.pending_pastes.len(), 1);
        let submitted = prompt.submit().expect("second placeholder should remain");
        assert_eq!(submitted.text(), second);
    }

    #[test]
    fn backspace_after_multibyte_text_before_placeholder_does_not_panic() {
        let mut prompt = PromptEditor::new();
        let large = large_paste('x');

        prompt.insert_str("é ");
        prompt.insert_paste(&large);
        prompt.apply_edit(TextEdit::backspace());

        assert_eq!(prompt.text(), "é ");
        assert!(prompt.pending_pastes.is_empty());
    }

    #[test]
    fn character_edit_inside_large_paste_placeholder_drops_pending_payload() {
        let mut prompt = PromptEditor::new();
        let large = large_paste('x');

        prompt.insert_paste(&large);
        move_cursor_to_byte_offset(&mut prompt, 1);
        prompt.apply_edit(TextEdit::plain_char('x'));

        assert!(prompt.pending_pastes.is_empty());
        let submitted = prompt.submit().expect("edited placeholder text remains");
        assert_ne!(submitted.text(), large);
        assert!(submitted.text().contains("[xPasted Content"));
    }

    #[test]
    fn clear_resets_large_paste_placeholders() {
        let mut prompt = PromptEditor::new();
        let large = large_paste('x');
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
    fn visual_line_count_tracks_wrapped_rows() {
        let prompt = PromptEditor::with_text("hello world");

        assert_eq!(prompt.visual_line_count(80), 1);
        assert_eq!(prompt.visual_line_count(5), 2);
    }

    #[test]
    fn active_reference_token_tracks_current_at_word() {
        let mut prompt = PromptEditor::new();
        prompt.insert_str("read @src/main.rs#2-8");

        let token = prompt
            .active_reference_token()
            .expect("reference token should be active");

        assert_eq!(token.raw_query, "src/main.rs#2-8");
        assert_eq!(token.search_query, "src/main.rs");
    }

    #[test]
    fn selected_reference_submits_typed_metadata() {
        let mut prompt = PromptEditor::new();
        prompt.insert_str("read @sam#2-3");
        let token = prompt
            .active_reference_token()
            .expect("reference token should be active");
        prompt.insert_reference(
            &token,
            PathBuf::from("sample.txt"),
            RunReferenceKind::File,
            "2-3",
        );

        let submitted = prompt.submit().expect("submitted prompt");
        let input = submitted.into_agent_input();

        assert_eq!(input.visible_text(), "read @sample.txt#2-3");
        assert_eq!(input.references().len(), 1);
        assert_eq!(input.references()[0].path(), Path::new("sample.txt"));
        assert_eq!(
            input.references()[0].line_range(),
            Some(LineRange::new(2, 3))
        );
    }

    #[test]
    fn raw_reference_text_does_not_submit_metadata() {
        let mut prompt = PromptEditor::new();
        prompt.insert_str("read @sample.txt");

        let submitted = prompt.submit().expect("submitted prompt");
        let input = submitted.into_agent_input();

        assert_eq!(input.visible_text(), "read @sample.txt");
        assert!(input.references().is_empty());
    }

    #[test]
    fn selected_reference_survives_trailing_space() {
        let mut prompt = PromptEditor::new();
        prompt.insert_str("read @sam");
        let token = prompt
            .active_reference_token()
            .expect("reference token should be active");
        prompt.insert_reference(
            &token,
            PathBuf::from("sample.txt"),
            RunReferenceKind::File,
            "",
        );
        prompt.insert_str(" please");

        let submitted = prompt.submit().expect("submitted prompt");
        let input = submitted.into_agent_input();

        assert_eq!(input.visible_text(), "read @sample.txt please");
        assert_eq!(input.references().len(), 1);
        assert_eq!(input.references()[0].path(), Path::new("sample.txt"));
    }

    #[test]
    fn selected_reference_survives_text_inserted_before_it() {
        let mut prompt = PromptEditor::new();
        prompt.insert_str("read @sam");
        let token = prompt
            .active_reference_token()
            .expect("reference token should be active");
        prompt.insert_reference(
            &token,
            PathBuf::from("sample.txt"),
            RunReferenceKind::File,
            "",
        );
        move_cursor_to_byte_offset(&mut prompt, "read ".len());
        prompt.insert_str("please ");

        let submitted = prompt.submit().expect("submitted prompt");
        let input = submitted.into_agent_input();

        assert_eq!(input.visible_text(), "read please @sample.txt");
        assert_eq!(input.references().len(), 1);
        assert_eq!(input.references()[0].path(), Path::new("sample.txt"));
    }

    #[test]
    fn selected_reference_survives_large_paste_inserted_before_it() {
        let mut prompt = PromptEditor::new();
        prompt.insert_str("@sam");
        let token = prompt
            .active_reference_token()
            .expect("reference token should be active");
        prompt.insert_reference(
            &token,
            PathBuf::from("sample.txt"),
            RunReferenceKind::File,
            "",
        );
        move_cursor_to_byte_offset(&mut prompt, 0);
        let large = large_paste('x');
        prompt.insert_paste(&large);
        prompt.insert_str(" ");

        let submitted = prompt.submit().expect("submitted prompt");
        let input = submitted.into_agent_input();

        assert_eq!(input.visible_text(), format!("{large} @sample.txt"));
        assert_eq!(input.references().len(), 1);
        assert_eq!(input.references()[0].path(), Path::new("sample.txt"));
    }

    #[test]
    fn editing_selected_reference_path_drops_metadata() {
        let mut prompt = PromptEditor::new();
        prompt.insert_str("read @sam");
        let token = prompt
            .active_reference_token()
            .expect("reference token should be active");
        prompt.insert_reference(
            &token,
            PathBuf::from("sample.txt"),
            RunReferenceKind::File,
            "",
        );
        prompt.apply_edit(TextEdit::plain_char('x'));

        let submitted = prompt.submit().expect("submitted prompt");
        let input = submitted.into_agent_input();

        assert_eq!(input.visible_text(), "read @sample.txtx");
        assert!(input.references().is_empty());
    }

    #[test]
    fn editing_selected_reference_line_range_updates_metadata() {
        let mut prompt = PromptEditor::new();
        prompt.insert_str("read @sam");
        let token = prompt
            .active_reference_token()
            .expect("reference token should be active");
        prompt.insert_reference(
            &token,
            PathBuf::from("sample.txt"),
            RunReferenceKind::File,
            "",
        );
        prompt.insert_str("#4-9");

        let submitted = prompt.submit().expect("submitted prompt");
        let input = submitted.into_agent_input();

        assert_eq!(input.visible_text(), "read @sample.txt#4-9");
        assert_eq!(
            input.references()[0].line_range(),
            Some(LineRange::new(4, 9))
        );
    }

    #[test]
    fn quoted_reference_with_spaces_submits_metadata() {
        let mut prompt = PromptEditor::new();
        prompt.insert_str("read @\"my file");
        let token = prompt
            .active_reference_token()
            .expect("quoted reference token should be active");
        prompt.insert_reference(
            &token,
            PathBuf::from("my folder/file.txt"),
            RunReferenceKind::File,
            "",
        );

        let submitted = prompt.submit().expect("submitted prompt");
        let input = submitted.into_agent_input();

        assert_eq!(input.visible_text(), "read @\"my folder/file.txt\"");
        assert_eq!(input.references().len(), 1);
        assert_eq!(
            input.references()[0].path(),
            Path::new("my folder/file.txt")
        );
    }

    #[test]
    fn selected_directory_inserts_trailing_slash_reference() {
        let mut prompt = PromptEditor::new();
        prompt.insert_str("read @doc");
        let token = prompt
            .active_reference_token()
            .expect("reference token should be active");
        prompt.insert_reference(
            &token,
            PathBuf::from("docs"),
            RunReferenceKind::Directory,
            "",
        );

        let submitted = prompt.submit().expect("submitted prompt");
        let input = submitted.into_agent_input();

        assert_eq!(input.visible_text(), "read @docs/");
        assert_eq!(input.references().len(), 1);
        assert_eq!(input.references()[0].kind(), RunReferenceKind::Directory);
        assert_eq!(input.references()[0].path(), Path::new("docs"));

        let mut prompt = PromptEditor::new();
        prompt.insert_str("@doc");
        let token = prompt
            .active_reference_token()
            .expect("reference token should be active");
        prompt.insert_reference(
            &token,
            PathBuf::from("docs"),
            RunReferenceKind::Directory,
            "",
        );
        let token = prompt
            .active_reference_token()
            .expect("directory token should stay active");
        assert_eq!(token.search_query, "docs/");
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
