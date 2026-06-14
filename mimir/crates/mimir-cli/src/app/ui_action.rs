use crate::state::prompt::{TextEdit, TextEditKey, TextEditModifiers};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UiSurface {
    Overlay,
    PlanReview,
    PlanView { allow_actions: bool },
    TranscriptExpansion,
    Prompt,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UiAction {
    Activate,
    Back,
    BackTab,
    ClearInput,
    EditText(TextEdit),
    EnterBashMode,
    End,
    Home,
    Ignore,
    InsertNewline,
    Interrupt,
    MoveLeft,
    MoveRight,
    Next,
    OpenCommandMenu,
    OpenLatestTranscript,
    OpenPlanPath,
    PageDown,
    PageUp,
    Previous,
    SavePlan,
    ShowFullTranscript,
    Submit,
    TogglePlanView,
}

impl UiAction {
    pub(crate) fn from_key(surface: UiSurface, key_event: KeyEvent) -> Self {
        if key_event.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key_event.code, KeyCode::Char('p' | 'P'))
        {
            return Self::TogglePlanView;
        }

        match surface {
            UiSurface::Overlay => overlay_action(key_event),
            UiSurface::PlanReview => plan_review_action(key_event),
            UiSurface::PlanView { allow_actions } => plan_view_action(key_event, allow_actions),
            UiSurface::TranscriptExpansion => transcript_expansion_action(key_event),
            UiSurface::Prompt => prompt_action(key_event),
        }
    }
}

fn overlay_action(key_event: KeyEvent) -> UiAction {
    match key_event.code {
        KeyCode::Esc => UiAction::Back,
        KeyCode::Up => UiAction::Previous,
        KeyCode::Down | KeyCode::Tab => UiAction::Next,
        KeyCode::BackTab => UiAction::BackTab,
        KeyCode::Left => UiAction::MoveLeft,
        KeyCode::Right => UiAction::MoveRight,
        KeyCode::Enter => UiAction::Activate,
        _ => text_edit_action(key_event),
    }
}

fn plan_review_action(key_event: KeyEvent) -> UiAction {
    match key_event.code {
        KeyCode::Esc | KeyCode::Char('b' | 'B') => UiAction::Back,
        KeyCode::Up => UiAction::Previous,
        KeyCode::Down => UiAction::Next,
        KeyCode::Enter => UiAction::Activate,
        _ => UiAction::Ignore,
    }
}

fn plan_view_action(key_event: KeyEvent, allow_actions: bool) -> UiAction {
    match key_event.code {
        KeyCode::Esc | KeyCode::Char('b' | 'B') if allow_actions => UiAction::Back,
        KeyCode::Tab | KeyCode::Right => UiAction::MoveRight,
        KeyCode::Left => UiAction::MoveLeft,
        KeyCode::Up => UiAction::Previous,
        KeyCode::Down => UiAction::Next,
        KeyCode::PageUp => UiAction::PageUp,
        KeyCode::PageDown => UiAction::PageDown,
        KeyCode::Home => UiAction::Home,
        KeyCode::End => UiAction::End,
        KeyCode::Char('o' | 'O') if allow_actions => UiAction::OpenPlanPath,
        KeyCode::Char('s' | 'S') if allow_actions => UiAction::SavePlan,
        _ => UiAction::Ignore,
    }
}

fn transcript_expansion_action(key_event: KeyEvent) -> UiAction {
    match (key_event.modifiers, key_event.code) {
        (modifiers, KeyCode::Char('c' | 'C')) if modifiers.contains(KeyModifiers::CONTROL) => {
            UiAction::Interrupt
        }
        (modifiers, KeyCode::Char('n' | 'N')) if modifiers.contains(KeyModifiers::CONTROL) => {
            UiAction::ShowFullTranscript
        }
        (_, KeyCode::Esc) => UiAction::Back,
        (_, KeyCode::BackTab) => UiAction::BackTab,
        (_, KeyCode::Up) => UiAction::Previous,
        (_, KeyCode::Down) => UiAction::Next,
        (_, KeyCode::PageUp) => UiAction::PageUp,
        (_, KeyCode::PageDown) => UiAction::PageDown,
        (_, KeyCode::Home) => UiAction::Home,
        (_, KeyCode::End) => UiAction::End,
        _ => UiAction::Ignore,
    }
}

fn prompt_action(key_event: KeyEvent) -> UiAction {
    match (key_event.modifiers, key_event.code) {
        (_, KeyCode::Char('/')) => UiAction::OpenCommandMenu,
        (_, KeyCode::Char('!')) => UiAction::EnterBashMode,
        (KeyModifiers::CONTROL, KeyCode::Char('c')) => UiAction::Interrupt,
        (KeyModifiers::CONTROL, KeyCode::Char('u')) => UiAction::ClearInput,
        (modifiers, KeyCode::Char('t' | 'T')) if modifiers.contains(KeyModifiers::CONTROL) => {
            UiAction::OpenLatestTranscript
        }
        (modifiers, KeyCode::Enter)
            if modifiers.contains(KeyModifiers::ALT) || modifiers.contains(KeyModifiers::SHIFT) =>
        {
            UiAction::InsertNewline
        }
        (_, KeyCode::Enter) => UiAction::Submit,
        (_, KeyCode::BackTab) => UiAction::BackTab,
        (_, KeyCode::Esc) => UiAction::Back,
        (_, KeyCode::Up) => UiAction::Previous,
        (_, KeyCode::Down) => UiAction::Next,
        (_, KeyCode::PageUp) => UiAction::PageUp,
        (_, KeyCode::PageDown) => UiAction::PageDown,
        (_, KeyCode::Home) => UiAction::Home,
        (_, KeyCode::End) => UiAction::End,
        _ => text_edit_action(key_event),
    }
}

fn text_edit_action(key_event: KeyEvent) -> UiAction {
    UiAction::EditText(TextEdit::new(
        text_edit_key_from_code(key_event.code),
        text_edit_modifiers(key_event.modifiers),
    ))
}

const fn text_edit_modifiers(modifiers: KeyModifiers) -> TextEditModifiers {
    TextEditModifiers::new(
        modifiers.contains(KeyModifiers::CONTROL),
        modifiers.contains(KeyModifiers::ALT),
        modifiers.contains(KeyModifiers::SHIFT),
    )
}

const fn text_edit_key_from_code(code: KeyCode) -> TextEditKey {
    match code {
        KeyCode::Backspace => TextEditKey::Backspace,
        KeyCode::Enter => TextEditKey::Enter,
        KeyCode::Left => TextEditKey::Left,
        KeyCode::Right => TextEditKey::Right,
        KeyCode::Up => TextEditKey::Up,
        KeyCode::Down => TextEditKey::Down,
        KeyCode::Home => TextEditKey::Home,
        KeyCode::End => TextEditKey::End,
        KeyCode::PageUp => TextEditKey::PageUp,
        KeyCode::PageDown => TextEditKey::PageDown,
        KeyCode::Tab | KeyCode::BackTab => TextEditKey::Tab,
        KeyCode::Delete => TextEditKey::Delete,
        KeyCode::F(number) => TextEditKey::F(number),
        KeyCode::Char(character) => TextEditKey::Char(character),
        KeyCode::Null
        | KeyCode::Esc
        | KeyCode::Insert
        | KeyCode::CapsLock
        | KeyCode::ScrollLock
        | KeyCode::NumLock
        | KeyCode::PrintScreen
        | KeyCode::Pause
        | KeyCode::Menu
        | KeyCode::KeypadBegin
        | KeyCode::Media(_)
        | KeyCode::Modifier(_) => TextEditKey::Null,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn modified_key(code: KeyCode, modifiers: KeyModifiers) -> KeyEvent {
        KeyEvent::new(code, modifiers)
    }

    #[test]
    fn ctrl_p_is_global_plan_view_action() {
        let action = UiAction::from_key(
            UiSurface::Prompt,
            modified_key(KeyCode::Char('p'), KeyModifiers::CONTROL),
        );

        assert_eq!(action, UiAction::TogglePlanView);
    }

    #[test]
    fn plan_view_distinguishes_tab_navigation_from_scroll() {
        let surface = UiSurface::PlanView {
            allow_actions: true,
        };

        assert_eq!(
            UiAction::from_key(surface, key(KeyCode::Right)),
            UiAction::MoveRight
        );
        assert_eq!(
            UiAction::from_key(surface, key(KeyCode::Up)),
            UiAction::Previous
        );
    }

    #[test]
    fn transcript_expansion_keeps_interrupt_and_backtab_semantic() {
        assert_eq!(
            UiAction::from_key(
                UiSurface::TranscriptExpansion,
                modified_key(KeyCode::Char('c'), KeyModifiers::CONTROL),
            ),
            UiAction::Interrupt
        );
        assert_eq!(
            UiAction::from_key(UiSurface::TranscriptExpansion, key(KeyCode::BackTab)),
            UiAction::BackTab
        );
    }

    #[test]
    fn overlay_backspace_is_text_edit() {
        assert_eq!(
            UiAction::from_key(UiSurface::Overlay, key(KeyCode::Backspace)),
            UiAction::EditText(TextEdit::new(
                TextEditKey::Backspace,
                TextEditModifiers::new(false, false, false),
            ))
        );
    }

    #[test]
    fn overlay_space_stays_text_edit_for_filter_overlays() {
        assert_eq!(
            UiAction::from_key(UiSurface::Overlay, key(KeyCode::Char(' '))),
            UiAction::EditText(TextEdit::plain_char(' '))
        );
    }
}
