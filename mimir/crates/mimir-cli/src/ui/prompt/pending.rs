use ratatui::{
    buffer::Buffer,
    layout::Rect,
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::{
    state::PendingInput,
    ui::{
        text::wrap::{WrapOptions, adaptive_wrap_line},
        theme,
    },
};

const MESSAGE_PREVIEW_ROWS: usize = 3;

/// Measurement and rendering share the same bounded, width-aware preview.
pub(in crate::ui) fn pending_input_lines(
    inputs: &[PendingInput],
    width: u16,
) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    if width == 0 {
        return lines;
    }
    for steering in [true, false] {
        let group = inputs
            .iter()
            .filter(|input| {
                (input.intent() == mimir_types::PromptIntent::RealtimeFollowUp) == steering
            })
            .collect::<Vec<_>>();
        if group.is_empty() {
            continue;
        }
        let (title, hint) = if steering {
            (
                "Messages to be submitted after next tool call",
                "Esc to interrupt and send now",
            )
        } else {
            (
                "Queued follow-up inputs",
                "Shift+Left or Alt+Up to edit last",
            )
        };
        for header in [title, hint] {
            lines.extend(adaptive_wrap_line(
                &Line::styled(header, theme::muted_style()),
                &WrapOptions::new(usize::from(width)).greedy(),
            ));
        }
        for input in group {
            let text = crate::ui::text::terminal_text(input.text());
            let mut message = text
                .lines()
                .enumerate()
                .flat_map(|(index, text)| {
                    adaptive_wrap_line(
                        &Line::styled(text.to_string(), theme::body_style()),
                        &WrapOptions::new(usize::from(width))
                            .initial_indent(if index == 0 { "• " } else { "  " })
                            .subsequent_indent("  ")
                            .greedy(),
                    )
                })
                .take(MESSAGE_PREVIEW_ROWS + 1)
                .collect::<Vec<_>>();
            if message.len() > MESSAGE_PREVIEW_ROWS {
                message.truncate(MESSAGE_PREVIEW_ROWS);
                message.push(Line::styled("  …", theme::muted_style()));
            }
            lines.extend(message);
        }
    }
    lines
}

pub(in crate::ui) fn render_pending_inputs(inputs: &[PendingInput], area: Rect, buf: &mut Buffer) {
    let mut lines = pending_input_lines(inputs, area.width);
    let height = usize::from(area.height);
    if height == 0 {
        return;
    }
    if lines.len() > height {
        let hidden = lines.len() - height + 1;
        lines.truncate(height - 1);
        lines.push(Line::from(Span::styled(
            format!("… {hidden} more pending rows"),
            theme::muted_style(),
        )));
    }
    Paragraph::new(lines).render(area, buf);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pending_preview_lists_every_message_and_truthful_steering_action() {
        let mut state = crate::state::AppState::new();
        state.push_pending_input("first", "first steering message");
        state.push_pending_input("second", "second steering message");
        let area = Rect::new(0, 0, 80, 8);
        let mut buffer = Buffer::empty(area);
        render_pending_inputs(state.transcript.pending_inputs(), area, &mut buffer);
        let text = buffer
            .content
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect::<String>();
        assert!(text.contains("first steering message"), "{text}");
        assert!(text.contains("second steering message"), "{text}");
        assert!(text.contains("Esc"), "{text}");
        assert!(!text.contains("queued"), "{text}");
    }

    #[test]
    fn queues_have_separate_hints_and_message_previews_wrap_with_bounds() {
        let mut state = crate::state::AppState::new();
        state.transcript.replace_pending_inputs(vec![
            (
                "steer".into(),
                "steer this".into(),
                mimir_types::PromptIntent::RealtimeFollowUp,
            ),
            (
                "queue".into(),
                "queue this".into(),
                mimir_types::PromptIntent::Fresh,
            ),
            (
                "long".into(),
                "界 café long message\n".repeat(100).into(),
                mimir_types::PromptIntent::Fresh,
            ),
        ]);
        let lines = pending_input_lines(state.transcript.pending_inputs(), 40);
        assert!(lines.iter().all(|line| line.width() <= 40));
        let text = lines
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains("steer this"));
        assert!(text.contains("Queued follow-up inputs"));
        assert!(text.contains("Shift+Left"));
        assert!(text.contains("queue this"));
        assert_eq!(text.matches("界 café").count(), MESSAGE_PREVIEW_ROWS);
        assert!(text.contains('…'));
    }

    #[test]
    fn a_small_terminal_reports_preview_overflow() {
        let mut state = crate::state::AppState::new();
        state.push_pending_input("first", "first steering message");
        state.push_pending_input("second", "second steering message");
        let area = Rect::new(0, 0, 40, 3);
        let mut buffer = Buffer::empty(area);
        render_pending_inputs(state.transcript.pending_inputs(), area, &mut buffer);
        assert!(
            buffer
                .content
                .iter()
                .map(ratatui::buffer::Cell::symbol)
                .collect::<String>()
                .contains("more pending rows")
        );
    }
}
