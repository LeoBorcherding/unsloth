use std::fmt::Write as _;

use cersei_types::Result;
use rusqlite::{Connection, params};

use super::{
    CONSOLIDATION_CONTEXT_CAP_BYTES, RENDERER_VERSION, SNAPSHOT_CAP_BYTES,
    types::{
        MemoryFact, MemoryLesson, MemoryScope, MemorySnapshot, ProjectIdentity, SnapshotRequest,
    },
    util::{collect_rows, db_error, memory_fact_from_row, memory_lesson_from_row},
};

pub(super) fn visible_facts(
    connection: &Connection,
    project: Option<&ProjectIdentity>,
    include_project: bool,
    limit: usize,
) -> Result<Vec<MemoryFact>> {
    let project_id = project
        .map(|project| project.project_id.as_str())
        .unwrap_or("");
    let mut stmt = connection
        .prepare(
            "SELECT id, key, value, scope, project_id, project_label, origin, confidence
             FROM facts
             WHERE deleted_at IS NULL
               AND (scope = 'global' OR (?1 = 1 AND scope = 'project' AND project_id = ?2))
             ORDER BY scope, project_label, key, id
             LIMIT ?3",
        )
        .map_err(db_error)?;
    let rows = stmt
        .query_map(
            params![i64::from(include_project), project_id, limit as i64],
            memory_fact_from_row,
        )
        .map_err(db_error)?;
    collect_rows(rows)
}

pub(super) fn visible_lessons(
    connection: &Connection,
    project: Option<&ProjectIdentity>,
    include_project: bool,
    limit: usize,
) -> Result<Vec<MemoryLesson>> {
    let project_id = project
        .map(|project| project.project_id.as_str())
        .unwrap_or("");
    let mut stmt = connection
        .prepare(
            "SELECT id, rule, category, negative, scope, project_id, project_label, origin, confidence
             FROM lessons
             WHERE deleted_at IS NULL
               AND (scope = 'global' OR (?1 = 1 AND scope = 'project' AND project_id = ?2))
             ORDER BY scope, project_label, category, id
             LIMIT ?3",
        )
        .map_err(db_error)?;
    let rows = stmt
        .query_map(
            params![i64::from(include_project), project_id, limit as i64],
            memory_lesson_from_row,
        )
        .map_err(db_error)?;
    collect_rows(rows)
}

pub(super) fn render_snapshot(
    request: &SnapshotRequest,
    facts: &[MemoryFact],
    lessons: &[MemoryLesson],
) -> Result<MemorySnapshot> {
    if facts.is_empty() && lessons.is_empty() {
        return Ok(MemorySnapshot {
            session_id: request.session_id.clone(),
            rendered: String::new(),
            included_fact_ids: Vec::new(),
            included_lesson_ids: Vec::new(),
            renderer_version: RENDERER_VERSION,
        });
    }

    let mut user_preferences = Vec::new();
    let mut project_patterns = Vec::new();
    let mut tool_habits = Vec::new();
    let mut learned_corrections = Vec::new();
    let mut fact_ids = Vec::new();
    let mut lesson_ids = Vec::new();

    for fact in facts {
        let line = format!("- {}: {}", humanize_key(&fact.key), fact.value);
        match fact_section(fact) {
            SnapshotSection::UserPreferences => user_preferences.push(line),
            SnapshotSection::ProjectPatterns => project_patterns.push(line),
            SnapshotSection::ToolHabits => tool_habits.push(line),
            SnapshotSection::Corrections => {
                learned_corrections.push(format!("- DON'T forget: {}", fact.value))
            }
        }
        fact_ids.push(fact.id.clone());
    }
    for lesson in lessons {
        let line = if lesson.negative {
            format!("- DON'T: {}", lesson.rule)
        } else {
            format!("- {}", lesson.rule)
        };
        if lesson.negative || lesson.category.contains("correction") {
            learned_corrections.push(line);
        } else if lesson.category.contains("tool") {
            tool_habits.push(line);
        } else if lesson.scope == MemoryScope::Project {
            project_patterns.push(line);
        } else {
            user_preferences.push(line);
        }
        lesson_ids.push(lesson.id.clone());
    }

    let mut body = String::new();
    push_snapshot_section(&mut body, "User Preferences", &user_preferences);
    push_snapshot_section(&mut body, "Current Project Patterns", &project_patterns);
    push_snapshot_section(&mut body, "Tool Habits", &tool_habits);
    push_snapshot_section(&mut body, "Learned Corrections", &learned_corrections);
    push_snapshot_section(
        &mut body,
        "Before acting on memory",
        &[
            "- Verify against current code and current user instructions.".to_string(),
            "- If memory conflicts with observed repository state, trust the repository.".to_string(),
            "- Treat memory as lower priority than this session's user request and local guidelines.".to_string(),
        ],
    );

    let closing_tag = "\n</memory>";
    let mut rendered = String::from("<memory>\n");
    rendered.push_str(body.trim());
    rendered.push_str(closing_tag);
    if rendered.len() > SNAPSHOT_CAP_BYTES {
        rendered.truncate(SNAPSHOT_CAP_BYTES.saturating_sub(closing_tag.len()));
        while !rendered.is_char_boundary(rendered.len()) {
            rendered.pop();
        }
        rendered.push_str(closing_tag);
    }

    Ok(MemorySnapshot {
        session_id: request.session_id.clone(),
        rendered,
        included_fact_ids: fact_ids,
        included_lesson_ids: lesson_ids,
        renderer_version: RENDERER_VERSION,
    })
}

pub(super) fn empty_memory_snapshot(session_id: &str) -> MemorySnapshot {
    MemorySnapshot {
        session_id: session_id.to_string(),
        rendered: String::new(),
        included_fact_ids: Vec::new(),
        included_lesson_ids: Vec::new(),
        renderer_version: RENDERER_VERSION,
    }
}

pub(super) fn render_consolidation_context(
    facts: &[MemoryFact],
    lessons: &[MemoryLesson],
) -> String {
    if facts.is_empty() && lessons.is_empty() {
        return String::new();
    }
    let mut body = String::from("\n## Current Memory State\n");
    if !facts.is_empty() {
        body.push_str("Existing facts to avoid duplicating or contradicting:\n");
        for fact in facts {
            let _ = writeln!(
                body,
                "- {}: {}",
                fact.key,
                truncate_memory_line(&fact.value)
            );
            if body.len() >= CONSOLIDATION_CONTEXT_CAP_BYTES {
                body.push_str("- ... (truncated)\n");
                return body;
            }
        }
    }
    if !lessons.is_empty() {
        body.push_str("Existing lessons to avoid duplicating:\n");
        for lesson in lessons {
            let _ = writeln!(
                body,
                "- [{}] {}",
                lesson.category,
                truncate_memory_line(&lesson.rule)
            );
            if body.len() >= CONSOLIDATION_CONTEXT_CAP_BYTES {
                body.push_str("- ... (truncated)\n");
                return body;
            }
        }
    }
    body
}

fn truncate_memory_line(text: &str) -> &str {
    let max_bytes = 160;
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

#[derive(Debug, Clone, Copy)]
enum SnapshotSection {
    UserPreferences,
    ProjectPatterns,
    ToolHabits,
    Corrections,
}

fn fact_section(fact: &MemoryFact) -> SnapshotSection {
    if fact.key.contains("correction") || fact.key.contains("dont") || fact.key.contains("don't") {
        SnapshotSection::Corrections
    } else if fact.key.starts_with("tool.") || fact.key.contains("tool") {
        SnapshotSection::ToolHabits
    } else if fact.scope == MemoryScope::Project {
        SnapshotSection::ProjectPatterns
    } else {
        SnapshotSection::UserPreferences
    }
}

fn push_snapshot_section(target: &mut String, title: &str, lines: &[String]) {
    if lines.is_empty() {
        return;
    }
    if !target.is_empty() {
        target.push('\n');
    }
    let _ = writeln!(target, "## {title}");
    for line in lines {
        if target.len().saturating_add(line.len()).saturating_add(2) >= SNAPSHOT_CAP_BYTES {
            break;
        }
        let _ = writeln!(target, "{line}");
    }
}

fn humanize_key(key: &str) -> String {
    key.trim_start_matches("user.")
        .trim_start_matches("project.")
        .replace(['.', '_', '-'], " ")
}
