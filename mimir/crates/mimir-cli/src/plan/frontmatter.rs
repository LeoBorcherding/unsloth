use super::document::PlanStatus;
use super::markdown::DEFAULT_PLAN_BODY;

pub(super) fn normalize_markdown(session_id: &str, status: PlanStatus, markdown: &str) -> String {
    let body = strip_frontmatter(markdown)
        .trim_start()
        .trim_end()
        .to_string();
    let body = if body.is_empty() {
        DEFAULT_PLAN_BODY.trim_end().to_string()
    } else {
        body
    };
    format!(
        "---\nsessionId: {session_id}\nstatus: {}\n---\n\n{body}\n",
        status.as_str()
    )
}

pub(crate) fn slug_for_prompt(prompt: &str) -> String {
    let mut slug = String::new();
    let mut last_was_dash = false;

    for ch in prompt.chars().flat_map(char::to_lowercase) {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch);
            last_was_dash = false;
        } else if !last_was_dash && !slug.is_empty() {
            slug.push('-');
            last_was_dash = true;
        }

        if slug.len() >= 64 {
            break;
        }
    }

    let slug = slug.trim_matches('-');
    if slug.is_empty() {
        "plan".to_string()
    } else {
        slug.to_string()
    }
}

pub(super) fn submitted_plan_slug(session_id: &str, plan_slug: &str) -> String {
    format!("{}-{plan_slug}", slug_for_prompt(session_id))
}

pub(super) fn strip_frontmatter(markdown: &str) -> &str {
    let Some(rest) = markdown.strip_prefix("---\n") else {
        return markdown;
    };
    let Some(end) = rest.find("\n---") else {
        return markdown;
    };
    let after_marker = &rest[end + "\n---".len()..];
    after_marker.strip_prefix('\n').unwrap_or(after_marker)
}

pub(super) fn frontmatter_session_id(markdown: &str) -> Option<String> {
    frontmatter_value(markdown, "sessionId")
}

pub(super) fn frontmatter_status(markdown: &str) -> Option<PlanStatus> {
    frontmatter_value(markdown, "status").and_then(|status| PlanStatus::parse(&status))
}

fn frontmatter_value(markdown: &str, key: &str) -> Option<String> {
    let rest = markdown.strip_prefix("---\n")?;
    let end = rest.find("\n---")?;
    let frontmatter = &rest[..end];
    let prefix = format!("{key}:");
    frontmatter.lines().find_map(|line| {
        line.strip_prefix(&prefix)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(ToString::to_string)
    })
}
