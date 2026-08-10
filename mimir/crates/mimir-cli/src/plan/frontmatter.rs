use super::markdown::DEFAULT_PLAN_BODY;

pub(super) fn normalize_markdown(session_id: &str, markdown: &str) -> String {
    let body = strip_frontmatter(markdown)
        .trim_start()
        .trim_end()
        .to_string();
    let body = if body.is_empty() {
        DEFAULT_PLAN_BODY.trim_end().to_string()
    } else {
        body
    };
    format!("---\nsessionId: {session_id}\n---\n\n{body}\n")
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
const PLAN_TIMESTAMP_FORMAT: &str = "%Y-%m-%dt%H-%M-%S";

pub(super) fn timestamped_plan_slug(timestamp: &str, plan_slug: &str) -> String {
    format!("{timestamp}-{plan_slug}")
}

pub(super) fn strip_timestamp_prefix(slug: &str) -> &str {
    let Some((timestamp, suffix)) = slug.split_at_checked(19) else {
        return slug;
    };
    let Some(plan_slug) = suffix.strip_prefix('-') else {
        return slug;
    };
    if chrono::NaiveDateTime::parse_from_str(timestamp, PLAN_TIMESTAMP_FORMAT).is_ok() {
        plan_slug
    } else {
        slug
    }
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
    let rest = markdown.strip_prefix("---\n")?;
    let end = rest.find("\n---")?;
    let mut lines = rest[..end].lines();
    let session_id = lines.next()?.strip_prefix("sessionId:")?.trim().to_string();
    if session_id.is_empty() || lines.next().is_some() {
        return None;
    }
    Some(session_id)
}
