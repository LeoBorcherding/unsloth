const TAB_REPLACEMENT: &str = "    ";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DiffLineKind {
    Header,
    Hunk,
    Insert,
    Delete,
    Context,
    Plain,
}

pub(super) fn normalize_tool_output_line(line: &str) -> String {
    line.replace('\t', TAB_REPLACEMENT)
}

pub(super) fn parse_numbered_line(line: &str) -> Option<(String, String)> {
    let bytes = line.as_bytes();
    let mut index = 0usize;
    while bytes.get(index).is_some_and(u8::is_ascii_whitespace) {
        if bytes[index] != b' ' {
            return None;
        }
        index = index.saturating_add(1);
    }

    let digit_start = index;
    while bytes.get(index).is_some_and(u8::is_ascii_digit) {
        index = index.saturating_add(1);
    }
    if index == digit_start {
        return None;
    }

    let separator_start = index;
    while bytes.get(index).is_some_and(|byte| *byte == b' ') {
        index = index.saturating_add(1);
    }
    if index.saturating_sub(separator_start) < 2 {
        return None;
    }

    Some((line[..index].to_string(), line[index..].to_string()))
}

pub(super) fn tool_body_continuation_indent(line: &str) -> usize {
    numbered_line_gutter_width(line).unwrap_or_else(|| leading_ascii_space_width(line))
}

pub(super) fn diff_continuation_indent(line: &str) -> usize {
    match classify_diff_line(line) {
        DiffLineKind::Insert | DiffLineKind::Delete | DiffLineKind::Context => 1,
        DiffLineKind::Header | DiffLineKind::Hunk | DiffLineKind::Plain => {
            leading_ascii_space_width(line)
        }
    }
}

pub(super) fn numbered_line_gutter_width(line: &str) -> Option<usize> {
    parse_numbered_line(line).map(|(gutter, _)| gutter.chars().count())
}

pub(super) fn leading_ascii_space_width(line: &str) -> usize {
    line.bytes().take_while(|byte| *byte == b' ').count()
}

pub(super) fn first_diff_path(content: &str) -> Option<&str> {
    content.lines().find_map(|line| {
        line.strip_prefix("+++ ")
            .or_else(|| line.strip_prefix("--- "))
            .map(clean_diff_path)
            .filter(|path| !path.is_empty() && *path != "/dev/null")
    })
}

pub(super) fn clean_diff_path(path: &str) -> &str {
    let path = path.split('\t').next().unwrap_or(path);
    path.strip_prefix("b/")
        .or_else(|| path.strip_prefix("a/"))
        .unwrap_or(path)
}

pub(super) fn looks_like_unified_diff(content: &str) -> bool {
    let mut has_hunk = false;
    let mut has_change = false;
    for line in content.lines().take(80) {
        let trimmed = line.trim_start();
        has_hunk |= trimmed.starts_with("@@ ");
        has_change |= (trimmed.starts_with('+') && !trimmed.starts_with("+++"))
            || (trimmed.starts_with('-') && !trimmed.starts_with("---"));
        if has_hunk && has_change {
            return true;
        }
    }
    false
}

pub(super) fn classify_diff_line(line: &str) -> DiffLineKind {
    let trimmed = line.trim_start();
    if trimmed.starts_with("@@") {
        return DiffLineKind::Hunk;
    }
    if trimmed.starts_with("diff ")
        || trimmed.starts_with("index ")
        || trimmed.starts_with("+++")
        || trimmed.starts_with("---")
    {
        return DiffLineKind::Header;
    }
    if trimmed.starts_with('+') {
        return DiffLineKind::Insert;
    }
    if trimmed.starts_with('-') {
        return DiffLineKind::Delete;
    }
    if line.starts_with(' ') {
        return DiffLineKind::Context;
    }
    DiffLineKind::Plain
}
