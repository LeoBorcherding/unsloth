use std::path::{Path, PathBuf};

use cersei::tools::submit_plan::{DeliveryStage, PlanTab, SubmittedPlan};

const PROPOSED_PLAN_OPEN: &str = "<proposed_plan>";
const PROPOSED_PLAN_CLOSE: &str = "</proposed_plan>";
const PRINTED_SUBMIT_PLAN_OPEN: &str = "<SubmitPlan";
const PRINTED_SUBMIT_PLAN_CLOSE: &str = "/>";

pub const DEFAULT_PLAN_BODY: &str = r"# Requirements

# Technical Design

# Testing

# Delivery Steps
";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanDocument {
    pub session_id: String,
    pub slug: String,
    pub path: PathBuf,
    pub markdown: String,
    pub sections: Vec<PlanSection>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanSection {
    pub title: String,
    pub body: String,
}

#[derive(Debug, Clone)]
pub struct PlanStore {
    root: PathBuf,
}

impl PlanStore {
    pub fn for_cwd(cwd: impl AsRef<Path>) -> Self {
        Self {
            root: cwd.as_ref().join(".mimir").join("plans"),
        }
    }

    pub fn path_for_slug(&self, slug: &str) -> PathBuf {
        self.root.join(format!("{slug}.md"))
    }

    pub fn save(
        &self,
        session_id: &str,
        slug: &str,
        markdown: &str,
    ) -> color_eyre::Result<PlanDocument> {
        std::fs::create_dir_all(&self.root)?;
        let markdown = normalize_markdown(session_id, markdown);
        let path = self.path_for_slug(slug);
        std::fs::write(&path, &markdown)?;
        Ok(PlanDocument::new(
            session_id.to_string(),
            slug.to_string(),
            path,
            markdown,
        ))
    }

    pub fn save_submitted(
        &self,
        session_id: &str,
        plan: &SubmittedPlan,
    ) -> color_eyre::Result<PlanDocument> {
        self.save(
            session_id,
            &slug_for_prompt(&plan.name),
            &submitted_plan_markdown(plan),
        )
    }
}

impl PlanDocument {
    pub fn new(session_id: String, slug: String, path: PathBuf, markdown: String) -> Self {
        let sections = parse_sections(&markdown);
        Self {
            session_id,
            slug,
            path,
            markdown,
            sections,
        }
    }

    pub fn selected_section(&self, selected: usize) -> Option<&PlanSection> {
        self.sections
            .get(selected)
            .or_else(|| self.sections.first())
    }
}

pub fn normalize_markdown(session_id: &str, markdown: &str) -> String {
    let body = extract_plan_markdown(markdown)
        .unwrap_or_else(|| strip_frontmatter(markdown).to_string())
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

pub fn parse_sections(markdown: &str) -> Vec<PlanSection> {
    let body = strip_frontmatter(markdown);
    let markdown_sections = parse_markdown_heading_sections(body);
    if !markdown_sections.is_empty() {
        return markdown_sections;
    }

    let body = body.trim();
    if body.is_empty() {
        Vec::new()
    } else {
        vec![PlanSection {
            title: "Plan".to_string(),
            body: body.to_string(),
        }]
    }
}

pub fn extract_plan_markdown(markdown: &str) -> Option<String> {
    let mut inside = false;
    let mut saw_block = false;
    let mut current = Vec::new();
    let mut latest = None;

    for line in markdown.lines() {
        let trimmed = line.trim();
        if trimmed == PROPOSED_PLAN_OPEN {
            inside = true;
            saw_block = true;
            current.clear();
            continue;
        }

        if trimmed == PROPOSED_PLAN_CLOSE && inside {
            inside = false;
            latest = Some(current.join("\n"));
            current.clear();
            continue;
        }

        if inside {
            current.push(line.to_string());
        }
    }

    if inside || (saw_block && latest.is_none()) {
        latest = Some(current.join("\n"));
    }

    latest.filter(|plan| !plan.trim().is_empty())
}

pub fn extract_printed_submit_plan(markdown: &str) -> Option<SubmittedPlan> {
    let mut latest = None;
    for block in printed_submit_plan_blocks(markdown) {
        if let Some(plan) = parse_printed_submit_plan_block(&block) {
            latest = Some(plan);
        }
    }
    latest
}

pub fn strip_printed_submit_plan_blocks(markdown: &str) -> String {
    let mut output = Vec::new();
    let mut current = Vec::new();
    let mut inside = false;

    for line in markdown.lines() {
        let trimmed = line.trim();
        if !inside && is_printed_submit_plan_open(trimmed) {
            inside = true;
            current.clear();
            current.push(line.to_string());
            if is_printed_submit_plan_close(trimmed) {
                push_printed_submit_plan_replacement(&mut output, &current);
                inside = false;
                current.clear();
            }
            continue;
        }

        if inside {
            current.push(line.to_string());
            if is_printed_submit_plan_close(trimmed) {
                push_printed_submit_plan_replacement(&mut output, &current);
                inside = false;
                current.clear();
            }
            continue;
        }

        output.push(line.to_string());
    }

    if inside {
        push_printed_submit_plan_replacement(&mut output, &current);
    }

    output.join("\n").trim_end().to_string()
}

fn printed_submit_plan_blocks(markdown: &str) -> Vec<String> {
    let mut blocks = Vec::new();
    let mut current = Vec::new();
    let mut inside = false;

    for line in markdown.lines() {
        let trimmed = line.trim();
        if !inside && is_printed_submit_plan_open(trimmed) {
            inside = true;
            current.clear();
            current.push(line.to_string());
            if is_printed_submit_plan_close(trimmed) {
                blocks.push(current.join("\n"));
                inside = false;
                current.clear();
            }
            continue;
        }

        if inside {
            current.push(line.to_string());
            if is_printed_submit_plan_close(trimmed) {
                blocks.push(current.join("\n"));
                inside = false;
                current.clear();
            }
        }
    }

    if inside {
        blocks.push(current.join("\n"));
    }

    blocks
}

fn is_printed_submit_plan_open(trimmed: &str) -> bool {
    let Some(rest) = trimmed.strip_prefix(PRINTED_SUBMIT_PLAN_OPEN) else {
        return false;
    };
    match rest.chars().next() {
        None => true,
        Some(ch) => ch.is_whitespace() || ch == '/' || ch == '>',
    }
}

fn is_printed_submit_plan_close(trimmed: &str) -> bool {
    trimmed == PRINTED_SUBMIT_PLAN_CLOSE || trimmed.ends_with(PRINTED_SUBMIT_PLAN_CLOSE)
}

fn push_printed_submit_plan_replacement(output: &mut Vec<String>, block_lines: &[String]) {
    let block = block_lines.join("\n");
    if let Some(plan) = parse_printed_submit_plan_block(&block) {
        output.push(format!("Submitted plan: {}", plan.name));
    } else {
        output.push("SubmitPlan payload hidden".to_string());
    }
}

fn parse_printed_submit_plan_block(block: &str) -> Option<SubmittedPlan> {
    let name = parse_attribute_string(block, "name")?;
    let proposal = parse_attribute_json(block, "proposal")?;
    let delivery_plan = parse_attribute_json(block, "delivery_plan")?;
    Some(normalize_submitted_plan(SubmittedPlan {
        name,
        proposal,
        delivery_plan,
    }))
}

fn parse_attribute_json<T>(block: &str, name: &str) -> Option<T>
where
    T: serde::de::DeserializeOwned,
{
    let value = parse_attribute_string(block, name)?;
    serde_json::from_str(&value).ok()
}

fn parse_attribute_string(block: &str, name: &str) -> Option<String> {
    let raw = attribute_value(block, name)?;
    Some(decode_attribute_value(&raw))
}

fn attribute_value(block: &str, name: &str) -> Option<String> {
    let bytes = block.as_bytes();
    let mut search_from = 0;

    while let Some(relative_start) = block[search_from..].find(name) {
        let start = search_from + relative_start;
        let end = start + name.len();
        search_from = end;

        if start > 0 && is_attribute_name_byte(bytes[start - 1]) {
            continue;
        }
        if bytes
            .get(end)
            .is_some_and(|byte| is_attribute_name_byte(*byte))
        {
            continue;
        }

        let mut cursor = skip_ascii_whitespace(bytes, end);
        if bytes.get(cursor) != Some(&b'=') {
            continue;
        }
        cursor += 1;
        cursor = skip_ascii_whitespace(bytes, cursor);
        if bytes.get(cursor) != Some(&b'"') {
            continue;
        }
        cursor += 1;

        let value_start = cursor;
        while cursor < bytes.len() {
            if bytes[cursor] == b'"' && !is_escaped_quote(bytes, cursor) {
                return std::str::from_utf8(&bytes[value_start..cursor])
                    .ok()
                    .map(str::to_string);
            }
            cursor += 1;
        }
    }

    None
}

fn skip_ascii_whitespace(bytes: &[u8], mut cursor: usize) -> usize {
    while bytes.get(cursor).is_some_and(u8::is_ascii_whitespace) {
        cursor += 1;
    }
    cursor
}

fn is_attribute_name_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-'
}

fn is_escaped_quote(bytes: &[u8], quote_index: usize) -> bool {
    let mut backslashes = 0;
    let mut cursor = quote_index;
    while cursor > 0 && bytes[cursor - 1] == b'\\' {
        backslashes += 1;
        cursor -= 1;
    }
    backslashes % 2 == 1
}

fn decode_attribute_value(raw: &str) -> String {
    let mut decoded = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();

    while let Some(ch) = chars.next() {
        if ch != '\\' {
            decoded.push(ch);
            continue;
        }

        let mut backslashes = 1usize;
        while chars.peek() == Some(&'\\') {
            chars.next();
            backslashes += 1;
        }

        if chars.peek() == Some(&'"') && backslashes % 2 == 1 {
            chars.next();
            if backslashes == 1 {
                decoded.push('"');
            } else {
                for _ in 0..backslashes.saturating_sub(2) {
                    decoded.push('\\');
                }
                decoded.push('"');
            }
            continue;
        }

        for _ in 0..backslashes {
            decoded.push('\\');
        }
    }

    decoded
}

fn normalize_submitted_plan(mut plan: SubmittedPlan) -> SubmittedPlan {
    plan.name = plan.name.trim().to_string();
    for tab in &mut plan.proposal {
        tab.title = tab.title.trim().to_string();
        tab.body = tab.body.trim().to_string();
    }
    for stage in &mut plan.delivery_plan {
        stage.title = stage.title.trim().to_string();
        stage.body = stage.body.trim().to_string();
    }
    plan
}

pub fn submitted_plan_markdown(plan: &SubmittedPlan) -> String {
    let mut sections = Vec::new();
    for tab in &plan.proposal {
        push_tab_section(&mut sections, tab);
    }
    sections.push(delivery_plan_section(&plan.delivery_plan));
    sections.join("\n\n")
}

fn push_tab_section(sections: &mut Vec<String>, tab: &PlanTab) {
    sections.push(format!("# {}\n\n{}", tab.title.trim(), tab.body.trim()));
}

fn delivery_plan_section(stages: &[DeliveryStage]) -> String {
    let mut lines = vec!["# Delivery Plan".to_string()];
    for (index, stage) in stages.iter().enumerate() {
        lines.push(String::new());
        lines.push(format!("{}. {}", index + 1, stage.title.trim()));
        let body = stage.body.trim();
        if !body.is_empty() {
            lines.push(body.to_string());
        }
    }
    lines.join("\n")
}

fn parse_markdown_heading_sections(body: &str) -> Vec<PlanSection> {
    let mut sections = Vec::new();
    let mut current_title: Option<String> = None;
    let mut current_body = Vec::new();

    for line in body.lines() {
        if let Some(title) = line.strip_prefix("# ").map(str::trim) {
            if let Some(previous_title) = current_title.replace(title.to_string()) {
                sections.push(PlanSection {
                    title: previous_title,
                    body: current_body.join("\n").trim().to_string(),
                });
                current_body.clear();
            }
        } else if current_title.is_some() {
            current_body.push(line.to_string());
        }
    }

    if let Some(title) = current_title {
        sections.push(PlanSection {
            title,
            body: current_body.join("\n").trim().to_string(),
        });
    }

    sections
}

pub fn slug_for_prompt(prompt: &str) -> String {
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

fn strip_frontmatter(markdown: &str) -> &str {
    let Some(rest) = markdown.strip_prefix("---\n") else {
        return markdown;
    };
    let Some(end) = rest.find("\n---") else {
        return markdown;
    };
    let after_marker = &rest[end + "\n---".len()..];
    after_marker.strip_prefix('\n').unwrap_or(after_marker)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_replaces_frontmatter_with_session_id() {
        let markdown = "---\nsessionId: old\n---\n\n# Requirements\nBody";

        let normalized = normalize_markdown("session-new", markdown);

        assert!(normalized.starts_with("---\nsessionId: session-new\n---"));
        assert!(normalized.contains("# Requirements\nBody"));
        assert!(!normalized.contains("sessionId: old"));
    }

    #[test]
    fn parses_top_level_headings_into_sections() {
        let sections = parse_sections("# Requirements\nA\n## Detail\nB\n# Testing\nC");

        assert_eq!(sections.len(), 2);
        assert_eq!(sections[0].title, "Requirements");
        assert!(sections[0].body.contains("## Detail"));
        assert_eq!(sections[1].title, "Testing");
    }

    #[test]
    fn extracts_proposed_plan_block_before_normalizing() {
        let normalized = normalize_markdown(
            "session-a",
            "Intro\n<proposed_plan>\n# Requirements\nShip it\n</proposed_plan>\nOutro",
        );

        assert!(normalized.contains("# Requirements\nShip it"));
        assert!(!normalized.contains("Intro"));
        assert!(!normalized.contains("Outro"));
    }

    #[test]
    fn extracts_printed_submit_plan_block() {
        let text = r#"Intro
<SubmitPlan
  name=" Printed plan "
  proposal="[
    {
      \"title\": \"Requirements\",
      \"body\": \"Ship it\"
    },
    {
      \"title\": \"Technical Design\",
      \"body\": \"Update `crates/mimir-cli/src/plan.rs` and call `env::var(\\\"CERSEI_SEARCH_PROVIDER\\\")`.\"
    }
  ]"
  delivery_plan="[
    {
      \"title\": \"Build\",
      \"body\": \"Implement the parser\"
    },
    {
      \"title\": \"Verify\",
      \"body\": \"Run tests\"
    }
  ]"
/>
Outro"#;

        let plan = extract_printed_submit_plan(text).expect("printed SubmitPlan should parse");

        assert_eq!(plan.name, "Printed plan");
        assert_eq!(plan.proposal.len(), 2);
        assert_eq!(plan.delivery_plan.len(), 2);
        assert_eq!(plan.proposal[1].title, "Technical Design");
        assert!(
            plan.proposal[1]
                .body
                .contains("crates/mimir-cli/src/plan.rs")
        );
    }

    #[test]
    fn strips_printed_submit_plan_payload_from_assistant_text() {
        let text = r#"Before
<SubmitPlan
  name="Printed plan"
  proposal="[
    { \"title\": \"Requirements\", \"body\": \"Ship it\" },
    { \"title\": \"Technical Design\", \"body\": \"Update `src/lib.rs`.\" }
  ]"
  delivery_plan="[
    { \"title\": \"Build\", \"body\": \"Implement it\" },
    { \"title\": \"Verify\", \"body\": \"Run tests\" }
  ]"
/>
After"#;

        let stripped = strip_printed_submit_plan_blocks(text);

        assert!(stripped.contains("Before"));
        assert!(stripped.contains("Submitted plan: Printed plan"));
        assert!(stripped.contains("After"));
        assert!(!stripped.contains("proposal="));
        assert!(!stripped.contains("delivery_plan="));
    }

    #[test]
    fn plain_section_labels_remain_one_plan_body() {
        let plan = r"• Prior answer

Requirements
• Add Perplexity search.

Technical Design
New Tool: PerplexitySearchTool

Integration Steps
1. Register the tool.

Testing
• Schema test.

Delivery Steps
1. Verify compilation.";

        let sections = parse_sections(plan);

        assert_eq!(sections.len(), 1);
        assert_eq!(sections[0].title, "Plan");
        assert!(sections[0].body.contains("Technical Design"));
        assert!(sections[0].body.contains("PerplexitySearchTool"));
    }

    #[test]
    fn supports_headingless_plan_body() {
        let sections = parse_sections("Do this first.");

        assert_eq!(sections.len(), 1);
        assert_eq!(sections[0].title, "Plan");
        assert_eq!(sections[0].body, "Do this first.");
    }

    #[test]
    fn slug_uses_prompt_words() {
        assert_eq!(
            slug_for_prompt("Build Plan Mode + Bash Mode!"),
            "build-plan-mode-bash-mode"
        );
        assert_eq!(slug_for_prompt("!!!"), "plan");
    }

    #[test]
    fn submitted_plan_markdown_uses_tabs_and_delivery_stages() {
        let plan = SubmittedPlan {
            name: "Structured plan".to_string(),
            proposal: vec![
                PlanTab {
                    title: "Requirements".to_string(),
                    body: "Need it.".to_string(),
                },
                PlanTab {
                    title: "Technical Design".to_string(),
                    body: "Update `App.handle_agent_event()`.".to_string(),
                },
            ],
            delivery_plan: vec![
                DeliveryStage {
                    title: "Wire tool".to_string(),
                    body: "Add the structured event path.".to_string(),
                },
                DeliveryStage {
                    title: "Verify".to_string(),
                    body: "Run focused tests.".to_string(),
                },
            ],
        };

        let markdown = submitted_plan_markdown(&plan);

        assert!(markdown.contains("# Requirements\n\nNeed it."));
        assert!(markdown.contains("# Technical Design\n\nUpdate"));
        assert!(markdown.contains("# Delivery Plan"));
        assert!(markdown.contains("1. Wire tool\nAdd the structured event path."));
        assert!(markdown.contains("2. Verify\nRun focused tests."));
    }

    #[test]
    fn save_writes_under_mimir_plans() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let store = PlanStore::for_cwd(tempdir.path());

        let document = store
            .save("session-a", "my-plan", "# Requirements\nShip it.")
            .expect("plan should save");

        assert!(
            document
                .path
                .ends_with(Path::new(".mimir/plans/my-plan.md"))
        );
        assert!(document.markdown.contains("sessionId: session-a"));
        assert!(document.path.exists());
    }

    #[test]
    fn save_submitted_writes_under_mimir_plans() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let store = PlanStore::for_cwd(tempdir.path());
        let plan = SubmittedPlan {
            name: "Structured plan".to_string(),
            proposal: vec![
                PlanTab {
                    title: "Requirements".to_string(),
                    body: "Need it.".to_string(),
                },
                PlanTab {
                    title: "Technical Design".to_string(),
                    body: "Update `PlanStore::save_submitted()`.".to_string(),
                },
            ],
            delivery_plan: vec![
                DeliveryStage {
                    title: "Save".to_string(),
                    body: "Write the file.".to_string(),
                },
                DeliveryStage {
                    title: "Test".to_string(),
                    body: "Verify the file exists.".to_string(),
                },
            ],
        };

        let document = store
            .save_submitted("session-a", &plan)
            .expect("structured plan should save");

        assert!(
            document
                .path
                .ends_with(Path::new(".mimir/plans/structured-plan.md"))
        );
        assert!(document.markdown.contains("sessionId: session-a"));
        assert!(document.markdown.contains("# Delivery Plan"));
        assert!(document.path.exists());
    }
}
