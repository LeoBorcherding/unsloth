use std::path::{Path, PathBuf};
use std::time::SystemTime;

use cersei::types::{PlanDeliveryStage, PlanProposal, PlanTab};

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
    pub modified_at: Option<SystemTime>,
    pub markdown: String,
    pub proposal: Option<PlanProposal>,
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
        let modified_at = file_modified_at(&path);
        Ok(PlanDocument::new(
            session_id.to_string(),
            slug.to_string(),
            path,
            modified_at,
            markdown,
        ))
    }

    pub fn save_submitted(
        &self,
        session_id: &str,
        plan: &PlanProposal,
    ) -> color_eyre::Result<PlanDocument> {
        let plan_slug = slug_for_prompt(&plan.name);
        let scoped_slug = submitted_plan_slug(session_id, &plan_slug);
        std::fs::create_dir_all(&self.root)?;
        let markdown = normalize_markdown(session_id, &submitted_plan_markdown(plan));
        let path = self.path_for_slug(&scoped_slug);
        std::fs::write(&path, &markdown)?;
        let modified_at = file_modified_at(&path);
        Ok(PlanDocument::from_proposal(
            session_id.to_string(),
            scoped_slug,
            path,
            modified_at,
            markdown,
            plan.clone(),
        ))
    }

    pub fn load(&self, session_id: &str, slug: &str) -> color_eyre::Result<Option<PlanDocument>> {
        let path = self.path_for_slug(slug);
        if !path.exists() {
            return Ok(None);
        }

        let markdown = std::fs::read_to_string(&path)?;
        if frontmatter_session_id(&markdown).as_deref() != Some(session_id) {
            return Ok(None);
        }

        let modified_at = file_modified_at(&path);
        Ok(Some(PlanDocument::new(
            session_id.to_string(),
            slug.to_string(),
            path,
            modified_at,
            markdown,
        )))
    }

    pub fn modified_at(&self, slug: &str) -> color_eyre::Result<Option<SystemTime>> {
        let path = self.path_for_slug(slug);
        match std::fs::metadata(path) {
            Ok(metadata) => Ok(metadata.modified().ok()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    pub fn latest_for_session(&self, session_id: &str) -> color_eyre::Result<Option<PlanDocument>> {
        let session_slug = slug_for_prompt(session_id);
        let prefix = format!("{session_slug}-");
        let mut latest: Option<(SystemTime, PathBuf, String, String)> = None;

        if !self.root.exists() {
            return Ok(None);
        }

        for entry in std::fs::read_dir(&self.root)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|extension| extension.to_str()) != Some("md") {
                continue;
            }

            let Some(slug) = path
                .file_stem()
                .and_then(|stem| stem.to_str())
                .map(ToString::to_string)
            else {
                continue;
            };
            if !slug.starts_with(&prefix) {
                continue;
            }

            let markdown = std::fs::read_to_string(&path)?;
            if frontmatter_session_id(&markdown).as_deref() != Some(session_id) {
                continue;
            }

            let modified = entry
                .metadata()
                .and_then(|metadata| metadata.modified())
                .unwrap_or(SystemTime::UNIX_EPOCH);
            let replace = latest
                .as_ref()
                .is_none_or(|(latest_modified, latest_path, _, _)| {
                    modified > *latest_modified
                        || (modified == *latest_modified && path > *latest_path)
                });
            if replace {
                latest = Some((modified, path, slug, markdown));
            }
        }

        Ok(latest.map(|(modified_at, path, slug, markdown)| {
            PlanDocument::new(
                session_id.to_string(),
                slug,
                path,
                Some(modified_at),
                markdown,
            )
        }))
    }
}

impl PlanDocument {
    pub fn new(
        session_id: String,
        slug: String,
        path: PathBuf,
        modified_at: Option<SystemTime>,
        markdown: String,
    ) -> Self {
        let sections = parse_sections(&markdown);
        Self {
            session_id,
            slug,
            path,
            modified_at,
            markdown,
            proposal: None,
            sections,
        }
    }

    pub fn from_proposal(
        session_id: String,
        slug: String,
        path: PathBuf,
        modified_at: Option<SystemTime>,
        markdown: String,
        proposal: PlanProposal,
    ) -> Self {
        let sections = sections_from_proposal(&proposal);
        Self {
            session_id,
            slug,
            path,
            modified_at,
            markdown,
            proposal: Some(proposal),
            sections,
        }
    }

    pub fn selected_section(&self, selected: usize) -> Option<&PlanSection> {
        self.sections
            .get(selected)
            .or_else(|| self.sections.first())
    }
}

fn file_modified_at(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .ok()
}

pub fn normalize_markdown(session_id: &str, markdown: &str) -> String {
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

pub fn submitted_plan_markdown(plan: &PlanProposal) -> String {
    let mut sections = Vec::new();
    for tab in &plan.tabs {
        push_tab_section(&mut sections, tab);
    }
    sections.push(delivery_plan_section(&plan.delivery_steps));
    sections.join("\n\n")
}

fn sections_from_proposal(plan: &PlanProposal) -> Vec<PlanSection> {
    let mut sections = plan
        .tabs
        .iter()
        .map(|tab| PlanSection {
            title: tab.title.trim().to_string(),
            body: tab.body.trim().to_string(),
        })
        .collect::<Vec<_>>();
    sections.push(PlanSection {
        title: "Delivery Plan".to_string(),
        body: delivery_plan_body(&plan.delivery_steps),
    });
    sections
}

fn push_tab_section(sections: &mut Vec<String>, tab: &PlanTab) {
    sections.push(format!("# {}\n\n{}", tab.title.trim(), tab.body.trim()));
}

fn delivery_plan_section(stages: &[PlanDeliveryStage]) -> String {
    let mut lines = vec!["# Delivery Plan".to_string()];
    let body = delivery_plan_body(stages);
    if !body.is_empty() {
        lines.push(body);
    }
    lines.join("\n")
}

fn delivery_plan_body(stages: &[PlanDeliveryStage]) -> String {
    let mut lines = Vec::new();
    for (index, stage) in stages.iter().enumerate() {
        if !lines.is_empty() {
            lines.push(String::new());
        }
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

fn submitted_plan_slug(session_id: &str, plan_slug: &str) -> String {
    format!("{}-{plan_slug}", slug_for_prompt(session_id))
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

fn frontmatter_session_id(markdown: &str) -> Option<String> {
    let rest = markdown.strip_prefix("---\n")?;
    let end = rest.find("\n---")?;
    let frontmatter = &rest[..end];
    frontmatter.lines().find_map(|line| {
        line.strip_prefix("sessionId:")
            .map(str::trim)
            .filter(|session_id| !session_id.is_empty())
            .map(ToString::to_string)
    })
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
    fn normalize_keeps_proposed_plan_text_literal() {
        let normalized = normalize_markdown(
            "session-a",
            "Intro\n<proposed_plan>\n# Requirements\nShip it\n</proposed_plan>\nOutro",
        );

        assert!(normalized.contains("Intro"));
        assert!(normalized.contains("<proposed_plan>"));
        assert!(normalized.contains("# Requirements\nShip it"));
        assert!(normalized.contains("Outro"));
    }

    #[test]
    fn plain_section_labels_remain_one_plan_body() {
        let plan = r"• Prior answer

Requirements
• Add configurable formatting.

Technical Design
Update FormatterOptions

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
        assert!(sections[0].body.contains("FormatterOptions"));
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
        let plan = PlanProposal {
            name: "Structured plan".to_string(),
            tabs: vec![
                PlanTab {
                    title: "Requirements".to_string(),
                    body: "Need it.".to_string(),
                },
                PlanTab {
                    title: "Technical Design".to_string(),
                    body: "Update `App.handle_agent_event()`.".to_string(),
                },
                PlanTab {
                    title: "Testing".to_string(),
                    body: "Run focused tests.".to_string(),
                },
            ],
            delivery_steps: vec![
                PlanDeliveryStage {
                    title: "Wire tool".to_string(),
                    body: "Add the structured event path.".to_string(),
                },
                PlanDeliveryStage {
                    title: "Verify".to_string(),
                    body: "Run focused tests.".to_string(),
                },
            ],
        };

        let markdown = submitted_plan_markdown(&plan);

        assert!(markdown.contains("# Requirements\n\nNeed it."));
        assert!(markdown.contains("# Technical Design\n\nUpdate"));
        assert!(markdown.contains("# Testing\n\nRun focused tests."));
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
    fn save_submitted_writes_session_scoped_plan_file() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let store = PlanStore::for_cwd(tempdir.path());
        let plan = PlanProposal {
            name: "Structured plan".to_string(),
            tabs: vec![
                PlanTab {
                    title: "Requirements".to_string(),
                    body: "Need it.".to_string(),
                },
                PlanTab {
                    title: "Technical Design".to_string(),
                    body: "Update `PlanStore::save_submitted()`.".to_string(),
                },
                PlanTab {
                    title: "Testing".to_string(),
                    body: "Run focused tests.".to_string(),
                },
            ],
            delivery_steps: vec![
                PlanDeliveryStage {
                    title: "Save".to_string(),
                    body: "Write the file.".to_string(),
                },
                PlanDeliveryStage {
                    title: "Test".to_string(),
                    body: "Verify the file exists.".to_string(),
                },
            ],
        };

        let document = store
            .save_submitted("session-a", &plan)
            .expect("structured plan should save");
        let other_session_document = store
            .save_submitted("session-b", &plan)
            .expect("second structured plan should save");

        assert_eq!(document.slug, "session-a-structured-plan");
        assert!(
            document
                .path
                .ends_with(Path::new(".mimir/plans/session-a-structured-plan.md"))
        );
        assert!(
            other_session_document
                .path
                .ends_with(Path::new(".mimir/plans/session-b-structured-plan.md"))
        );
        assert_ne!(document.path, other_session_document.path);
        assert!(document.markdown.contains("sessionId: session-a"));
        assert!(document.markdown.contains("# Delivery Plan"));
        assert_eq!(document.proposal.as_ref(), Some(&plan));
        assert_eq!(document.sections[0].title, "Requirements");
        assert_eq!(document.sections[3].title, "Delivery Plan");
        assert!(document.sections[3].body.contains("1. Save"));
        assert!(document.path.exists());
        assert!(other_session_document.path.exists());
    }

    #[test]
    fn latest_for_session_restores_newest_matching_frontmatter_plan() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let store = PlanStore::for_cwd(tempdir.path());

        store
            .save("session-a", "session-a-old-plan", "# Requirements\nOld")
            .expect("old plan should save");
        store
            .save(
                "session-b",
                "session-a-wrong-frontmatter",
                "# Requirements\nWrong",
            )
            .expect("wrong session plan should save");
        store
            .save("session-a", "session-a-z-new-plan", "# Requirements\nNew")
            .expect("new plan should save");
        store
            .save("session-a", "unscoped-plan", "# Requirements\nUnscoped")
            .expect("unscoped plan should save");

        let document = store
            .latest_for_session("session-a")
            .expect("plan lookup should succeed")
            .expect("matching plan should restore");

        assert_eq!(document.slug, "session-a-z-new-plan");
        assert!(document.markdown.contains("# Requirements\nNew"));
        assert!(document.proposal.is_none());
    }

    #[test]
    fn load_restores_matching_session_slug() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let store = PlanStore::for_cwd(tempdir.path());

        store
            .save(
                "session-a",
                "session-a-current-plan",
                "# Requirements\nCurrent",
            )
            .expect("plan should save");

        let document = store
            .load("session-a", "session-a-current-plan")
            .expect("plan load should succeed")
            .expect("plan should load");

        assert_eq!(document.slug, "session-a-current-plan");
        assert!(document.markdown.contains("# Requirements\nCurrent"));
    }

    #[test]
    fn load_ignores_slug_with_wrong_session_frontmatter() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let store = PlanStore::for_cwd(tempdir.path());

        store
            .save(
                "session-b",
                "session-a-current-plan",
                "# Requirements\nWrong",
            )
            .expect("plan should save");

        let document = store
            .load("session-a", "session-a-current-plan")
            .expect("plan load should succeed");

        assert!(document.is_none());
    }
}
