use cersei::types::{PlanDeliveryStage, PlanProposal, PlanTab};

use super::document::PlanSection;
use super::frontmatter::strip_frontmatter;

pub const DEFAULT_PLAN_BODY: &str = r"# Requirements

# Technical Design

# Testing

# Delivery Steps
";

pub(super) fn parse_sections(markdown: &str) -> Vec<PlanSection> {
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

pub(super) fn submitted_plan_markdown(plan: &PlanProposal) -> String {
    let mut sections = Vec::new();
    for tab in &plan.tabs {
        push_tab_section(&mut sections, tab);
    }
    sections.push(delivery_plan_section(&plan.delivery_steps));
    sections.join("\n\n")
}

pub(crate) fn sections_from_proposal(plan: &PlanProposal) -> Vec<PlanSection> {
    let mut sections = plan.tabs.iter().map(section_from_tab).collect::<Vec<_>>();
    sections.push(PlanSection {
        title: "Delivery Plan".to_string(),
        body: delivery_plan_body(&plan.delivery_steps),
    });
    sections
}

fn section_from_tab(tab: &PlanTab) -> PlanSection {
    let (title, body) = normalize_section_title_and_body(tab.title.trim(), tab.body.trim());
    PlanSection { title, body }
}

fn push_tab_section(sections: &mut Vec<String>, tab: &PlanTab) {
    let (title, body) = normalize_section_title_and_body(tab.title.trim(), tab.body.trim());
    sections.push(format!("# {title}\n\n{body}"));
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
            lines.push(demote_top_level_headings(body));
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
            if let Some(previous_title) = current_title.as_deref()
                && current_body
                    .iter()
                    .all(|line: &String| line.trim().is_empty())
                && related_section_heading(previous_title, title)
            {
                if prefer_heading_title(previous_title, title) == title {
                    current_title = Some(title.to_string());
                }
                continue;
            }
            if let Some(previous_title) = current_title.replace(title.to_string()) {
                push_parsed_section(&mut sections, &previous_title, &current_body);
                current_body.clear();
            }
        } else if current_title.is_some() {
            current_body.push(line.to_string());
        }
    }

    if let Some(title) = current_title {
        push_parsed_section(&mut sections, &title, &current_body);
    }

    sections
}

fn push_parsed_section(sections: &mut Vec<PlanSection>, title: &str, body_lines: &[String]) {
    let body = body_lines.join("\n").trim().to_string();
    let (title, body) = normalize_section_title_and_body(title, &body);
    sections.push(PlanSection { title, body });
}

fn normalize_section_title_and_body(title: &str, body: &str) -> (String, String) {
    let Some(first_line) = body.lines().next() else {
        return (title.to_string(), demote_top_level_headings(body));
    };
    let trimmed_first_line = first_line.trim();
    let heading = if let Some(heading) = markdown_heading_text(trimmed_first_line) {
        heading
    } else if plain_heading_candidate(title, trimmed_first_line) {
        trimmed_first_line
    } else {
        return (title.to_string(), demote_top_level_headings(body));
    };
    if !related_section_heading(title, heading) {
        return (title.to_string(), demote_top_level_headings(body));
    }

    let rest = body[first_line.len()..].trim_start_matches(['\r', '\n']);
    (
        prefer_heading_title(title, heading).to_string(),
        demote_top_level_headings(rest.trim()),
    )
}

fn plain_heading_candidate(section_title: &str, line: &str) -> bool {
    if line.is_empty()
        || line.ends_with(['.', ':', ';', '?', '!'])
        || line.starts_with(['-', '*', '+'])
    {
        return false;
    }

    let line_words = heading_words(line);
    if line_words.is_empty() || line_words.len() > 8 {
        return false;
    }
    if line_words == heading_words(section_title) {
        return true;
    }

    line.split(|ch: char| !ch.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .all(title_like_word)
}

fn title_like_word(word: &str) -> bool {
    let lower = word.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "a" | "an" | "and" | "for" | "in" | "of" | "on" | "or" | "the" | "to" | "with"
    ) {
        return true;
    }

    word.chars()
        .next()
        .is_some_and(|first| first.is_uppercase() || first.is_ascii_digit())
}

fn demote_top_level_headings(body: &str) -> String {
    body.lines()
        .map(|line| {
            line.strip_prefix("# ")
                .map_or_else(|| line.to_string(), |title| format!("## {}", title.trim()))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn markdown_heading_text(line: &str) -> Option<&str> {
    let trimmed = line.trim_start();
    let hashes = trimmed.bytes().take_while(|byte| *byte == b'#').count();
    if !(1..=6).contains(&hashes) {
        return None;
    }
    let rest = &trimmed[hashes..];
    rest.chars()
        .next()
        .filter(char::is_ascii_whitespace)
        .map(|_| rest.trim())
        .filter(|heading| !heading.is_empty())
}

fn related_section_heading(section_title: &str, heading: &str) -> bool {
    let section_words = heading_words(section_title);
    let heading_words = heading_words(heading);
    if section_words.is_empty() || heading_words.is_empty() {
        return false;
    }
    if section_words
        .iter()
        .all(|word| heading_words.contains(word))
        || heading_words
            .iter()
            .all(|word| section_words.contains(word))
    {
        return true;
    }

    let Some(section_kind) = plan_section_kind(section_title) else {
        return false;
    };
    heading_words.len() <= 8 && plan_section_kind(heading) == Some(section_kind)
}

fn prefer_heading_title<'a>(section_title: &'a str, heading: &'a str) -> &'a str {
    let section_words = heading_words(section_title);
    let heading_words = heading_words(heading);
    if heading_words.len() > section_words.len()
        && plan_section_kind(section_title) == plan_section_kind(heading)
    {
        heading
    } else {
        section_title
    }
}

fn heading_words(value: &str) -> Vec<String> {
    value
        .split(|ch: char| !ch.is_alphanumeric())
        .filter_map(|word| {
            let word = word.trim().to_ascii_lowercase();
            (!word.is_empty() && word != "and").then_some(word)
        })
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlanSectionKind {
    Requirements,
    TechnicalDesign,
    Testing,
}

fn plan_section_kind(title: &str) -> Option<PlanSectionKind> {
    let words = heading_words(title);
    if words
        .iter()
        .any(|word| matches!(word.as_str(), "requirement" | "requirements"))
    {
        return Some(PlanSectionKind::Requirements);
    }
    if words.iter().any(|word| word == "technical")
        && words
            .iter()
            .any(|word| matches!(word.as_str(), "architecture" | "design" | "implementation"))
    {
        return Some(PlanSectionKind::TechnicalDesign);
    }
    if words.iter().any(|word| {
        matches!(
            word.as_str(),
            "test" | "testing" | "validation" | "verification"
        )
    }) {
        return Some(PlanSectionKind::Testing);
    }
    None
}
