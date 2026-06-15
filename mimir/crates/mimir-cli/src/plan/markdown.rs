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

pub(super) fn sections_from_proposal(plan: &PlanProposal) -> Vec<PlanSection> {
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
