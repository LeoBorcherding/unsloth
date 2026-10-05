//! Typed contracts shared by Mimir's subagent runtime.

use serde::{Deserialize, Serialize};

const MAX_OBJECTIVE_CHARS: usize = 4_000;
const MAX_SCOPE_CHARS: usize = 2_000;
const MAX_BRIEF_ITEMS: usize = 32;
const MAX_BRIEF_ITEM_CHARS: usize = 2_000;

const MAX_BRIEF_TOTAL_CHARS: usize = 24_000;

/// A structured assignment supplied to a child agent.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SubagentBrief {
    pub objective: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub known_findings: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constraints: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub acceptance_criteria: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub verification: Vec<String>,
}

impl SubagentBrief {
    /// Trims empty optional values and validates the bounded launch contract.
    ///
    /// # Errors
    ///
    /// Returns an error if the normalized delegation brief fails validation.
    pub fn normalize(mut self) -> Result<Self, String> {
        self.objective =
            normalize_required(self.objective, "brief.objective", MAX_OBJECTIVE_CHARS)?;
        self.scope = normalize_optional(self.scope, "brief.scope", MAX_SCOPE_CHARS)?;
        normalize_items(&mut self.known_findings, "brief.known_findings")?;
        normalize_items(&mut self.constraints, "brief.constraints")?;
        normalize_items(&mut self.acceptance_criteria, "brief.acceptance_criteria")?;
        normalize_items(&mut self.verification, "brief.verification")?;
        let total = self.objective.chars().count()
            + self
                .scope
                .as_deref()
                .map_or(0, |value| value.chars().count())
            + self
                .known_findings
                .iter()
                .chain(&self.constraints)
                .chain(&self.acceptance_criteria)
                .chain(&self.verification)
                .map(|value| value.chars().count())
                .sum::<usize>();
        if total > MAX_BRIEF_TOTAL_CHARS {
            return Err(format!(
                "brief exceeds the aggregate {MAX_BRIEF_TOTAL_CHARS}-character limit"
            ));
        }
        Ok(self)
    }
}

/// Fixed identities for Mimir's built-in child roles.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "kebab-case")]
pub enum SubagentRole {
    GeneralPurpose,
    Explore,
    Plan,
    Review,
}

impl SubagentRole {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GeneralPurpose => "general-purpose",
            Self::Explore => "explore",
            Self::Plan => "plan",
            Self::Review => "review",
        }
    }
}

fn normalize_required(value: String, field: &str, max: usize) -> Result<String, String> {
    let trimmed = value.trim();
    validate_text(trimmed, field, max)?;
    if trimmed.len() == value.len() {
        Ok(value)
    } else {
        Ok(trimmed.to_owned())
    }
}

fn normalize_optional(
    value: Option<String>,
    field: &str,
    max: usize,
) -> Result<Option<String>, String> {
    value
        .filter(|value| !value.trim().is_empty())
        .map(|value| normalize_required(value, field, max))
        .transpose()
}

fn normalize_items(values: &mut Vec<String>, field: &str) -> Result<(), String> {
    *values = values
        .iter()
        .map(|value| value.trim())
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .collect();
    if values.len() > MAX_BRIEF_ITEMS {
        return Err(format!("{field} exceeds the {MAX_BRIEF_ITEMS}-item limit"));
    }
    for value in values.iter() {
        validate_text(value, field, MAX_BRIEF_ITEM_CHARS)?;
    }
    Ok(())
}

fn validate_text(value: &str, field: &str, max: usize) -> Result<(), String> {
    if !value.chars().any(char::is_alphanumeric) {
        return Err(format!("{field} must contain meaningful text"));
    }
    if value.chars().count() > max {
        return Err(format!("{field} exceeds the {max}-character limit"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brief_normalization_trims_objective_and_drops_empty_scope_and_findings() {
        let brief = SubagentBrief {
            objective: " ship parser ".to_string(),
            scope: Some("  ".to_string()),
            known_findings: vec![" ".to_string(), "parser is shared".to_string()],
            constraints: Vec::new(),
            acceptance_criteria: Vec::new(),
            verification: Vec::new(),
        }
        .normalize()
        .expect("valid brief");
        assert_eq!(brief.objective, "ship parser");
        assert_eq!(brief.scope, None);
        assert_eq!(brief.known_findings, ["parser is shared"]);
    }

    #[test]
    fn brief_round_trip_and_bounds_are_enforced() {
        let brief = SubagentBrief {
            objective: "ship".to_string(),
            scope: None,
            known_findings: Vec::new(),
            constraints: Vec::new(),
            acceptance_criteria: Vec::new(),
            verification: Vec::new(),
        };
        let value = serde_json::to_value(&brief).expect("serialize brief");
        assert_eq!(
            serde_json::from_value::<SubagentBrief>(value).unwrap(),
            brief
        );
        let mut oversized = brief.clone();
        oversized.known_findings = vec!["finding".to_string(); MAX_BRIEF_ITEMS + 1];
        assert!(oversized.normalize().unwrap_err().contains("item limit"));
        let mut aggregate = brief.clone();
        aggregate.known_findings = vec!["x".repeat(MAX_BRIEF_ITEM_CHARS); 4];
        aggregate.constraints = aggregate.known_findings.clone();
        aggregate.acceptance_criteria = aggregate.known_findings.clone();
        aggregate.verification = aggregate.known_findings.clone();
        assert!(aggregate.normalize().unwrap_err().contains("aggregate"));
        let mut empty = brief;
        empty.objective.clear();
        assert!(empty.normalize().is_err());
        assert!(
            serde_json::from_value::<SubagentBrief>(serde_json::json!({
                "objective": "ship", "unknown": true
            }))
            .is_err()
        );
    }
}
