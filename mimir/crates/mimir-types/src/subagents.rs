//! Typed contracts shared by Mimir's subagent runtime.

use std::fmt::Write as _;

use schemars::JsonSchema;

use serde::{Deserialize, Serialize};

const MAX_OBJECTIVE_CHARS: usize = 4_000;
const MAX_SCOPE_CHARS: usize = 2_000;
const MAX_BRIEF_ITEMS: usize = 32;
const MAX_BRIEF_ITEM_CHARS: usize = 2_000;

const MAX_BRIEF_TOTAL_CHARS: usize = 24_000;
const MAX_REPORT_ITEMS: usize = 128;
const MAX_REPORT_TEXT_CHARS: usize = 8_000;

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

/// Validated result returned by a built-in child.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SubagentReport {
    pub role: SubagentRole,
    pub summary: String,
    pub payload: SubagentReportPayload,
}

impl SubagentReport {
    /// Validates the summary and the payload for the selected role.
    ///
    /// # Errors
    ///
    /// Returns an error if report fields are invalid or the payload does not match the role.
    pub fn validate(&self) -> Result<(), String> {
        validate_text(&self.summary, "summary", MAX_REPORT_TEXT_CHARS)?;
        match (&self.role, &self.payload) {
            (SubagentRole::GeneralPurpose, SubagentReportPayload::Implementation(payload)) => {
                payload.validate()
            }
            (SubagentRole::Explore, SubagentReportPayload::Investigation(payload)) => {
                payload.validate()
            }
            (SubagentRole::Plan, SubagentReportPayload::Planning(payload)) => payload.validate(),
            (SubagentRole::Review, SubagentReportPayload::Review(payload)) => payload.validate(),
            _ => Err("report payload does not match the selected built-in role".to_string()),
        }
    }

    /// Returns the strict model-facing JSON schema for this report's selected role.
    #[must_use]
    pub fn input_schema(role: SubagentRole) -> serde_json::Value {
        let payload = match role {
            SubagentRole::GeneralPurpose => ImplementationReport::schema(),
            SubagentRole::Explore => InvestigationReport::schema(),
            SubagentRole::Plan => PlanningReport::schema(),
            SubagentRole::Review => ReviewReport::schema(),
        };
        serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "role": {"const": role.as_str()},
                "summary": {"type": "string", "minLength": 1, "maxLength": MAX_REPORT_TEXT_CHARS},
                "payload": payload
            },
            "required": ["role", "summary", "payload"]
        })
    }

    /// Renders the canonical human-facing report as field-oriented Markdown.
    #[must_use]
    pub fn render_markdown(&self) -> String {
        let mut markdown = format!("### Summary\n\n{}\n", markdown_text(&self.summary));
        match &self.payload {
            SubagentReportPayload::Implementation(report) => {
                if !report.changes.is_empty() {
                    markdown.push_str("\n### Changes\n\n");
                    for change in &report.changes {
                        let _ = writeln!(
                            markdown,
                            "- {} — {}",
                            code_span(&change.path),
                            markdown_text(&change.summary)
                        );
                    }
                }
                if !report.verification.is_empty() {
                    markdown.push_str("\n### Verification\n\n");
                    for check in &report.verification {
                        let _ = writeln!(
                            markdown,
                            "- **{}:** {}",
                            code_span(&check.command_or_check),
                            markdown_text(&check.outcome)
                        );
                    }
                }
                push_markdown_list(
                    &mut markdown,
                    "Remaining concerns",
                    &report.remaining_concerns,
                );
            }
            SubagentReportPayload::Investigation(report) => {
                markdown.push_str("\n### Findings\n");
                for finding in &report.findings {
                    let confidence = match finding.confidence {
                        FindingConfidence::High => "high",
                        FindingConfidence::Medium => "medium",
                        FindingConfidence::Low => "low",
                    };
                    let _ = writeln!(
                        markdown,
                        "\n#### {}\n\n- **Confidence:** {confidence}\n\n##### Evidence\n",
                        markdown_heading(&finding.claim)
                    );
                    for evidence in &finding.evidence {
                        let _ = writeln!(
                            markdown,
                            "- {} — {}: {}",
                            code_span(&evidence.path),
                            code_span(&evidence.symbol),
                            markdown_text(&evidence.detail)
                        );
                    }
                }
                push_markdown_list(&mut markdown, "Uncertainties", &report.uncertainties);
                push_markdown_list(
                    &mut markdown,
                    "Recommended next steps",
                    &report.recommended_next_steps,
                );
            }
            SubagentReportPayload::Planning(report) => {
                markdown.push_str("\n### Goal\n\n");
                markdown.push_str(&markdown_text(&report.goal));
                markdown.push('\n');
                push_markdown_list(&mut markdown, "Decisions", &report.decisions);
                markdown.push_str("\n### Stages\n");
                for stage in &report.stages {
                    let _ = writeln!(markdown, "\n#### {}\n", markdown_heading(&stage.title));
                    markdown.push_str("**Files**\n");
                    for path in &stage.files {
                        let _ = writeln!(markdown, "- {}", code_span(path));
                    }
                    markdown.push_str("\n**Changes**\n");
                    push_markdown_items(&mut markdown, &stage.changes);
                    markdown.push_str("\n**Verification**\n");
                    push_markdown_items(&mut markdown, &stage.verification);
                }
                push_markdown_list(&mut markdown, "Risks", &report.risks);
                push_markdown_list(&mut markdown, "Open questions", &report.open_questions);
            }
            SubagentReportPayload::Review(report) => {
                let verdict = match report.verdict {
                    ReviewVerdict::Clean => "clean",
                    ReviewVerdict::ChangesRequested => "changes requested",
                    ReviewVerdict::PassWithConcerns => "pass with concerns",
                };
                let _ = write!(markdown, "\n### Verdict\n\n{verdict}\n");
                if !report.findings.is_empty() {
                    markdown.push_str("\n### Findings\n");
                    for finding in &report.findings {
                        let _ = writeln!(
                            markdown,
                            "\n#### {}\n\n- **Severity:** {}\n- **Location:** {} — {}\n- **Impact:** {}\n- **Recommendation:** {}",
                            markdown_heading(&finding.title),
                            finding.severity.as_str(),
                            code_span(&finding.path),
                            code_span(&finding.line_or_symbol),
                            markdown_text(&finding.impact),
                            markdown_text(&finding.recommendation)
                        );
                    }
                }
                push_markdown_list(&mut markdown, "Spec gaps", &report.spec_gaps);
                push_markdown_list(&mut markdown, "Test gaps", &report.test_gaps);
            }
        }
        markdown.trim_end().to_owned()
    }

    /// Renders the canonical model-facing report while preserving every typed field.
    #[must_use]
    pub fn render_xml(&self) -> String {
        let payload = serde_json::to_string(&self.payload).unwrap_or_default();
        format!(
            "<report role=\"{}\"><summary>{}</summary><payload_json>{}</payload_json></report>",
            self.role.as_str(),
            xml_escape(&self.summary),
            xml_escape(&payload)
        )
    }

    /// Returns compact review verdict and highest severity for progress surfaces.
    #[must_use]
    pub fn review_label(&self) -> Option<String> {
        let SubagentReportPayload::Review(review) = &self.payload else {
            return None;
        };
        let verdict = match review.verdict {
            ReviewVerdict::Clean => "clean",

            ReviewVerdict::PassWithConcerns => "pass with concerns",
            ReviewVerdict::ChangesRequested => "changes requested",
        };
        let highest = review.findings.iter().map(|finding| finding.severity).max();
        Some(highest.map_or_else(
            || verdict.to_string(),
            |severity| format!("{verdict}, highest {}", severity.as_str()),
        ))
    }
}

fn markdown_text(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for character in value.chars() {
        match character {
            '\n' => escaped.push_str("\\\n"),
            '\r' => {}
            '\\' | '`' | '*' | '_' | '{' | '}' | '[' | ']' | '(' | ')' | '#' | '+' | '-' | '.'
            | '!' | '|' | '<' | '>' | '~' => {
                escaped.push('\\');
                escaped.push(character);
            }
            _ => escaped.push(character),
        }
    }
    escaped
}

fn markdown_heading(value: &str) -> String {
    markdown_text(&value.split_whitespace().collect::<Vec<_>>().join(" "))
}

fn code_span(value: &str) -> String {
    let value = value.replace(['\r', '\n'], " ");
    let longest = value
        .split(|character| character != '`')
        .map(str::len)
        .max()
        .unwrap_or(0);
    let fence = "`".repeat(longest + 1);
    if value.starts_with(['`', ' ']) || value.ends_with(['`', ' ']) {
        format!("{fence} {value} {fence}")
    } else {
        format!("{fence}{value}{fence}")
    }
}

fn push_markdown_items(markdown: &mut String, items: &[String]) {
    for item in items {
        let _ = writeln!(markdown, "- {}", markdown_text(item));
    }
}

fn push_markdown_list(markdown: &mut String, title: &str, items: &[String]) {
    if items.is_empty() {
        return;
    }
    let _ = write!(markdown, "\n### {title}\n\n");
    push_markdown_items(markdown, items);
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", content = "data", rename_all = "snake_case")]
pub enum SubagentReportPayload {
    Implementation(ImplementationReport),
    Investigation(InvestigationReport),
    Planning(PlanningReport),
    Review(ReviewReport),
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ImplementationReport {
    #[schemars(length(max = MAX_REPORT_ITEMS))]
    pub changes: Vec<ImplementationChange>,
    #[schemars(length(max = MAX_REPORT_ITEMS))]
    pub verification: Vec<VerificationResult>,
    #[serde(default)]
    #[schemars(length(max = MAX_REPORT_ITEMS))]
    pub remaining_concerns: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ImplementationChange {
    #[schemars(length(min = 1, max = MAX_REPORT_TEXT_CHARS))]
    pub path: String,
    #[schemars(length(min = 1, max = MAX_REPORT_TEXT_CHARS))]
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct VerificationResult {
    #[schemars(length(min = 1, max = MAX_REPORT_TEXT_CHARS))]
    pub command_or_check: String,
    #[schemars(length(min = 1, max = MAX_REPORT_TEXT_CHARS))]
    pub outcome: String,
}

impl ImplementationReport {
    fn schema() -> serde_json::Value {
        let mut data = generated_schema::<Self>();
        data["anyOf"] = serde_json::json!([
            {
                "properties": {
                    "changes": {"minItems": 1},
                    "verification": {},
                    "remaining_concerns": {}
                },
                "required": ["changes"]
            },
            {
                "properties": {
                    "changes": {},
                    "verification": {"minItems": 1},
                    "remaining_concerns": {}
                },
                "required": ["verification"]
            }
        ]);
        tagged_payload_schema("implementation", data)
    }

    fn validate(&self) -> Result<(), String> {
        validate_len(&self.changes, "changes")?;
        validate_len(&self.verification, "verification")?;
        if self.changes.is_empty() && self.verification.is_empty() {
            return Err(
                "implementation report must include a change or verification result".to_string(),
            );
        }
        for change in &self.changes {
            validate_repo_path(&change.path, "changes.path")?;
            validate_text(&change.summary, "changes.summary", MAX_REPORT_TEXT_CHARS)?;
        }
        for check in &self.verification {
            validate_text(
                &check.command_or_check,
                "verification.command_or_check",
                MAX_REPORT_TEXT_CHARS,
            )?;
            validate_text(
                &check.outcome,
                "verification.outcome",
                MAX_REPORT_TEXT_CHARS,
            )?;
        }
        validate_text_items(&self.remaining_concerns, "remaining_concerns")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct InvestigationReport {
    #[schemars(length(min = 1, max = MAX_REPORT_ITEMS))]
    pub findings: Vec<InvestigationFinding>,
    #[serde(default)]
    #[schemars(length(max = MAX_REPORT_ITEMS))]
    pub uncertainties: Vec<String>,
    #[serde(default)]
    #[schemars(length(max = MAX_REPORT_ITEMS))]
    pub recommended_next_steps: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct InvestigationFinding {
    #[schemars(length(min = 1, max = MAX_REPORT_TEXT_CHARS))]
    pub claim: String,
    #[schemars(length(min = 1, max = MAX_REPORT_ITEMS))]
    pub evidence: Vec<SubagentEvidence>,
    pub confidence: FindingConfidence,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SubagentEvidence {
    #[schemars(length(min = 1, max = MAX_REPORT_TEXT_CHARS))]
    pub path: String,
    #[schemars(length(min = 1, max = MAX_REPORT_TEXT_CHARS))]
    pub symbol: String,
    #[schemars(length(min = 1, max = MAX_REPORT_TEXT_CHARS))]
    pub detail: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FindingConfidence {
    High,
    Medium,
    Low,
}

impl InvestigationReport {
    fn schema() -> serde_json::Value {
        tagged_payload_schema("investigation", generated_schema::<Self>())
    }

    fn validate(&self) -> Result<(), String> {
        validate_nonempty_len(&self.findings, "findings")?;
        for finding in &self.findings {
            validate_text(&finding.claim, "findings.claim", MAX_REPORT_TEXT_CHARS)?;
            validate_nonempty_len(&finding.evidence, "findings.evidence")?;
            for evidence in &finding.evidence {
                validate_repo_path(&evidence.path, "findings.evidence.path")?;
                validate_text(
                    &evidence.symbol,
                    "findings.evidence.symbol",
                    MAX_REPORT_TEXT_CHARS,
                )?;
                validate_text(
                    &evidence.detail,
                    "findings.evidence.detail",
                    MAX_REPORT_TEXT_CHARS,
                )?;
            }
        }
        validate_text_items(&self.uncertainties, "uncertainties")?;
        validate_text_items(&self.recommended_next_steps, "recommended_next_steps")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PlanningReport {
    #[schemars(length(min = 1, max = MAX_REPORT_TEXT_CHARS))]
    pub goal: String,
    #[serde(default)]
    #[schemars(length(max = MAX_REPORT_ITEMS))]
    pub decisions: Vec<String>,
    #[schemars(length(min = 1, max = MAX_REPORT_ITEMS))]
    pub stages: Vec<PlanningStage>,
    #[serde(default)]
    #[schemars(length(max = MAX_REPORT_ITEMS))]
    pub risks: Vec<String>,
    #[serde(default)]
    #[schemars(length(max = MAX_REPORT_ITEMS))]
    pub open_questions: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PlanningStage {
    #[schemars(length(min = 1, max = MAX_REPORT_TEXT_CHARS))]
    pub title: String,
    #[schemars(length(min = 1, max = MAX_REPORT_ITEMS))]
    pub files: Vec<String>,
    #[schemars(length(min = 1, max = MAX_REPORT_ITEMS))]
    pub changes: Vec<String>,
    #[schemars(length(min = 1, max = MAX_REPORT_ITEMS))]
    pub verification: Vec<String>,
}

impl PlanningReport {
    fn schema() -> serde_json::Value {
        tagged_payload_schema("planning", generated_schema::<Self>())
    }

    fn validate(&self) -> Result<(), String> {
        validate_text(&self.goal, "goal", MAX_REPORT_TEXT_CHARS)?;
        validate_nonempty_len(&self.stages, "stages")?;
        validate_text_items(&self.decisions, "decisions")?;
        validate_text_items(&self.risks, "risks")?;
        validate_text_items(&self.open_questions, "open_questions")?;
        for stage in &self.stages {
            validate_text(&stage.title, "stages.title", MAX_REPORT_TEXT_CHARS)?;
            validate_nonempty_len(&stage.files, "stages.files")?;
            for path in &stage.files {
                validate_repo_path(path, "stages.files")?;
            }
            validate_nonempty_text_items(&stage.changes, "stages.changes")?;
            validate_nonempty_text_items(&stage.verification, "stages.verification")?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ReviewReport {
    pub verdict: ReviewVerdict,
    #[serde(default)]
    #[schemars(length(max = MAX_REPORT_ITEMS))]
    pub findings: Vec<ReviewFinding>,
    #[serde(default)]
    #[schemars(length(max = MAX_REPORT_ITEMS))]
    pub spec_gaps: Vec<String>,
    #[serde(default)]
    #[schemars(length(max = MAX_REPORT_ITEMS))]
    pub test_gaps: Vec<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReviewVerdict {
    Clean,
    ChangesRequested,

    PassWithConcerns,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ReviewFinding {
    pub severity: ReviewSeverity,
    #[schemars(length(min = 1, max = MAX_REPORT_TEXT_CHARS))]
    pub title: String,
    #[schemars(length(min = 1, max = MAX_REPORT_TEXT_CHARS))]
    pub path: String,
    #[schemars(length(min = 1, max = MAX_REPORT_TEXT_CHARS))]
    pub line_or_symbol: String,
    #[schemars(length(min = 1, max = MAX_REPORT_TEXT_CHARS))]
    pub impact: String,
    #[schemars(length(min = 1, max = MAX_REPORT_TEXT_CHARS))]
    pub recommendation: String,
}

#[derive(
    Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq, PartialOrd, Ord,
)]
#[serde(rename_all = "snake_case")]
pub enum ReviewSeverity {
    Low,
    Medium,
    High,
    Critical,
}

impl ReviewSeverity {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Critical => "critical",
        }
    }
}

impl ReviewReport {
    fn schema() -> serde_json::Value {
        let mut data = generated_schema::<Self>();
        data["oneOf"] = serde_json::json!([
            {
                "properties": {
                    "verdict": {"const": "clean"},
                    "findings": {"maxItems": 0},
                    "specGaps": {"maxItems": 0},
                    "testGaps": {"maxItems": 0}
                }
            },
            {
                "properties": {
                    "verdict": {"const": "pass_with_concerns"},
                    "findings": {"minItems": 1}
                },
                "required": ["findings"]
            },

            {
                "properties": {
                    "verdict": {"const": "changes_requested"},
                    "findings": {"minItems": 1}
                },
                "required": ["findings"]
            }
        ]);
        tagged_payload_schema("review", data)
    }

    fn validate(&self) -> Result<(), String> {
        validate_len(&self.findings, "findings")?;
        if self.verdict == ReviewVerdict::Clean
            && (!self.findings.is_empty()
                || !self.spec_gaps.is_empty()
                || !self.test_gaps.is_empty())
        {
            return Err("a clean review cannot contain findings or gaps".to_string());
        }
        if self.verdict == ReviewVerdict::PassWithConcerns && self.findings.is_empty() {
            return Err("pass_with_concerns requires at least one finding".to_string());
        }

        if self.verdict == ReviewVerdict::ChangesRequested && self.findings.is_empty() {
            return Err("changes_requested requires at least one finding".to_string());
        }
        for finding in &self.findings {
            validate_text(&finding.title, "findings.title", MAX_REPORT_TEXT_CHARS)?;
            validate_repo_path(&finding.path, "findings.path")?;
            validate_text(
                &finding.line_or_symbol,
                "findings.line_or_symbol",
                MAX_REPORT_TEXT_CHARS,
            )?;
            validate_text(&finding.impact, "findings.impact", MAX_REPORT_TEXT_CHARS)?;
            validate_text(
                &finding.recommendation,
                "findings.recommendation",
                MAX_REPORT_TEXT_CHARS,
            )?;
        }
        validate_text_items(&self.spec_gaps, "spec_gaps")?;
        validate_text_items(&self.test_gaps, "test_gaps")
    }
}
fn generated_schema<T: JsonSchema>() -> serde_json::Value {
    let generator = schemars::generate::SchemaSettings::draft07()
        .with(|settings| settings.inline_subschemas = true)
        .into_generator();
    serde_json::to_value(generator.into_root_schema_for::<T>())
        .expect("generated subagent report schema must serialize")
}

fn tagged_payload_schema(kind: &str, data: serde_json::Value) -> serde_json::Value {
    let mut schema = serde_json::json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {"kind": {"const": kind}},
        "required": ["kind", "data"]
    });
    schema["properties"]["data"] = data;
    schema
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

fn validate_len<T>(values: &[T], field: &str) -> Result<(), String> {
    if values.len() > MAX_REPORT_ITEMS {
        Err(format!("{field} exceeds the {MAX_REPORT_ITEMS}-item limit"))
    } else {
        Ok(())
    }
}

fn validate_nonempty_len<T>(values: &[T], field: &str) -> Result<(), String> {
    if values.is_empty() {
        return Err(format!("{field} must not be empty"));
    }
    validate_len(values, field)
}

fn validate_text_items(values: &[String], field: &str) -> Result<(), String> {
    validate_len(values, field)?;
    for value in values {
        validate_text(value, field, MAX_REPORT_TEXT_CHARS)?;
    }
    Ok(())
}

fn validate_nonempty_text_items(values: &[String], field: &str) -> Result<(), String> {
    validate_nonempty_len(values, field)?;
    validate_text_items(values, field)
}

fn validate_repo_path(path: &str, field: &str) -> Result<(), String> {
    let path = path.trim();
    validate_text(path, field, MAX_REPORT_TEXT_CHARS)?;
    let candidate = std::path::Path::new(path);
    if candidate.is_absolute()
        || candidate.components().any(|part| {
            matches!(
                part,
                std::path::Component::ParentDir
                    | std::path::Component::RootDir
                    | std::path::Component::Prefix(_)
            )
        })
    {
        return Err(format!("{field} must be repository-relative"));
    }
    Ok(())
}
fn xml_escape(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brief_normalization_rejects_empty_objective_and_drops_empty_optionals() {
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
    fn clean_review_cannot_hide_findings_or_gaps() {
        let mut report = SubagentReport {
            role: SubagentRole::Review,
            summary: "review complete".to_string(),
            payload: SubagentReportPayload::Review(ReviewReport {
                verdict: ReviewVerdict::Clean,
                findings: vec![ReviewFinding {
                    severity: ReviewSeverity::High,
                    title: "broken".to_string(),
                    path: "src/lib.rs".to_string(),
                    line_or_symbol: "run".to_string(),
                    impact: "fails requests".to_string(),
                    recommendation: "fix it".to_string(),
                }],
                spec_gaps: Vec::new(),
                test_gaps: Vec::new(),
            }),
        };
        assert!(report.validate().is_err());

        let SubagentReportPayload::Review(review) = &mut report.payload else {
            unreachable!("review payload")
        };
        review.findings.clear();
        review
            .spec_gaps
            .push("missing lifecycle behavior".to_string());
        assert!(report.validate().is_err());

        let SubagentReportPayload::Review(review) = &mut report.payload else {
            unreachable!("review payload")
        };
        review.spec_gaps.clear();
        review.test_gaps.push("missing deadline test".to_string());
        assert!(report.validate().is_err());
    }

    #[test]
    fn report_validation_rejects_role_mismatch_empty_implementation_and_unsafe_paths() {
        let empty = SubagentReport {
            role: SubagentRole::GeneralPurpose,
            summary: "nothing changed".to_string(),
            payload: SubagentReportPayload::Implementation(ImplementationReport {
                changes: Vec::new(),
                verification: Vec::new(),
                remaining_concerns: Vec::new(),
            }),
        };
        assert!(
            empty
                .validate()
                .unwrap_err()
                .contains("change or verification")
        );

        let mismatch = SubagentReport {
            role: SubagentRole::Explore,
            summary: "wrong payload".to_string(),
            payload: SubagentReportPayload::Implementation(ImplementationReport {
                changes: vec![ImplementationChange {
                    path: "src/lib.rs".to_string(),
                    summary: "updated".to_string(),
                }],
                verification: Vec::new(),
                remaining_concerns: Vec::new(),
            }),
        };
        assert!(mismatch.validate().unwrap_err().contains("does not match"));

        let unsafe_path = SubagentReport {
            role: SubagentRole::GeneralPurpose,
            summary: "changed parser".to_string(),
            payload: SubagentReportPayload::Implementation(ImplementationReport {
                changes: vec![ImplementationChange {
                    path: "../outside.rs".to_string(),
                    summary: "updated".to_string(),
                }],
                verification: Vec::new(),
                remaining_concerns: Vec::new(),
            }),
        };
        assert!(
            unsafe_path
                .validate()
                .unwrap_err()
                .contains("repository-relative")
        );
    }

    #[test]
    fn generated_payload_schemas_enforce_semantic_collection_constraints() {
        let implementation = SubagentReport::input_schema(SubagentRole::GeneralPurpose);
        assert!(implementation["properties"]["payload"]["properties"]["data"]["anyOf"].is_array());

        let investigation = SubagentReport::input_schema(SubagentRole::Explore);
        let findings =
            &investigation["properties"]["payload"]["properties"]["data"]["properties"]["findings"];
        assert_eq!(findings["minItems"], 1);
        assert_eq!(findings["items"]["properties"]["evidence"]["minItems"], 1);

        let planning = SubagentReport::input_schema(SubagentRole::Plan);
        let stages =
            &planning["properties"]["payload"]["properties"]["data"]["properties"]["stages"];
        assert_eq!(stages["minItems"], 1);
        assert_eq!(stages["items"]["properties"]["files"]["minItems"], 1);
        assert_eq!(stages["items"]["properties"]["changes"]["minItems"], 1);
        assert_eq!(stages["items"]["properties"]["verification"]["minItems"], 1);

        let review = SubagentReport::input_schema(SubagentRole::Review);
        assert!(review["properties"]["payload"]["properties"]["data"]["oneOf"].is_array());
    }

    #[test]
    fn report_and_brief_serde_round_trip_and_bounds_are_enforced() {
        let report = SubagentReport {
            role: SubagentRole::Plan,
            summary: "implementation plan".to_string(),
            payload: SubagentReportPayload::Planning(PlanningReport {
                goal: "ship parser".to_string(),
                decisions: vec!["reuse lexer".to_string()],
                stages: vec![PlanningStage {
                    title: "Implement".to_string(),
                    files: vec!["src/parser.rs".to_string()],
                    changes: vec!["replace parser".to_string()],
                    verification: vec!["cargo test".to_string()],
                }],
                risks: Vec::new(),
                open_questions: Vec::new(),
            }),
        };
        let value = serde_json::to_value(&report).expect("serialize report");
        let decoded: SubagentReport = serde_json::from_value(value).expect("deserialize report");
        assert_eq!(decoded, report);
        decoded.validate().expect("round-tripped report validates");

        let oversized = SubagentBrief {
            objective: "ship".to_string(),
            scope: None,
            known_findings: vec!["finding".to_string(); MAX_BRIEF_ITEMS + 1],
            constraints: Vec::new(),
            acceptance_criteria: Vec::new(),
            verification: Vec::new(),
        };
        assert!(oversized.normalize().unwrap_err().contains("item limit"));

        let aggregate = SubagentBrief {
            objective: "ship".to_string(),
            scope: None,
            known_findings: vec!["x".repeat(MAX_BRIEF_ITEM_CHARS); 4],
            constraints: vec!["x".repeat(MAX_BRIEF_ITEM_CHARS); 4],
            acceptance_criteria: vec!["x".repeat(MAX_BRIEF_ITEM_CHARS); 4],
            verification: vec!["x".repeat(MAX_BRIEF_ITEM_CHARS); 4],
        };
        assert!(aggregate.normalize().unwrap_err().contains("aggregate"));
        assert!(
            serde_json::from_value::<SubagentBrief>(serde_json::json!({
                "objective": "ship",
                "unknown": true
            }))
            .is_err()
        );
    }
    fn report(value: serde_json::Value) -> SubagentReport {
        serde_json::from_value(value).expect("valid report fixture")
    }

    #[test]
    fn reports_render_readable_field_markdown_for_every_role() {
        let fixtures = [
            (
                report(serde_json::json!({
                    "role": "general-purpose",
                    "summary": "Implemented the parser",
                    "payload": {"kind": "implementation", "data": {
                        "changes": [{"path": "src/lib.rs", "summary": "Added parsing"}],
                        "verification": [{"command_or_check": "cargo test", "outcome": "passed"}],
                        "remaining_concerns": ["None"]
                    }}
                })),
                [
                    "### Summary",
                    "### Changes",
                    "`src/lib.rs`",
                    "### Verification",
                ]
                .as_slice(),
            ),
            (
                report(serde_json::json!({
                    "role": "explore",
                    "summary": "Found the owner",
                    "payload": {"kind": "investigation", "data": {
                        "findings": [{"claim": "ACP owns output", "evidence": [{"path": "src/acp.rs", "symbol": "finish", "detail": "Emits content"}], "confidence": "high"}],
                        "uncertainties": ["Older clients"],
                        "recommended_next_steps": ["Add coverage"]
                    }}
                })),
                [
                    "### Findings",
                    "#### ACP owns output",
                    "**Confidence:** high",
                    "##### Evidence",
                ]
                .as_slice(),
            ),
            (
                report(serde_json::json!({
                    "role": "plan",
                    "summary": "Planned the change",
                    "payload": {"kind": "planning", "data": {
                        "goal": "Ship semantic output",
                        "decisions": ["Use ACP metadata"],
                        "stages": [{"title": "Protocol", "files": ["src/acp.rs"], "changes": ["Add marker"], "verification": ["Run tests"]}],
                        "risks": ["Client support"],
                        "open_questions": ["None"]
                    }}
                })),
                ["### Goal", "### Stages", "#### Protocol", "**Files**"].as_slice(),
            ),
            (
                report(serde_json::json!({
                    "role": "review",
                    "summary": "Review found an issue",
                    "payload": {"kind": "review", "data": {
                        "verdict": "changes_requested",
                        "findings": [{"severity": "high", "title": "Output replaced", "path": "src/acp.rs", "line_or_symbol": "finish", "impact": "Hides diagnostics", "recommendation": "Keep result"}],
                        "spec_gaps": ["Failure behavior"],
                        "test_gaps": ["Failed report"]
                    }}
                })),
                [
                    "### Verdict",
                    "changes requested",
                    "### Findings",
                    "**Severity:** high",
                ]
                .as_slice(),
            ),
        ];

        for (report, expected) in fixtures {
            report.validate().expect("fixture validates");
            let markdown = report.render_markdown();
            for needle in expected {
                assert!(
                    markdown.contains(needle),
                    "missing {needle:?} in {markdown}"
                );
            }
            assert!(!markdown.contains("```json"), "{markdown}");
            assert!(!markdown.contains("{\n"), "{markdown}");
        }
    }

    #[test]
    fn report_markdown_escapes_prose_and_uses_safe_dynamic_code_spans() {
        let report = report(serde_json::json!({
            "role": "review",
            "summary": "Literal **bold** [link](https://example.com)\nsecond line",
            "payload": {"kind": "review", "data": {
                "verdict": "changes_requested",
                "findings": [{
                    "severity": "critical",
                    "title": "Heading #1 *literal*",
                    "path": "src/`odd`.rs",
                    "line_or_symbol": "call``site",
                    "impact": "Do not parse _markup_\nnext line",
                    "recommendation": "Keep <tags> literal"
                }],
                "spec_gaps": [],
                "test_gaps": []
            }}
        }));

        let markdown = report.render_markdown();
        assert!(
            markdown.contains(
                "Literal \\*\\*bold\\*\\* \\[link\\]\\(https://example\\.com\\)\\\nsecond line"
            ),
            "{markdown}"
        );
        assert!(!markdown.contains("<br>"), "{markdown}");
        assert!(
            markdown.contains(r"#### Heading \#1 \*literal\*"),
            "{markdown}"
        );
        assert!(markdown.contains("``src/`odd`.rs``"), "{markdown}");
        assert!(markdown.contains("```call``site```"), "{markdown}");
        assert!(
            markdown.contains("Do not parse \\_markup\\_\\\nnext line"),
            "{markdown}"
        );
        assert!(markdown.contains(r"Keep \<tags\> literal"), "{markdown}");
    }

    #[test]
    fn report_markdown_escapes_tilde_fence_lines() {
        let report = report(serde_json::json!({
            "role": "review",
            "summary": "Before\n~~~rust\nfake heading\n~~~\nAfter",
            "payload": {"kind": "review", "data": {
                "verdict": "clean",
                "findings": [],
                "spec_gaps": [],
                "test_gaps": []
            }}
        }));

        let markdown = report.render_markdown();
        assert!(markdown.contains(r"\~\~\~rust"), "{markdown}");
        assert!(markdown.contains(r"\~\~\~"), "{markdown}");
        assert!(
            !markdown
                .lines()
                .any(|line| line.trim_start().starts_with("~~~")),
            "{markdown}"
        );
        assert!(markdown.contains("\n### Verdict\n"), "{markdown}");
    }

    #[test]
    fn investigation_evidence_is_subordinate_to_each_finding() {
        let report = report(serde_json::json!({
            "role": "explore",
            "summary": "Two findings",
            "payload": {"kind": "investigation", "data": {
                "findings": [
                    {
                        "claim": "First finding",
                        "evidence": [{"path": "src/first.rs", "symbol": "first", "detail": "First evidence"}],
                        "confidence": "high"
                    },
                    {
                        "claim": "Second finding",
                        "evidence": [{"path": "src/second.rs", "symbol": "second", "detail": "Second evidence"}],
                        "confidence": "medium"
                    }
                ],
                "uncertainties": [],
                "recommended_next_steps": []
            }}
        }));

        let markdown = report.render_markdown();
        let headings = markdown
            .lines()
            .filter(|line| line.starts_with('#'))
            .collect::<Vec<_>>();
        assert_eq!(
            headings,
            [
                "### Summary",
                "### Findings",
                "#### First finding",
                "##### Evidence",
                "#### Second finding",
                "##### Evidence",
            ],
            "{markdown}"
        );
    }
}
