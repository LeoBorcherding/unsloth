use cersei_types::{CerseiError, Result};

use super::{
    MAX_MEMORY_VALUE_BYTES,
    types::{MemoryScope, MemoryWriteRequest, ProjectIdentity},
};

pub(super) fn normalize_memory_request(
    mut request: MemoryWriteRequest,
) -> Result<MemoryWriteRequest> {
    request.key = request.key.trim().to_lowercase();
    request.value = request.value.trim().to_string();
    validate_key(&request.key)?;
    validate_memory_value(&request.value)?;
    if request.scope == MemoryScope::Global {
        request.project = None;
    }
    Ok(request)
}

pub(super) fn validate_key(key: &str) -> Result<()> {
    if key.is_empty() || key.len() > 160 {
        return Err(CerseiError::Config(
            "memory key must be 1-160 characters".to_string(),
        ));
    }
    if !key
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-'))
    {
        return Err(CerseiError::Config(
            "memory key may only contain letters, digits, dot, underscore, or dash".to_string(),
        ));
    }
    Ok(())
}

pub(super) fn validate_memory_value(value: &str) -> Result<()> {
    if value.is_empty() || value.len() > MAX_MEMORY_VALUE_BYTES {
        return Err(CerseiError::Config(
            "memory value must be 1-1000 bytes".to_string(),
        ));
    }
    Ok(())
}

pub(super) fn project_id_for_write(
    scope: MemoryScope,
    project: Option<&ProjectIdentity>,
) -> Result<String> {
    match (scope, project) {
        (MemoryScope::Global, _) => Ok(String::new()),
        (MemoryScope::Project, Some(project)) => Ok(project.project_id.clone()),
        (MemoryScope::Project, None) => Err(CerseiError::Config(
            "project-scoped memory requires a project identity".to_string(),
        )),
    }
}

pub(super) fn privacy_rejection(text: &str) -> Option<String> {
    let lower = text.to_ascii_lowercase();
    let direct_secret_markers = [
        "-----begin ",
        "aws_secret_access_key=",
        "api_key=",
        "apikey=",
        "password=",
        "authorization: bearer ",
        "ghp_",
        "xoxb-",
    ];
    if direct_secret_markers
        .iter()
        .any(|marker| lower.contains(marker))
    {
        return Some("memory appears to contain a secret or credential".to_string());
    }

    if lower
        .split_ascii_whitespace()
        .any(|token| token.starts_with("sk-") && token.len() >= 24)
    {
        return Some("memory appears to contain a secret or credential".to_string());
    }
    if text.lines().count() > 20 {
        return Some("memory is too large and resembles raw file content".to_string());
    }
    None
}
