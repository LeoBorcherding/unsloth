//! Source-bound MCP edits. Persistence never receives expanded transport values.
use std::{fmt, io, path::Path};

use serde_json::{Map, Value};

use super::{
    inventory::{McpConfigInventory, McpConfigScope, merge_definition},
    parse::{parse_server, validate_server_name},
    redaction,
};
use crate::config::DocumentSnapshot;

/// A secret-safe form draft with an exact target document revision. Only
/// `masked_json` is renderable. Caller-provided replacement secrets are never
/// echoed by this API, including validation and persistence failures.
#[derive(Clone)]
pub(crate) struct McpEdit {
    document: DocumentSnapshot,
    name: String,
    scope: McpConfigScope,
    inherited: Vec<DocumentSnapshot>,
    masked: Value,
}

impl fmt::Debug for McpEdit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("McpEdit")
            .field("document", &self.document)
            .field("name", &self.name)
            .field("scope", &self.scope)
            .finish_non_exhaustive()
    }
}

impl McpConfigInventory {
    /// Recheck the selected raw record before capturing an edit revision. An
    /// index is only meaningful in this inventory; session servers have no disk
    /// record and cannot be passed to this API.
    pub(crate) fn begin_edit(
        &self,
        entry: usize,
        project_trusted: bool,
    ) -> Result<McpEdit, String> {
        let entry = self
            .entries
            .get(entry)
            .ok_or("MCP source record no longer exists; refresh the inventory")?;
        let draft = self.edit_at(entry.document, &entry.name, project_trusted)?;
        if draft.original() != Some(&entry.raw) {
            return Err(stale_error());
        }
        Ok(draft)
    }

    /// Create a definition or an override of an inherited name. Global targets
    /// `agent_dir/mcp.json`; Workspace targets `.mimir/mcp.json`. Never overwrites
    /// an existing record: use `begin_edit` on that record instead.
    pub(crate) fn begin_add(
        &self,
        scope: McpConfigScope,
        name: &str,
        project_trusted: bool,
    ) -> Result<McpEdit, String> {
        validate_server_name(name)?;
        let document = self
            .documents
            .iter()
            .rposition(|document| document.scope == scope)
            .ok_or("MCP configuration scope is unavailable")?;
        let draft = self.edit_at(document, name, project_trusted)?;
        if draft.original().is_some() {
            return Err(
                "An MCP definition already exists in the selected source; edit it instead".into(),
            );
        }
        Ok(draft)
    }

    fn edit_at(&self, index: usize, name: &str, project_trusted: bool) -> Result<McpEdit, String> {
        let target = self
            .documents
            .get(index)
            .ok_or("MCP configuration source is unavailable")?;
        writable(target.scope, target.trusted && project_trusted)?;
        let document = read(&target.path)?;
        entries(document.value())?;
        let inherited = self.documents[..index]
            .iter()
            .filter(|document| document.trusted)
            .map(|document| read(&document.path))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(McpEdit::new(
            document,
            name.to_owned(),
            target.scope,
            inherited,
        ))
    }
}

impl McpEdit {
    fn new(
        document: DocumentSnapshot,
        name: String,
        scope: McpConfigScope,
        inherited: Vec<DocumentSnapshot>,
    ) -> Self {
        let raw = document
            .value()
            .get("mcpServers")
            .and_then(|entries| entries.get(&name))
            .cloned()
            .unwrap_or_else(|| Value::Object(Map::new()));
        Self {
            document,
            name,
            scope,
            inherited,
            masked: redaction::mask(&raw),
        }
    }

    /// Markers are opaque and bound to their original JSON positions. Preserve
    /// them to keep existing values; replace a marker with a literal to change
    /// that value. Deleting a key deletes that source field, allowing inheritance.
    pub(crate) fn masked_json(&self) -> String {
        serde_json::to_string_pretty(&self.masked).expect("JSON values serialize")
    }

    pub(crate) fn save(&self, text: &str, project_trusted: bool) -> Result<Self, String> {
        writable(self.scope, project_trusted)?;
        let edited = serde_json::from_str(text).map_err(|error| {
            format!(
                "Invalid MCP JSON at line {}, column {}",
                error.line(),
                error.column()
            )
        })?;
        let restored = redaction::restore(edited, Some(&self.masked), self.original())?;
        self.validate(&restored)?;
        self.write(Some(restored), project_trusted)
    }

    /// Disabling does not require a usable transport. Enabling validates the
    /// cumulative definition at this source. Null tombstones become explicit
    /// enable/disable overrides; inherited fields are not copied to disk.
    pub(crate) fn set_enabled(&self, enabled: bool, project_trusted: bool) -> Result<Self, String> {
        writable(self.scope, project_trusted)?;
        let mut raw = match self.original() {
            Some(Value::Object(fields)) => fields.clone(),
            None | Some(Value::Null) => Map::new(),
            Some(_) => return Err("Repair the invalid MCP definition before toggling it".into()),
        };
        raw.insert("enabled".into(), Value::Bool(enabled));
        let raw = Value::Object(raw);
        if enabled {
            self.validate(&raw)?;
        }
        self.write(Some(raw), project_trusted)
    }

    /// Remove only this source definition. A lower-priority definition may become
    /// effective again. This does not delete or modify any inherited source.
    pub(crate) fn remove(&self, project_trusted: bool) -> Result<Self, String> {
        if self.original().is_none() {
            return Err("No MCP definition exists in this source".into());
        }
        self.write(None, project_trusted)
    }

    fn original(&self) -> Option<&Value> {
        self.document
            .value()
            .get("mcpServers")
            .and_then(|entries| entries.get(&self.name))
    }

    fn validate(&self, raw: &Value) -> Result<(), String> {
        validate_server_name(&self.name)?;
        if raw.is_null() {
            return Ok(());
        }
        if !raw.is_object() {
            return Err("MCP definition must be an object or null".into());
        }
        let mut merged = Map::new();
        for document in &self.inherited {
            if let Some(value) =
                entries(document.value())?.and_then(|entries| entries.get(&self.name))
            {
                merge_definition(&mut merged, value);
            }
        }
        merge_definition(&mut merged, raw);
        parse_server(&self.name, &merged, &mut Vec::new()).map(|_| ()).map_err(|_| {
            "Invalid MCP definition; check transport fields, timeouts, and environment references (values redacted)".into()
        })
    }

    fn write(&self, raw: Option<Value>, project_trusted: bool) -> Result<Self, String> {
        writable(self.scope, project_trusted)?;
        // Inherited fields were used for validation, so refuse a draft whose
        // lower-priority semantic inputs changed while the form was open.
        for inherited in &self.inherited {
            if read(inherited.path())?.value() != inherited.value() {
                return Err(stale_error());
            }
        }
        let document = self
            .document
            .update(|root| {
                if !root.contains_key("mcpServers") {
                    root.insert("mcpServers".into(), Value::Object(Map::new()));
                }
                let entries = root
                    .get_mut("mcpServers")
                    .and_then(Value::as_object_mut)
                    .ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "invalid MCP server map")
                    })?;
                if let Some(raw) = raw {
                    entries.insert(self.name.clone(), raw);
                } else {
                    entries.remove(&self.name);
                }
                Ok(())
            })
            .map_err(|error| document_error(&error))?;
        Ok(Self::new(
            document,
            self.name.clone(),
            self.scope,
            self.inherited.clone(),
        ))
    }
}

fn entries(root: &Value) -> Result<Option<&Map<String, Value>>, String> {
    match root.get("mcpServers") {
        None => Ok(None),
        Some(Value::Object(entries)) => Ok(Some(entries)),
        Some(_) => Err("MCP document must contain an object-valued mcpServers field".into()),
    }
}

fn writable(scope: McpConfigScope, project_trusted: bool) -> Result<(), String> {
    if scope == McpConfigScope::Workspace && !project_trusted {
        Err("Workspace MCP configuration is read-only until the project is trusted".into())
    } else {
        Ok(())
    }
}

fn read(path: &Path) -> Result<DocumentSnapshot, String> {
    DocumentSnapshot::read(path).map_err(|error| document_error(&error))
}

fn stale_error() -> String {
    "MCP configuration changed; refresh before editing or saving".into()
}

fn document_error(error: &io::Error) -> String {
    match error.kind() {
        io::ErrorKind::WouldBlock => stale_error(),
        io::ErrorKind::InvalidData => {
            "MCP configuration document is malformed; repair it before editing".into()
        }
        io::ErrorKind::InvalidInput => {
            "MCP configuration path is not a regular writable document".into()
        }
        io::ErrorKind::PermissionDenied => {
            "Permission denied for MCP configuration document".into()
        }
        _ => "Could not access MCP configuration document (details redacted)".into(),
    }
}

#[cfg(test)]
#[path = "edit_tests.rs"]
mod tests;
