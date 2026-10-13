//! One keyed entry, `root[section][key]`, of a JSON configuration document,
//! bound to the document revision it was read at. Plugin policy, skill policy
//! and MCP server records are all edited through this.
use std::io;

use serde_json::{Map, Value};

use super::DocumentSnapshot;

#[derive(Clone, Debug)]
pub(crate) struct JsonEntry {
    document: DocumentSnapshot,
    section: &'static str,
    key: String,
}

impl JsonEntry {
    pub(crate) fn new(
        document: DocumentSnapshot,
        section: &'static str,
        key: impl Into<String>,
    ) -> Self {
        Self {
            document,
            section,
            key: key.into(),
        }
    }

    pub(crate) fn document(&self) -> &DocumentSnapshot {
        &self.document
    }

    pub(crate) fn key(&self) -> &str {
        &self.key
    }

    /// The stored value, or `None` when absent.
    pub(crate) fn value(&self) -> Option<&Value> {
        self.document.value().get(self.section)?.get(&self.key)
    }

    /// The entry object with `enabled` set; an absent or null entry starts empty.
    pub(crate) fn with_enabled(&self, enabled: bool) -> io::Result<Value> {
        let mut fields = match self.value() {
            Some(Value::Object(fields)) => fields.clone(),
            None | Some(Value::Null) => Map::new(),
            Some(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{}.{} must be an object", self.section, self.key),
                ));
            }
        };
        fields.insert("enabled".into(), Value::Bool(enabled));
        Ok(Value::Object(fields))
    }

    /// Insert or replace the entry, or remove it with `None`. Other entries and
    /// unknown fields survive; a stale revision fails with `WouldBlock`.
    pub(crate) fn write(&self, value: Option<Value>) -> io::Result<Self> {
        self.write_with_inputs(value, &[])
    }

    /// Commit while retaining protection of every native validation input.
    pub(crate) fn write_with_inputs(
        &self,
        value: Option<Value>,
        inputs: &[DocumentSnapshot],
    ) -> io::Result<Self> {
        let document = self.document.update_with_inputs(inputs, |root| {
            let entries = root
                .entry(self.section)
                .or_insert_with(|| Value::Object(Map::new()))
                .as_object_mut()
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("{} must be an object", self.section),
                    )
                })?;
            match value {
                Some(value) => entries.insert(self.key.clone(), value),
                None => entries.remove(&self.key),
            };
            Ok(())
        })?;
        Ok(Self {
            document,
            ..self.clone()
        })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn writes_one_entry_and_refuses_a_stale_revision() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("settings.json");
        std::fs::write(&path, r#"{"keep":1,"plugins":{"a":{"x":1},"b":true}}"#).unwrap();
        let entry = JsonEntry::new(DocumentSnapshot::read(&path).unwrap(), "plugins", "a");
        assert_eq!(
            entry.with_enabled(false).unwrap(),
            json!({"x":1,"enabled":false})
        );

        let saved = entry.write(Some(json!({"y":2}))).unwrap();
        assert_eq!(saved.value(), Some(&json!({"y":2})));
        assert_eq!(saved.document().value()["plugins"]["b"], true);
        assert_eq!(saved.document().value()["keep"], 1);
        assert_eq!(
            entry.write(None).unwrap_err().kind(),
            io::ErrorKind::WouldBlock
        );
        assert_eq!(saved.write(None).unwrap().value(), None);

        std::fs::write(&path, r#"{"plugins":[]}"#).unwrap();
        let entry = JsonEntry::new(DocumentSnapshot::read(&path).unwrap(), "plugins", "a");
        assert_eq!(
            entry.write(Some(json!({}))).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }
}
