//! Runtime-local immutable documents; continuation never refetches a page.

use std::collections::VecDeque;
use std::sync::Arc;

use super::Document;

const MAX_DOCUMENTS: usize = 16;
const MAX_BYTES: usize = 16 * 1024 * 1024;

#[derive(Default)]
pub(crate) struct DocumentStore {
    entries: VecDeque<(String, Arc<Document>)>,
    bytes: usize,
}

impl DocumentStore {
    pub(crate) fn insert(&mut self, mut document: Document) -> String {
        document.bound();
        let id = format!("web-{}", uuid::Uuid::new_v4());
        while self.entries.len() >= MAX_DOCUMENTS || self.bytes + document.text.len() > MAX_BYTES {
            if let Some((_, old)) = self.entries.pop_front() {
                self.bytes -= old.text.len();
            } else {
                break;
            }
        }
        self.bytes += document.text.len();
        self.entries.push_back((id.clone(), Arc::new(document)));
        id
    }

    pub(crate) fn get(&mut self, id: &str) -> Result<Arc<Document>, String> {
        let index = self
            .entries
            .iter()
            .position(|(key, _)| key == id)
            .ok_or("Unknown or evicted document_id; fetch the source URL again")?;
        let entry = self.entries.remove(index).expect("entry index exists");
        let document = Arc::clone(&entry.1);
        self.entries.push_back(entry);
        Ok(document)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document(text: &str) -> Document {
        Document {
            final_url: "https://example.org".into(),
            title: None,
            content_type: "text/plain".into(),
            text: text.into(),
            warnings: vec![],
            method: "text".into(),
        }
    }

    #[test]
    fn lru_eviction_keeps_recently_read_immutable_documents() {
        let mut store = DocumentStore::default();
        let first = store.insert(document("first"));
        let second = store.insert(document("second"));
        for _ in 2..MAX_DOCUMENTS {
            store.insert(document("other"));
        }
        let pinned = store.get(&first).unwrap();
        store.insert(document("new"));
        assert!(store.get(&second).is_err());
        assert_eq!(store.get(&first).unwrap().text, "first");
        assert_eq!(pinned.text, "first");
        assert!(DocumentStore::default().get(&first).is_err());
    }
}
