//! Runtime-local documents by requested URL, so continuing at an offset reads
//! the same snapshot instead of a page that may have changed.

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
    /// Keep `document` as the latest read of `url`, evicting least recently used.
    pub(crate) fn insert(&mut self, url: String, document: Document) -> Arc<Document> {
        if let Some(index) = self.entries.iter().position(|(key, _)| *key == url) {
            let (_, old) = self.entries.remove(index).expect("entry index exists");
            self.bytes -= old.text.len();
        }
        while self.entries.len() >= MAX_DOCUMENTS || self.bytes + document.text.len() > MAX_BYTES {
            let Some((_, old)) = self.entries.pop_front() else {
                break;
            };
            self.bytes -= old.text.len();
        }
        let document = Arc::new(document);
        self.bytes += document.text.len();
        self.entries.push_back((url, Arc::clone(&document)));
        document
    }

    pub(crate) fn get(&mut self, url: &str) -> Option<Arc<Document>> {
        let index = self.entries.iter().position(|(key, _)| key == url)?;
        let entry = self.entries.remove(index).expect("entry index exists");
        let document = Arc::clone(&entry.1);
        self.entries.push_back(entry);
        Some(document)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document(text: &str) -> Document {
        Document {
            final_url: "https://example.org".into(),
            title: None,
            text: text.into(),
            warnings: vec![],
        }
    }

    #[test]
    fn lru_eviction_keeps_recently_read_documents() {
        let mut store = DocumentStore::default();
        store.insert("first".into(), document("first"));
        store.insert("second".into(), document("second"));
        for index in 2..MAX_DOCUMENTS {
            store.insert(format!("other-{index}"), document("other"));
        }
        let pinned = store.get("first").unwrap();
        store.insert("new".into(), document("new"));
        assert!(store.get("second").is_none());
        assert_eq!(store.get("first").unwrap().text, "first");
        assert_eq!(pinned.text, "first");
    }

    #[test]
    fn rereading_a_url_replaces_its_snapshot() {
        let mut store = DocumentStore::default();
        store.insert("page".into(), document("old"));
        store.insert("page".into(), document("new"));
        assert_eq!(store.get("page").unwrap().text, "new");
        assert_eq!(store.bytes, 3);
    }
}
