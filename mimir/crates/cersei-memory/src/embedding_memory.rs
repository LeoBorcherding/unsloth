//! Embedding-backed semantic recall storage.
//!
//! This backend indexes text snippets for vector search. It does not implement
//! the ordered session [`crate::Memory`] contract; use `JsonlMemory` or
//! `InMemory` for persisted transcripts.
//!
//! Only compiled when the `embed` feature is enabled.

use cersei_embeddings::{EmbeddingProvider, EmbeddingStore, Metric};
use cersei_types::{CerseiError, MemoryEntry, Result};
use parking_lot::RwLock;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// Embedding-backed semantic recall index.
///
/// Each snippet is inserted with a source label. `search` runs a k-NN query
/// and returns hits as ranked `MemoryEntry`s.
///
/// This is deliberately simple — it's designed to power evaluations like
/// `LongMemEval` and as a starting point for RAG-style applications. For more
/// control, drop down to `EmbeddingStore` directly.
pub struct EmbeddingMemory<P: EmbeddingProvider> {
    store: EmbeddingStore<P>,
    // key → (content, session_id) so `search` can return the text and source
    payloads: RwLock<HashMap<u64, (String, String)>>,
    next_key: AtomicU64,
}

impl<P: EmbeddingProvider> EmbeddingMemory<P> {
    /// Create an embedding-backed memory store.
    ///
    /// # Errors
    ///
    /// Returns an error when the underlying embedding store cannot be initialized.
    pub fn new(provider: P, metric: Metric) -> Result<Self> {
        let store = EmbeddingStore::new(provider, metric)
            .map_err(|e| CerseiError::Config(format!("EmbeddingStore init failed: {e}")))?;
        Ok(Self {
            store,
            payloads: RwLock::new(HashMap::new()),
            next_key: AtomicU64::new(1),
        })
    }

    /// Number of stored vectors.
    #[must_use]
    pub fn len(&self) -> usize {
        self.payloads.read().len()
    }

    /// Return whether this memory contains no vectors.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Add a single text snippet with an explicit source label (e.g. a
    /// session id or fact-extractor tag). Returns the assigned key.
    ///
    /// # Errors
    ///
    /// Returns an error when embedding or vector insertion fails.
    pub async fn add(&self, text: impl Into<String>, source: impl Into<String>) -> Result<u64> {
        let text = text.into();
        let source = source.into();
        if text.trim().is_empty() {
            return Ok(0);
        }
        let key = self.next_key.fetch_add(1, Ordering::Relaxed);
        self.store
            .add_batch(&[(key, text.clone())])
            .await
            .map_err(|e| CerseiError::Config(format!("embed add: {e}")))?;
        self.payloads.write().insert(key, (text, source));
        Ok(key)
    }

    /// Batch version of [`add`] — embeds everything in one provider call.
    ///
    /// # Errors
    ///
    /// Returns an error when embedding or vector insertion fails.
    pub async fn add_batch(&self, items: &[(String, String)]) -> Result<Vec<u64>> {
        let items: Vec<(u64, String, String)> = items
            .iter()
            .filter(|(t, _)| !t.trim().is_empty())
            .map(|(t, s)| {
                let key = self.next_key.fetch_add(1, Ordering::Relaxed);
                (key, t.clone(), s.clone())
            })
            .collect();
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let to_store: Vec<(u64, String)> = items.iter().map(|(k, t, _)| (*k, t.clone())).collect();
        self.store
            .add_batch(&to_store)
            .await
            .map_err(|e| CerseiError::Config(format!("embed add_batch: {e}")))?;
        let mut p = self.payloads.write();
        let mut keys = Vec::with_capacity(items.len());
        for (k, t, s) in items {
            p.insert(k, (t, s));
            keys.push(k);
        }
        Ok(keys)
    }

    /// Search indexed snippets by semantic similarity.
    ///
    /// # Errors
    ///
    /// Returns an error when embedding or vector search fails.
    pub async fn search(&self, query: &str, limit: usize) -> Result<Vec<MemoryEntry>> {
        if limit == 0 || query.trim().is_empty() {
            return Ok(Vec::new());
        }
        let hits = self
            .store
            .search(query, limit)
            .await
            .map_err(|e| CerseiError::Config(format!("embed search: {e}")))?;
        let payloads = self.payloads.read();
        Ok(hits
            .into_iter()
            .filter_map(|h| {
                payloads.get(&h.key).map(|(text, source)| MemoryEntry {
                    content: text.clone(),
                    relevance: h.similarity,
                    source: source.clone(),
                })
            })
            .collect())
    }
}
