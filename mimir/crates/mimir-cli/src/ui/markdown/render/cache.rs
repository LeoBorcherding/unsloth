use std::collections::{HashMap, VecDeque};
use std::sync::{Mutex, OnceLock};

use ratatui::text::Line;

use crate::ui::theme;

static MARKDOWN_CACHE: OnceLock<Mutex<MarkdownCache>> = OnceLock::new();

const MAX_CACHED_MARKDOWN_BYTES: usize = 256 * 1024;
const MARKDOWN_CACHE_LIMIT: usize = 128;

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(super) struct MarkdownCacheKey {
    text: String,
    width: u16,

    theme_revision: u64,
}

impl MarkdownCacheKey {
    pub(super) fn new(text: &str, width: u16) -> Option<Self> {
        if text.len() > MAX_CACHED_MARKDOWN_BYTES {
            return None;
        }

        Some(Self {
            text: text.to_string(),
            width,

            theme_revision: theme::theme_revision(),
        })
    }
}

#[derive(Debug, Default)]
struct MarkdownCache {
    lines_by_key: HashMap<MarkdownCacheKey, Vec<Line<'static>>>,
    order: VecDeque<MarkdownCacheKey>,
}

impl MarkdownCache {
    fn get(&self, key: &MarkdownCacheKey) -> Option<Vec<Line<'static>>> {
        self.lines_by_key.get(key).cloned()
    }

    fn insert(&mut self, key: MarkdownCacheKey, lines: Vec<Line<'static>>) {
        if self.lines_by_key.contains_key(&key) {
            return;
        }

        if self.lines_by_key.len() >= MARKDOWN_CACHE_LIMIT
            && let Some(expired_key) = self.order.pop_front()
        {
            self.lines_by_key.remove(&expired_key);
        }

        self.order.push_back(key.clone());
        self.lines_by_key.insert(key, lines);
    }
}

pub(super) fn cached_markdown(key: &MarkdownCacheKey) -> Option<Vec<Line<'static>>> {
    let cache = markdown_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    cache.get(key)
}

pub(super) fn cache_markdown(key: MarkdownCacheKey, lines: &[Line<'static>]) {
    let mut cache = markdown_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    cache.insert(key, lines.to_vec());
}

fn markdown_cache() -> &'static Mutex<MarkdownCache> {
    MARKDOWN_CACHE.get_or_init(|| Mutex::new(MarkdownCache::default()))
}
