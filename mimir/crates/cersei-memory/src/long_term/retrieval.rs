//! Derived retrieval over Markdown memory blocks.

use std::collections::{HashMap, HashSet};

use super::{markdown::MarkdownBlock, types::MemoryRetrievalHit};

const MIN_QUERY_TERMS: usize = 1;

const MAX_QUERY_TERMS: usize = 32;
const STOP_WORDS: &[&str] = &[
    "about", "after", "again", "against", "also", "and", "any", "are", "because", "been", "before",
    "being", "between", "but", "can", "could", "does", "done", "for", "from", "has", "have",
    "here", "how", "into", "just", "like", "more", "need", "not", "now", "only", "our", "out",
    "over", "please", "should", "than", "that", "the", "their", "then", "there", "these", "this",
    "those", "through", "use", "using", "was", "what", "when", "where", "which", "with", "would",
    "you", "your",
];

pub(super) fn search(
    query: &str,
    blocks: Vec<MarkdownBlock>,
    limit: usize,
) -> Vec<MemoryRetrievalHit> {
    let query_terms = terms(query);
    if query_terms.len() < MIN_QUERY_TERMS || limit == 0 {
        return Vec::new();
    }
    let query_phrase = query.trim().to_ascii_lowercase();
    let mut hits = blocks
        .into_iter()
        .filter_map(|block| score_block(block, &query_terms, &query_phrase))
        .collect::<Vec<_>>();
    hits.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| left.source_path.cmp(&right.source_path))
            .then_with(|| left.title.cmp(&right.title))
            .then_with(|| left.id.cmp(&right.id))
    });
    hits.truncate(limit);
    hits
}

fn score_block(
    block: MarkdownBlock,
    query_terms: &[String],
    query_phrase: &str,
) -> Option<MemoryRetrievalHit> {
    let title = block.title();
    let title_terms = terms(&title);
    let content_terms = terms(&block.content);
    let unique_content_terms = content_terms
        .iter()
        .map(String::as_str)
        .collect::<HashSet<_>>();
    let mut frequencies = HashMap::<&str, usize>::new();
    for term in &content_terms {
        *frequencies.entry(term.as_str()).or_default() += 1;
    }

    let lower_title = title.to_ascii_lowercase();
    let lower_content = block.content.to_ascii_lowercase();
    let mut score = 0.0_f32;
    for term in query_terms {
        if title_terms.iter().any(|title_term| title_term == term) {
            score += 5.0;
        }
        if lower_content.contains(&format!("#{term}")) {
            score += 4.0;
        }
        if lower_content.contains(&format!("[[{term}")) {
            score += 4.0;
        }
        if let Some(count) = frequencies.get(term.as_str()) {
            let count = u16::try_from(*count).unwrap_or(u16::MAX);
            score += (f32::from(count).sqrt() * 1.5).min(5.0);
        }
    }

    let covered_terms = query_terms
        .iter()
        .filter(|term| unique_content_terms.contains(term.as_str()) || title_terms.contains(term))
        .count();
    if covered_terms > 1 {
        let covered_terms = u16::try_from(covered_terms).unwrap_or(u16::MAX);
        score += f32::from(covered_terms) * 1.5;
    }
    if query_phrase.len() > 3 && lower_content.contains(query_phrase) {
        score += 8.0;
    }
    if query_phrase.len() > 3 && lower_title.contains(query_phrase) {
        score += 6.0;
    }
    if score <= 0.0 {
        return None;
    }

    score += source_boost(&block);
    score += recency_boost(&block);

    Some(MemoryRetrievalHit {
        id: block.meta.id,
        title,
        content: block.content.trim().to_string(),
        scope: block.meta.scope,
        project_label: block.meta.project_label,
        origin: block.meta.origin,
        score,
        source_path: block.path.display().to_string(),
    })
}

fn source_boost(block: &MarkdownBlock) -> f32 {
    if block
        .path
        .components()
        .any(|component| component.as_os_str() == "daily")
    {
        2.0
    } else {
        3.0
    }
}

fn recency_boost(block: &MarkdownBlock) -> f32 {
    let Some(date) = &block.date else {
        return 0.0;
    };
    let Ok(date) = chrono::NaiveDate::parse_from_str(date, "%Y-%m-%d") else {
        return 0.0;
    };
    let age = (chrono::Utc::now().date_naive() - date).num_days();
    match age {
        i64::MIN..=-1 => 0.0,
        0 => 4.0,
        1 => 2.0,
        2..=7 => 1.0,
        _ => 0.0,
    }
}

fn terms(text: &str) -> Vec<String> {
    text.split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_' && ch != '-')
        .map(str::trim)
        .filter(|term| term.len() > 2)
        .map(str::to_ascii_lowercase)
        .filter(|term| !STOP_WORDS.contains(&term.as_str()))
        .take(MAX_QUERY_TERMS)
        .collect()
}
