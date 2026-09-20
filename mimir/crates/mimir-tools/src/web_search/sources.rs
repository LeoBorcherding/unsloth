//! Source enrichment uses the same public-only fetch and retained-document owner as `fetch_url`.

use std::collections::HashSet;
use std::time::Duration;

use super::{SearchResponse, Source, bounded_context, bounded_text, check_context, validated_url};
use crate::{ToolContext, web};

pub(super) async fn enrich(response: &mut SearchResponse, ctx: &ToolContext) {
    // Sequential enrichment keeps one subprocess alive at a time (below the
    // two-source concurrency ceiling) and gives every source an awaited teardown.
    for (index, result) in response.results.iter_mut().take(3).enumerate() {
        if let Err(error) = check_context(ctx) {
            response.warnings.push(format!(
                "Partial source enrichment: {error}; remaining sources were skipped"
            ));
            break;
        }
        let context = bounded_context(ctx, Duration::from_secs(8));
        match web::fetch(&result.url, &context, true, web::RenderMode::Never).await {
            Ok(document) => {
                if validated_url(&document.final_url).is_none() {
                    response.warnings.push(format!(
                        "Source {} omitted: final URL is invalid or exceeds the URL budget",
                        index + 1
                    ));
                    continue;
                }
                let passages = select_passages(&document.text, &response.queries, 4000);
                if passages.chars().count() < document.text.chars().count() {
                    response.warnings.push(format!("Source {} contains selected/truncated passages; use the retained document for more", index + 1));
                }
                let final_url = document.final_url.clone();
                response
                    .warnings
                    .extend(document.warnings.iter().take(3).map(|warning| {
                        format!("Source {}: {}", index + 1, bounded_text(warning, 300))
                    }));
                let document_id = web::retain(document, ctx);
                result.source = Some(Source {
                    document_id,
                    final_url,
                    passages,
                });
            }
            Err(error) => response.warnings.push(format!(
                "Source {}: {}",
                index + 1,
                bounded_text(&error, 300)
            )),
        }
        if ctx.cancel_token.is_cancelled() {
            break;
        }
    }
}

/// Score bounded paragraph-sized windows, then preserve source order among selected passages.
fn select_passages(text: &str, queries: &[String], max_chars: usize) -> String {
    let terms: HashSet<String> = queries
        .iter()
        .flat_map(|query| {
            query
                .split(|c: char| !c.is_alphanumeric())
                .filter(|word| word.chars().count() > 2)
                .map(str::to_lowercase)
        })
        .collect();
    let mut windows = Vec::new();
    let mut window = String::new();
    let mut length = 0;
    for ch in text.chars() {
        window.push(ch);
        length += 1;
        if length >= 700 && (ch.is_whitespace() || length >= 1000) {
            windows.push(std::mem::take(&mut window));
            length = 0;
        }
    }
    if !window.is_empty() {
        windows.push(window);
    }
    let mut ranked: Vec<(usize, usize)> = windows
        .iter()
        .enumerate()
        .map(|(index, text)| {
            let words: HashSet<String> = text
                .split(|c: char| !c.is_alphanumeric())
                .map(str::to_lowercase)
                .collect();
            (index, terms.intersection(&words).count())
        })
        .collect();
    ranked.sort_by_key(|entry| std::cmp::Reverse(entry.1));
    let mut selected = Vec::new();
    let mut used = 0;
    for (index, _) in ranked {
        if used >= max_chars {
            break;
        }
        let passage: String = windows[index]
            .trim()
            .chars()
            .take(max_chars.saturating_sub(used + 5))
            .collect();
        if passage.is_empty() {
            continue;
        }
        used += passage.chars().count() + 5;
        selected.push((index, passage));
    }
    selected.sort_by_key(|(index, _)| *index);
    selected
        .into_iter()
        .map(|(_, passage)| passage)
        .collect::<Vec<_>>()
        .join("\n[…]\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relevant_passages_are_bounded_unicode_safe_and_in_document_order() {
        let text = format!(
            "{}\nTokio cancellation supports tokens. {}\nRust deadlines bound runtime. {}",
            "intro ".repeat(300),
            "界 ".repeat(500),
            "footer ".repeat(300)
        );
        let output = select_passages(&text, &["Tokio cancellation Rust deadlines".into()], 2200);
        assert!(output.contains("Tokio cancellation"));
        assert!(output.contains("Rust deadlines"));
        assert!(output.find("Tokio").unwrap() < output.find("Rust").unwrap());
        assert!(output.chars().count() <= 2200);
        assert!(select_passages("", &["rust".into()], 100).is_empty());
        assert!(
            select_passages("é".repeat(100).as_str(), &["rust".into()], 20)
                .chars()
                .count()
                <= 20
        );
    }
}
