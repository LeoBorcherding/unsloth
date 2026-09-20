//! Tool primitives — low-level building blocks for agent tools.
//!
//! These are the foundational async functions that the built-in tools
//! are built on. Use them directly to build custom tools with fine-grained control.
//!
//! ```rust,ignore
//! use mimir_tools::tool_primitives::{fs, diff, http, search, git};
//!
//! // Read a file with line numbers
//! let content = fs::read_file(path, 0, 100).await?;
//!
//! // Produce line diff hunks with surrounding context
//! let hunks = diff::hunked_line_diff(&old_text, &new_text, 3);
//!
//! // Search files
//! let matches = search::grep("TODO", path, Default::default()).await?;
//!
//! // Fetch a URL
//! let response = http::request(reqwest::Method::GET, "https://example.com",
//!     Default::default(), None, http::NetworkPolicy::PublicOnly, &ctx).await?;
//!
//! // Check git status
//! let status = git::status(path).await?;
//! ```

pub mod diff;
pub mod fs;
pub mod git;
pub mod http;

pub mod process_control;
pub mod search;

pub mod shell;
