//! The model catalog, vendored into the binary at compile time.
//!
//! Upstream is the community-scraped `morawskidotmy/mistral-models` project,
//! which tracks docs.mistral.ai. It used to be fetched at runtime with a 60s
//! TTL, which made a third-party GitHub repo decide which model ids this proxy
//! advertises. Now the file lives in `data/models.json` and is compiled in:
//! refresh it deliberately with `scripts/update-catalog.sh`.

use std::sync::OnceLock;

use serde_json::Value;

/// The vendored catalog, byte-for-byte as shipped in the repository.
pub const CATALOG_JSON: &str = include_str!("../data/models.json");

static IDS: OnceLock<Vec<String>> = OnceLock::new();

fn parse_ids(doc: &str) -> Vec<String> {
    let Ok(v) = serde_json::from_str::<Value>(doc) else {
        return Vec::new();
    };
    v.get("models")
        .and_then(|m| m.as_array())
        .map(|models| {
            models
                .iter()
                .filter_map(|m| m.get("api_ids").and_then(|a| a.as_array()))
                .flat_map(|ids| ids.iter().filter_map(|i| i.as_str()).map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

/// Model ids from the vendored catalog, parsed once.
pub fn ids() -> Vec<String> {
    IDS.get_or_init(|| parse_ids(CATALOG_JSON)).clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vendored_catalog_parses() {
        let ids = ids();
        assert!(ids.len() > 20, "catalog parsed only {} ids", ids.len());
        assert!(ids.iter().all(|id| !id.trim().is_empty()));
    }

    #[test]
    fn garbage_catalog_yields_nothing() {
        assert!(parse_ids("not json").is_empty());
        assert!(parse_ids("{\"models\": []}").is_empty());
    }
}
