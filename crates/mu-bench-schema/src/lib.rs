//! Stage-split AI benchmark telemetry schemas, provenance lockfiles, and sanitizer.

#![forbid(unsafe_code)]

/// Crate version string.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::CRATE_VERSION;

    #[test]
    fn crate_version_is_non_empty() {
        assert_ne!(CRATE_VERSION, "");
    }
}
