//! Error types for `mu-bench-schema`.

use thiserror::Error;

/// Errors returned while parsing, validating, or sanitizing benchmark schemas.
#[derive(Debug, Error)]
pub enum SchemaError {
    /// Failed to parse TOML configuration.
    #[error("TOML parse error: {0}")]
    Toml(#[from] toml::de::Error),

    /// Failed to serialize or parse JSON data.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// Required configuration field is empty.
    #[error("configuration field '{field}' must not be empty")]
    EmptyField {
        /// Field name.
        field: &'static str,
    },

    /// Duplicate identifier detected inside a registry or catalog.
    #[error("duplicate {kind} identifier '{id}'")]
    DuplicateId {
        /// Collection kind.
        kind: &'static str,
        /// Duplicate ID.
        id: String,
    },

    /// Invalid numeric parameter.
    #[error("invalid value for '{field}': {reason}")]
    InvalidValue {
        /// Field name.
        field: &'static str,
        /// Validation reason.
        reason: &'static str,
    },

    /// Machine-specific metadata leaked into a serialized public artifact.
    #[error("machine leakage detected at JSON path '{path}': {reason}")]
    MachineLeakage {
        /// JSON field path where leakage was detected.
        path: String,
        /// Description of the forbidden pattern.
        reason: String,
    },
}
