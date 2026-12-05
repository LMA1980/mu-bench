//! Pure-Rust AWS `SigV4` S3 publisher for Garage / S3-compatible object storage.

use anyhow::{Context, Result, bail};
use chrono::Utc;
use hmac::{Hmac, Mac};
use sha2::{Digest, Sha256};

type HmacSha256 = Hmac<Sha256>;

/// S3 connection configuration loaded from CLI flags or environment variables.
#[derive(Debug, Clone)]
pub struct S3Config {
    /// Primary S3 endpoint URL (e.g. `http://127.0.0.1:3900`).
    pub endpoint: String,
    /// Optional fallback S3 endpoint URL.
    pub fallback_endpoint: Option<String>,
    /// Target bucket name.
    pub bucket: String,
    /// S3 region name.
    pub region: String,
    /// Access key ID.
    pub access_key_id: String,
    /// Secret access key.
    pub secret_access_key: String,
}

impl S3Config {
    /// Load S3 configuration from environment variables (`MU_BENCH_S3_*`, `AWS_*`).
    ///
    /// # Errors
    /// Returns an error if required credentials or endpoint variables are missing.
    pub fn from_env() -> Result<Self> {
        let endpoint = std::env::var("MU_BENCH_S3_ENDPOINT")
            .context("MU_BENCH_S3_ENDPOINT is required when --publish-s3 is set")?;
        let fallback_endpoint = std::env::var("MU_BENCH_S3_FALLBACK_ENDPOINT")
            .ok()
            .filter(|v| !v.trim().is_empty());
        let bucket =
            std::env::var("MU_BENCH_S3_BUCKET").unwrap_or_else(|_| "mu-bench-data".to_string());
        let region =
            std::env::var("MU_BENCH_S3_REGION").unwrap_or_else(|_| "us-east-1".to_string());
        let access_key_id = std::env::var("MU_BENCH_S3_ACCESS_KEY_ID")
            .or_else(|_| std::env::var("AWS_ACCESS_KEY_ID"))
            .context("MU_BENCH_S3_ACCESS_KEY_ID or AWS_ACCESS_KEY_ID is required")?;
        let secret_access_key = std::env::var("MU_BENCH_S3_SECRET_ACCESS_KEY")
            .or_else(|_| std::env::var("AWS_SECRET_ACCESS_KEY"))
            .context("MU_BENCH_S3_SECRET_ACCESS_KEY or AWS_SECRET_ACCESS_KEY is required")?;
        Ok(Self {
            endpoint: endpoint.trim_end_matches('/').to_string(),
            fallback_endpoint: fallback_endpoint.map(|v| v.trim_end_matches('/').to_string()),
            bucket,
            region,
            access_key_id,
            secret_access_key,
        })
    }
}

/// Upload bytes to `key` in the configured S3 bucket using path-style `SigV4` `PUT`.
///
/// # Errors
/// Returns an error if all endpoints fail or return a non-2xx HTTP status.
pub fn put_object(cfg: &S3Config, key: &str, content_type: &str, body: &[u8]) -> Result<()> {
    let mut endpoints = vec![cfg.endpoint.as_str()];
    if let Some(fb) = &cfg.fallback_endpoint {
        endpoints.push(fb.as_str());
    }
    let mut last_err = None;
    for ep in endpoints {
        match put_object_single(cfg, ep, key, content_type, body) {
            Ok(()) => return Ok(()),
            Err(err) => last_err = Some(err),
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow::anyhow!("no S3 endpoints configured")))
}

/// Fetch an object from `key` if it exists (`None` on HTTP 404).
///
/// # Errors
/// Returns an error on transport failure or unexpected HTTP status.
pub fn get_object_optional(cfg: &S3Config, key: &str) -> Result<Option<Vec<u8>>> {
    let mut endpoints = vec![cfg.endpoint.as_str()];
    if let Some(fb) = &cfg.fallback_endpoint {
        endpoints.push(fb.as_str());
    }
    let mut last_err = None;
    for ep in endpoints {
        match get_object_single(cfg, ep, key) {
            Ok(res) => return Ok(res),
            Err(err) => last_err = Some(err),
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow::anyhow!("no S3 endpoints configured")))
}

fn put_object_single(
    cfg: &S3Config,
    endpoint: &str,
    key: &str,
    content_type: &str,
    body: &[u8],
) -> Result<()> {
    let clean_key = key.trim_start_matches('/');
    let canonical_uri = format!("/{}/{clean_key}", cfg.bucket);
    let url = format!("{endpoint}{canonical_uri}");
    let host = extract_host(endpoint)?;
    let now = Utc::now();
    let amz_date = now.format("%Y%m%dT%H%M%SZ").to_string();
    let date_stamp = now.format("%Y%m%d").to_string();
    let payload_hash = sha256_hex(body);

    let auth = sign_sigv4(
        "PUT",
        &canonical_uri,
        &host,
        &amz_date,
        &date_stamp,
        &cfg.region,
        &cfg.access_key_id,
        &cfg.secret_access_key,
        &payload_hash,
    )?;

    let resp = ureq::put(&url)
        .header("Host", &host)
        .header("Content-Type", content_type)
        .header("x-amz-date", &amz_date)
        .header("x-amz-content-sha256", &payload_hash)
        .header("Authorization", &auth)
        .send(body)
        .with_context(|| format!("S3 PUT failed for {url}"))?;
    let status = resp.status().as_u16();
    if !(200..300).contains(&status) {
        bail!("S3 PUT {url} returned HTTP {status}");
    }
    Ok(())
}

fn get_object_single(cfg: &S3Config, endpoint: &str, key: &str) -> Result<Option<Vec<u8>>> {
    let clean_key = key.trim_start_matches('/');
    let canonical_uri = format!("/{}/{clean_key}", cfg.bucket);
    let url = format!("{endpoint}{canonical_uri}");
    let host = extract_host(endpoint)?;
    let now = Utc::now();
    let amz_date = now.format("%Y%m%dT%H%M%SZ").to_string();
    let date_stamp = now.format("%Y%m%d").to_string();
    let payload_hash = sha256_hex(&[]);

    let auth = sign_sigv4(
        "GET",
        &canonical_uri,
        &host,
        &amz_date,
        &date_stamp,
        &cfg.region,
        &cfg.access_key_id,
        &cfg.secret_access_key,
        &payload_hash,
    )?;

    let resp = ureq::get(&url)
        .header("Host", &host)
        .header("x-amz-date", &amz_date)
        .header("x-amz-content-sha256", &payload_hash)
        .header("Authorization", &auth)
        .config()
        .http_status_as_error(false)
        .build()
        .call()
        .with_context(|| format!("S3 GET failed for {url}"))?;
    let status = resp.status().as_u16();
    if status == 404 {
        return Ok(None);
    }
    if !(200..300).contains(&status) {
        bail!("S3 GET {url} returned HTTP {status}");
    }
    let bytes = resp.into_body().read_to_vec()?;
    Ok(Some(bytes))
}

fn extract_host(endpoint: &str) -> Result<String> {
    let without_scheme = endpoint
        .strip_prefix("https://")
        .or_else(|| endpoint.strip_prefix("http://"))
        .unwrap_or(endpoint);
    let host = without_scheme.split('/').next().unwrap_or("").trim();
    if host.is_empty() {
        bail!("invalid S3 endpoint '{endpoint}'");
    }
    Ok(host.to_string())
}

#[allow(clippy::too_many_arguments)]
fn sign_sigv4(
    method: &str,
    canonical_uri: &str,
    host: &str,
    amz_date: &str,
    date_stamp: &str,
    region: &str,
    access_key: &str,
    secret_key: &str,
    payload_hash: &str,
) -> Result<String> {
    let canonical_headers =
        format!("host:{host}\nx-amz-content-sha256:{payload_hash}\nx-amz-date:{amz_date}\n");
    let signed_headers = "host;x-amz-content-sha256;x-amz-date";
    let canonical_request = format!(
        "{method}\n{canonical_uri}\n\n{canonical_headers}\n{signed_headers}\n{payload_hash}"
    );
    let scope = format!("{date_stamp}/{region}/s3/aws4_request");
    let string_to_sign = format!(
        "AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{}",
        sha256_hex(canonical_request.as_bytes())
    );

    let k_secret = format!("AWS4{secret_key}");
    let k_date = hmac_sha256(k_secret.as_bytes(), date_stamp.as_bytes())?;
    let k_region = hmac_sha256(&k_date, region.as_bytes())?;
    let k_service = hmac_sha256(&k_region, b"s3")?;
    let k_signing = hmac_sha256(&k_service, b"aws4_request")?;
    let signature = hex::encode(hmac_sha256(&k_signing, string_to_sign.as_bytes())?);

    Ok(format!(
        "AWS4-HMAC-SHA256 Credential={access_key}/{scope}, SignedHeaders={signed_headers}, Signature={signature}"
    ))
}

fn hmac_sha256(key: &[u8], data: &[u8]) -> Result<Vec<u8>> {
    let mut mac = HmacSha256::new_from_slice(key).context("invalid HMAC key")?;
    mac.update(data);
    Ok(mac.finalize().into_bytes().to_vec())
}

fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hex::encode(hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::sign_sigv4;

    #[test]
    fn sigv4_authorization_header_deterministic() {
        let auth = sign_sigv4(
            "PUT",
            "/mu-bench-data/batches/index.json",
            "s3.example.test:3900",
            "20261201T010000Z",
            "20261201",
            "us-east-1",
            "AKIAEXAMPLE",
            "secretkey",
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        )
        .expect("sigv4");
        assert!(auth.starts_with(
            "AWS4-HMAC-SHA256 Credential=AKIAEXAMPLE/20261201/us-east-1/s3/aws4_request, SignedHeaders=host;x-amz-content-sha256;x-amz-date, Signature="
        ));
    }
}
