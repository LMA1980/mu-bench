---
name: mu-bench
description: Manage, validate, and run the automated RVA23 / SpacemiT K3 stage-split AI runtime benchmark suite across mu-bench-schema, mu-bench-runner, editable runtime workflows, and mu-bench-web.
---

# `mu-bench` Stage-Split AI Benchmark Runbook

Use this skill when editing `config/runtimes.toml`, `config/models.toml`, per-runtime lifecycle workflows in `runtimes/<id>/`, `mu-bench-schema`, `mu-bench-runner`, or the `mu-bench-web` WebAssembly portal.

## 1. Public Privacy & Sanitization Invariant

- Never embed internal hostnames, private LAN IPs (`192.168.*`), internal DNS suffixes, or local filesystem paths in committed configs, documentation, or published batch artifacts.
- `mu-bench-runner` enforces fail-closed verification via `assert_zero_machine_leakage` prior to writing final batch artifacts or uploading to object storage.

## 2. Editable Runtime & Model Registries

- **Runtimes**: `config/runtimes.toml` lists all enabled RVA23 / SpacemiT K3 runtimes, their upstream repository URLs, tracked development branches, and execution profiles.
- **Per-Runtime Workflows**: `runtimes/<id>/workflow.sh` implements six isolated stages: `fetch`, `build`, `install`, `configure`, `execute`, and `measure`.
- **Models**: `config/models.toml` defines the multi-wave model catalog evaluated across load, prefill, compute, and decode stages.
