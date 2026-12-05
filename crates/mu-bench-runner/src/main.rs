//! Automated unattended RVA23 / `SpacemiT` K3 benchmark orchestrator.

fn main() {
    println!("mu-bench-runner {}", mu_bench_schema::CRATE_VERSION);
}

#[cfg(test)]
mod tests {
    #[test]
    fn schema_version_linked() {
        assert_ne!(mu_bench_schema::CRATE_VERSION, "");
    }
}
