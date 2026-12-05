//! Interactive WebAssembly portal for mu-bench.

fn main() {
    println!("mu-bench-web {}", mu_bench_schema::CRATE_VERSION);
}

#[cfg(test)]
mod tests {
    #[test]
    fn schema_version_linked() {
        assert_ne!(mu_bench_schema::CRATE_VERSION, "");
    }
}
