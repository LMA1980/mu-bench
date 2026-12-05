//! Interactive WebAssembly portal entrypoint for `mu-bench-web`.

#[cfg(target_arch = "wasm32")]
fn main() {
    leptos::mount::mount_to_body(mu_bench_web::app::App);
}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    println!(
        "mu-bench-web {} (build with --target wasm32-unknown-unknown)",
        mu_bench_schema::CRATE_VERSION
    );
}
