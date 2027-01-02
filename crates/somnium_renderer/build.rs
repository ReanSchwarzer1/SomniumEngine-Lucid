//! Links NVIDIA's DLSS library when `DLSS_SDK` names the DLSS SDK's folder (`src/pass/dlss.rs`). Its licence keeps it out
//! of this repository; without it the engine builds and runs, and FSR does the work.
fn main() {
    println!("cargo:rustc-check-cfg=cfg(ngx)");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=DLSS_SDK");
    let target = |name| std::env::var(name).unwrap_or_default();
    let here = target("CARGO_CFG_TARGET_ENV") == "msvc" && target("CARGO_CFG_TARGET_ARCH") == "x86_64";
    let Some(sdk) = std::env::var_os("DLSS_SDK").filter(|sdk| here && !sdk.is_empty()) else { return };
    let lib = std::path::Path::new(&sdk).join("lib/Windows_x86_64/x64");
    assert!(lib.join("nvsdk_ngx_d.lib").is_file(), "DLSS_SDK is set, but there is no {}", lib.join("nvsdk_ngx_d.lib").display());
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=static=nvsdk_ngx_d");
    println!("cargo:rustc-link-lib=dylib=user32");
    println!("cargo:rustc-link-lib=dylib=advapi32");
    println!("cargo:rustc-cfg=ngx");
}
