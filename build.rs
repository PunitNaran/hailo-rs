fn main() {
    // Compile the C image-decode shim with gcc against system libjpeg/libpng,
    // then archive it so it links BEFORE the shared libs (ld resolves left-to-right).
    let out = std::env::var("OUT_DIR").unwrap();
    let obj = format!("{}/shim.o", out);
    let status = std::process::Command::new("gcc")
        .args(["-O2", "-c", "shim.c", "-o", &obj, "-I/usr/include"])
        .status()
        .expect("gcc failed");
    assert!(status.success(), "gcc shim.c failed");
    let status = std::process::Command::new("ar")
        .args(["rcs", &format!("{}/libshim.a", out), &obj])
        .status()
        .expect("ar failed");
    assert!(status.success(), "ar failed");
    println!("cargo:rerun-if-changed=shim.c");
    println!("cargo:rustc-link-search=native={}", out);
    println!("cargo:rustc-link-lib=static=shim");
    println!("cargo:rustc-link-search=native=/usr/lib/aarch64-linux-gnu");
    println!("cargo:rustc-link-lib=jpeg");
    println!("cargo:rustc-link-lib=png");
    println!("cargo:rustc-link-lib=hailort");
}