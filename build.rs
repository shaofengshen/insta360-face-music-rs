use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    // ort's prebuilt CoreML provider references __isPlatformVersionAtLeast,
    // which lives in clang's Darwin runtime archive. rustc links that archive
    // for ordinary builds, but thin-LTO release links can dead-strip the
    // implicit reference and leave the ORT object unresolved. Add the active
    // toolchain's archive explicitly so both debug and release builds agree.
    let Ok(output) = Command::new("xcrun").args(["--find", "clang"]).output() else {
        return;
    };
    if !output.status.success() {
        return;
    }
    let clang = PathBuf::from(String::from_utf8_lossy(&output.stdout).trim());
    let Some(toolchain_usr) = clang.parent().and_then(|bin| bin.parent()) else {
        return;
    };
    let clang_dir = toolchain_usr.join("lib/clang");
    let Ok(entries) = std::fs::read_dir(&clang_dir) else {
        return;
    };
    let mut versions: Vec<(u32, PathBuf)> = entries
        .flatten()
        .filter_map(|entry| {
            let version = entry.file_name().to_string_lossy().parse::<u32>().ok()?;
            Some((version, entry.path()))
        })
        .collect();
    versions.sort_by_key(|(version, _)| *version);
    for (_, directory) in versions.into_iter().rev() {
        let archive = directory.join("lib/darwin/libclang_rt.osx.a");
        if archive.is_file() {
            println!("cargo:rustc-link-arg={}", archive.display());
            return;
        }
    }
}
