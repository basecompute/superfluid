//! Which HIP SDK's `hipInfo` names the GPUs on Windows: the one the environment names, then the others, newest
//! first, and the first of them that is there and names a GPU. Run through `windows_host`, as `Host::detect` runs it,
//! over directories laid out as a Windows machine has them.
//!
//! This binary plays both parts: the test, and `hipInfo.exe` when its own file is named that. As `hipInfo` it prints
//! the `hipInfo.out` beside it.

use std::path::{Path, PathBuf};

use superfluid_adapter_kit::install::{windows_host, Host};

const TEST: &str = "the_gpus_are_named_by_the_active_sdk_then_by_one_that_answers";

fn main() {
    let me = std::env::current_exe().expect("own path");
    if me.file_stem().is_some_and(|stem| stem == "hipInfo") {
        print!("{}", std::fs::read_to_string(me.with_file_name("hipInfo.out")).unwrap_or_default());
        return;
    }
    if std::env::args().any(|a| a == "--list") {
        println!("{TEST}: test");
        return;
    }
    the_gpus_are_named_by_the_active_sdk_then_by_one_that_answers(&me);
    println!("test {TEST} ... ok");
}

/// An SDK directory `release` under `root` with hipBLASLt, and a `hipInfo.exe` that lists `gpu` when one is given.
fn sdk(me: &Path, root: &Path, release: &str, gpu: Option<&str>) -> PathBuf {
    let bin = root.join(release).join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    std::fs::write(bin.join("hipblaslt.dll"), "x").unwrap();
    std::fs::write(bin.join("hipblas.dll"), "x").unwrap();
    if let Some(gpu) = gpu {
        std::fs::copy(me, bin.join("hipInfo.exe")).unwrap();
        let listed = if gpu.is_empty() { "no devices\n".to_string() } else { format!("device#                           0\ngcnArchName:                      {gpu}\n") };
        std::fs::write(bin.join("hipInfo.out"), listed).unwrap();
    }
    root.join(release)
}

fn the_gpus_are_named_by_the_active_sdk_then_by_one_that_answers(me: &Path) {
    let root = std::env::temp_dir().join(format!("superfluid-kit-hip-info-probes-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let (system32, program_files) = (root.join("System32"), root.join("Program Files"));
    std::fs::create_dir_all(&system32).unwrap();
    std::fs::write(system32.join("amdhip64_7.dll"), "x").unwrap();
    let installed = program_files.join("AMD").join("ROCm");
    let gpus = |named: Option<(&str, PathBuf)>| {
        let windows = Host { os: "windows".into(), arch: "x64".into(), ..Host::default() };
        windows_host(windows, &system32, &program_files, named, &[]).amd_gpus
    };

    // One SDK, 7.2, whose hipInfo lists the Strix Halo GPU.
    let v72 = sdk(me, &installed, "7.2", Some("gfx1151"));
    assert_eq!(gpus(None), ["gfx1151"], "the one SDK");

    // A newer SDK beside it that is not whole: hipBLASLt, no hipInfo. The 7.2 still answers.
    let v73 = sdk(me, &installed, "7.3", None);
    assert_eq!(gpus(None), ["gfx1151"], "a newer SDK without hipInfo does not hide the one that has it");
    assert_eq!(gpus(Some(("HIP_PATH", v72.clone()))), ["gfx1151"], "nor with HIP_PATH on the 7.2");

    // Both answer, differently: the SDK the environment names is asked first, and with none named, the newest.
    sdk(me, &installed, "7.3", Some("gfx1100"));
    assert_eq!(gpus(Some(("HIP_PATH", v72.clone()))), ["gfx1151"], "HIP_PATH names the 7.2");
    assert_eq!(gpus(Some(("BASERT_HIP_SDK", v73.clone()))), ["gfx1100"], "BASERT_HIP_SDK names the 7.3");
    assert_eq!(gpus(None), ["gfx1100"], "none named: the newest");

    // The named SDK cannot say: it was removed, or its hipInfo lists no GPU. Another that answers is asked.
    assert_eq!(gpus(Some(("HIP_PATH", installed.join("7.1")))), ["gfx1100"], "a removed SDK named");
    let elsewhere = sdk(me, &root.join("elsewhere"), "7.2", Some(""));
    assert_eq!(gpus(Some(("HIP_PATH", elsewhere))), ["gfx1100"], "a named SDK whose hipInfo lists none");

    // Without the display driver's HIP runtime no hipInfo is asked.
    std::fs::remove_file(system32.join("amdhip64_7.dll")).unwrap();
    assert!(gpus(None).is_empty(), "no driver");
    let _ = std::fs::remove_dir_all(&root);
}
