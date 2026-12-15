//! A pull's progress as the worker prints it where there is no terminal: the bytes grow as the `basert` tool fetches
//! them, against the size of the variant the tool takes, not that of the id's `default-q4`. The model the pull
//! answers with is the variant it fetched, though `default-q4` is installed beside it. A pull with `--force` that
//! replaces an install is sized by the catalog, not by the file it replaces.
//!
//! This binary plays both parts: the test, and the `basert` tool. As the tool it is a catalog with a universal
//! `default-q4` and a larger `cuda-q4mix`, and it takes the second, as basert does for a backend that has a bundle of
//! its own. It fetches as basert does: into a `.partial` in the repository's staging directory, sized before any of it
//! is written (and on Windows marked sparse first), the last chunk first; then it renames the file, moves it into the
//! install tree and removes the staging directory.

use std::io::{Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

use superfluid_adapter_kit::progress::size;

const TEST: &str = "a_pull_counts_what_is_fetched_against_the_variant_basert_takes";
const ID: &str = "basecompute/Qwen3-0.6B";
/// The variant the tool takes, and its size: chunks of a size that APFS does not fill whole on the first write.
const TAKEN: &str = "cuda-q4mix";
const TAKEN_BYTES: u64 = 48 << 20;
const DEFAULT_Q4_BYTES: u64 = 32 << 20;
const CHUNK: u64 = 8 << 20;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        ["list", "--json"] => list(false),
        ["list", "--remote", "--json"] => list(true),
        ["pull", ID, "--dry-run"] | ["pull", ID, "--force", "--dry-run"] => {
            println!("plan: pull pre-converted {ID} [{TAKEN}] from {ID}/Qwen3-0.6B-{TAKEN}.base@main (no conversion)")
        }
        ["pull", ID] | ["pull", ID, "--force"] => fetch(),
        _ if args.contains(&"--list") => println!("{TEST}: test"),
        _ => {
            a_pull_counts_what_is_fetched_against_the_variant_basert_takes();
            println!("test {TEST} ... ok");
        }
    }
}

/// Where the tool keeps its models, as the test tells it and the worker. The worker also has the tool list its
/// catalog in a models directory of its own, where nothing is installed.
fn models() -> PathBuf {
    PathBuf::from(std::env::var_os("BASERT_MODELS_DIR").expect("the models directory"))
}

fn installed() -> PathBuf {
    install_of(TAKEN)
}

/// Where the tool installs `variant` of the model.
fn install_of(variant: &str) -> PathBuf {
    models().join("basecompute").join("Qwen3-0.6B").join(variant).join("model.base")
}

/// `basert list --json`: what is installed, by variant as basert sorts it, then with `--remote` the catalog's rows
/// that are not.
fn list(remote: bool) {
    let catalog = [("default-q4", DEFAULT_Q4_BYTES), ("default-q8", 2 * DEFAULT_Q4_BYTES), (TAKEN, TAKEN_BYTES), ("cuda-q8", 2 * DEFAULT_Q4_BYTES)];
    let mut rows = Vec::new();
    let mut here: Vec<&str> = catalog.iter().map(|(variant, _)| *variant).filter(|variant| install_of(variant).is_file()).collect();
    here.sort_unstable();
    for variant in &here {
        let bytes = std::fs::metadata(install_of(variant)).unwrap().len();
        rows.push(serde_json::json!({"id": ID, "variant": variant, "size_bytes": bytes, "installed": true, "source_kind": "local", "path": install_of(variant)}));
    }
    for (variant, bytes) in catalog.into_iter().filter(|(variant, _)| remote && !here.contains(variant)) {
        rows.push(serde_json::json!({
            "id": ID, "variant": variant, "quant": variant, "size_bytes": bytes, "installed": false, "source_kind": "catalog",
            "file": format!("Qwen3-0.6B-{variant}.base"),
        }));
    }
    println!("{}", serde_json::Value::Array(rows));
}

/// `basert pull <id>`: the bundle fetched and installed, as basert's downloader does it.
fn fetch() {
    let staging = models().join(".src").join("hf").join("models--basecompute--Qwen3-0.6B");
    let blob = staging.join("blobs").join("6f1c0a");
    let partial = staging.join("blobs").join("6f1c0a.partial");
    std::fs::create_dir_all(staging.join("blobs")).unwrap();
    let mut file = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&partial).unwrap();
    sparse(&file, true);
    file.set_len(TAKEN_BYTES).unwrap();
    let chunks = TAKEN_BYTES / CHUNK;
    for index in (0..chunks).rev() {
        file.seek(SeekFrom::Start(index * CHUNK)).unwrap();
        file.write_all(&vec![7u8; CHUNK as usize]).unwrap();
        file.sync_data().unwrap();
        // The file is moved away as soon as its last chunk is in: the watcher reads that chunk where it is moved to.
        if index > 0 {
            std::thread::sleep(Duration::from_millis(300));
        }
    }
    sparse(&file, false);
    drop(file);
    std::fs::rename(&partial, &blob).unwrap();
    std::fs::create_dir_all(installed().parent().unwrap()).unwrap();
    std::fs::rename(&blob, installed()).unwrap();
    std::fs::remove_dir_all(&staging).unwrap();
}

/// Marks `file` sparse, or ordinary again, where a file has to be marked to be sparse (Windows).
fn sparse(file: &std::fs::File, sparse: bool) {
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        const FSCTL_SET_SPARSE: u32 = 0x0009_00C4;
        // FILE_SET_SPARSE_BUFFER: one BOOLEAN, SetSparse
        let (set, mut returned) = ([u8::from(sparse)], 0u32);
        // SAFETY: the one-byte input buffer and `returned` are locals, the handle is open for the call, and there is
        // no output buffer.
        let ok = unsafe {
            windows_sys::Win32::System::IO::DeviceIoControl(
                file.as_raw_handle(),
                FSCTL_SET_SPARSE,
                set.as_ptr().cast(),
                1,
                std::ptr::null_mut(),
                0,
                &mut returned,
                std::ptr::null_mut(),
            )
        };
        assert!(ok != 0, "marking the file sparse: {}", std::io::Error::last_os_error());
    }
    #[cfg(not(windows))]
    let _ = (file, sparse);
}

/// The worker's `pull <id> <args>` in `root`, with the tool on PATH: its reply, and the `pull:` lines it printed.
fn pull(root: &std::path::Path, args: &[&str]) -> (serde_json::Value, Vec<String>) {
    let bin = root.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    std::fs::copy(std::env::current_exe().expect("own path"), bin.join(format!("basert{}", std::env::consts::EXE_SUFFIX))).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_superfluid-worker-basert"))
        .args(["pull", ID])
        .args(args)
        .env("PATH", &bin)
        .env("BASERT_MODELS_DIR", root.join("models"))
        .env_remove("BASERT_CLI")
        // No libbaseRT is loaded, so there is none to find the tool beside: PATH is what finds it.
        .env("BASERT_LIB", root.join("no-libbaseRT"))
        .env("SUPERFLUID_HOME", root.join("home"))
        // The catalog sizes the pull unless the worker is told to keep off the network, and a worker that writes
        // events prints no lines.
        .env_remove("HF_HUB_OFFLINE")
        .env_remove("TRANSFORMERS_OFFLINE")
        .env_remove("SUPERFLUID_LOG_FORMAT")
        .output()
        .expect("the worker runs");
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "the pull: {said}");
    let reply: serde_json::Value = serde_json::from_slice(&out.stdout).expect("the worker's reply");
    // Without a terminal the worker prints a line once bytes have landed, then one every ten seconds, and a summary.
    (reply, said.lines().filter_map(|line| line.strip_prefix("pull: ")).map(str::to_string).collect())
}

/// Installs `bytes` bytes as `variant` of the model in `root`, as an earlier pull left it.
fn install(root: &std::path::Path, variant: &str, bytes: u64) -> PathBuf {
    let path = root.join("models").join("basecompute").join("Qwen3-0.6B").join(variant).join("model.base");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::File::create(&path).unwrap().set_len(bytes).unwrap();
    path
}

fn a_pull_counts_what_is_fetched_against_the_variant_basert_takes() {
    let (taken, default_q4) = (size(TAKEN_BYTES), size(DEFAULT_Q4_BYTES));
    assert_ne!(taken, default_q4);
    // `8.4 MB / 50 MB (16%), 34 MB/s, 1s left`: under way, against the size of the variant taken; `50 MB in 2s (34
    // MB/s)`: all of it, the chunk written just before the file was moved included, and once.
    let under_way_and_whole = |lines: &[String], why: &str| {
        let [first, .., summary] = lines else {
            panic!("a line as the pull goes and its summary: {lines:?}");
        };
        assert!(first.contains(&format!(" / {taken} (")), "the total is the {TAKEN} bundle's {taken}, {why}: {first}");
        let percent: u64 = first.split_once('(').and_then(|(_, rest)| rest.split_once("%)")).and_then(|(pct, _)| pct.parse().ok()).expect(first);
        assert!((1..100).contains(&percent), "a chunk or more of {} has landed, and not yet all: {first}", TAKEN_BYTES / CHUNK);
        assert!(!first.contains("finishing"), "{first}");
        assert!(summary.starts_with(&format!("{taken} in ")), "all {taken} fetched: {summary}");
    };

    // The universal bundle is here from an earlier pull: not the one this pull takes, and not the one it answers with.
    let root = std::env::temp_dir().join(format!("superfluid-basert-pull-progress-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    install(&root, "default-q4", 4);
    let (reply, lines) = pull(&root, &[]);
    let fetched = root.join("models").join("basecompute").join("Qwen3-0.6B").join(TAKEN).join("model.base");
    assert_eq!(reply["path"], serde_json::json!(fetched), "the bundle the pull fetched, not the default-q4 beside it: {reply}");
    under_way_and_whole(&lines, &format!("not default-q4's {default_q4}"));
    let _ = std::fs::remove_dir_all(&root);

    // An older, smaller file of the variant is installed, and `--force` replaces it: the bar is the catalog's size of
    // what is fetched, not the size of the file on disk.
    let root = std::env::temp_dir().join(format!("superfluid-basert-pull-progress-force-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let older = install(&root, TAKEN, CHUNK);
    let (reply, lines) = pull(&root, &["--force"]);
    assert_eq!(reply["path"], serde_json::json!(older), "{reply}");
    assert_eq!(std::fs::metadata(&older).unwrap().len(), TAKEN_BYTES, "the install is the file fetched");
    under_way_and_whole(&lines, &format!("not the {} of the file replaced", size(CHUNK)));
    let _ = std::fs::remove_dir_all(&root);
}
