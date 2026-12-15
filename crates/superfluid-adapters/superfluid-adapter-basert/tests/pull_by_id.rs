//! A model named by its id is found through the `basert` tool, which the worker looks for by the name the tool's
//! file has on this system: `basert`, and `basert.exe` on Windows. The worker's `pull` is run as `superfluid serve
//! <id>` runs it, with the tool in a directory of PATH.
//!
//! With several variants of the id installed, the one served is the one basert takes for the pull: the width
//! `--target` names, else q4, and of that width the bundle of this machine's backend before the one for every
//! backend. After a pull that is the variant basert planned. Offline it is chosen among what `basert list --json`
//! holds and nothing else: the tool is started for its list alone, so nothing of the lookup can reach the Hub.
//!
//! This binary plays both parts: the test, and the `basert` tool, which lists the installs the test names and writes
//! down each way it is started.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const TEST: &str = "a_model_id_is_found_through_the_basert_tool_on_path";
const ID: &str = "basecompute/Qwen3-0.6B-BaseQuant";
/// The installs the tool lists, as the test names them: `variant=path`, one to a line.
const INSTALLED: &str = "PULL_BY_ID_INSTALLED";
/// The variant the tool plans for a pull, and finds installed when it is asked to pull.
const PLANNED: &str = "PULL_BY_ID_PLANNED";
/// The file the tool writes each of its command lines to.
const STARTED: &str = "PULL_BY_ID_STARTED";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "list" || a == "pull") {
        return basert(&args);
    }
    if args.iter().any(|a| a == "--list") {
        println!("{TEST}: test");
        return;
    }
    a_model_id_is_found_through_the_basert_tool_on_path();
    println!("test {TEST} ... ok");
}

/// The `basert` tool: `list --json` (and `--remote`, its catalog holding nothing more), `pull <id> .. --dry-run`
/// and `pull <id> ..`.
fn basert(args: &[String]) {
    use std::io::Write;
    let started = std::env::var_os(STARTED).expect("where the tool writes how it was started");
    let mut log = std::fs::OpenOptions::new().create(true).append(true).open(started).unwrap();
    writeln!(log, "{}", args.join(" ")).unwrap();
    let installed = std::env::var(INSTALLED).expect("the installs the tool lists");
    let installed: Vec<(&str, &str)> = installed.lines().filter_map(|line| line.split_once('=')).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        ["list", "--json"] | ["list", "--remote", "--json"] => {
            let rows: Vec<serde_json::Value> = installed
                .iter()
                .map(|(variant, path)| serde_json::json!({"id": ID, "variant": variant, "size_bytes": 4, "installed": true, "source_kind": "local", "path": path}))
                .collect();
            println!("{}", serde_json::Value::Array(rows));
        }
        ["pull", ID, ..] => {
            // What basert says of a variant it has: its plan on stdout, and for the pull itself a line on stderr.
            let planned = std::env::var(PLANNED).ok();
            let Some((planned, path)) = planned.as_deref().and_then(|planned| installed.iter().find(|(variant, _)| *variant == planned)) else {
                std::process::exit(1);
            };
            match args.last() {
                Some(&"--dry-run") => println!("plan: {ID} [{planned}] already installed at {path}"),
                _ => eprintln!("{ID} [{planned}] already installed: {path}"),
            }
        }
        _ => std::process::exit(2),
    }
}

/// One run of the worker's `pull`, and how the tool was started for it.
struct Pulled {
    out: Output,
    started: Vec<String>,
}

impl Pulled {
    /// The model file the worker answered with.
    fn path(&self) -> PathBuf {
        assert!(self.out.status.success(), "{}", String::from_utf8_lossy(&self.out.stderr));
        let reply: serde_json::Value = serde_json::from_slice(&self.out.stdout).expect("the worker's reply");
        PathBuf::from(reply["path"].as_str().unwrap_or_else(|| panic!("a path: {reply}")))
    }
}

/// The worker's `pull <id> <args>`, with the tool in `path` holding `installed` and planning `planned`.
fn pull(path: &Path, root: &Path, installed: &[(&str, &Path)], planned: Option<&str>, args: &[&str]) -> Pulled {
    let started = root.join("started.log");
    let _ = std::fs::remove_file(&started);
    let installed: Vec<String> = installed.iter().map(|(variant, file)| format!("{variant}={}", file.display())).collect();
    let mut worker = Command::new(env!("CARGO_BIN_EXE_superfluid-worker-basert"));
    match planned {
        Some(planned) => worker.env(PLANNED, planned),
        None => worker.env_remove(PLANNED),
    };
    let out = worker
        .arg("pull")
        .arg(ID)
        .args(args)
        .env("PATH", path)
        .env(INSTALLED, installed.join("\n"))
        .env(STARTED, &started)
        .env_remove("BASERT_CLI")
        // No libbaseRT is loaded, so there is none to find the tool beside: PATH is what finds it.
        .env("BASERT_LIB", root.join("no-libbaseRT"))
        .env("SUPERFLUID_HOME", root.join("home"))
        // A pull is watched in the tool's models directory: one of this test's own.
        .env("BASERT_MODELS_DIR", root.join("cache"))
        .env_remove("HF_HUB_OFFLINE")
        .env_remove("TRANSFORMERS_OFFLINE")
        .env_remove("SUPERFLUID_LOG_FORMAT")
        .output()
        .expect("the worker runs");
    let started = std::fs::read_to_string(&started).unwrap_or_default().lines().map(str::to_string).collect();
    Pulled { out, started }
}

fn a_model_id_is_found_through_the_basert_tool_on_path() {
    let root = std::env::temp_dir().join(format!("superfluid-basert-pull-by-id-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let (bin, empty) = (root.join("bin"), root.join("empty"));
    std::fs::create_dir_all(&bin).unwrap();
    std::fs::create_dir_all(&empty).unwrap();
    let tool = bin.join(format!("basert{}", std::env::consts::EXE_SUFFIX));
    std::fs::copy(std::env::current_exe().expect("own path"), &tool).unwrap();
    let models = root.join("models");
    let (q4, q8, f16, cuda_q4) = (models.join("Q4.base"), models.join("Q8.base"), models.join("F16.base"), models.join("cuda-q4mix.base"));
    let only_its_list = ["list --json".to_string()];

    let found = pull(&bin, &root, &[("default-q4", &q4)], None, &["--offline"]);
    assert!(found.out.status.success(), "the tool is on PATH as {}: {}", tool.display(), String::from_utf8_lossy(&found.out.stderr));
    assert_eq!(found.path(), q4);

    // With no tool there, the worker names the file it looked for.
    let none = pull(&empty, &root, &[("default-q4", &q4)], None, &["--offline"]);
    let why = String::from_utf8_lossy(&none.out.stderr);
    assert!(!none.out.status.success() && why.contains(&format!("no basert{} beside libbaseRT or on PATH", std::env::consts::EXE_SUFFIX)), "{why}");

    // Offline, with the bundle of a backend installed beside the universal one: the backend's own where this is
    // its machine (basert's client is CUDA's everywhere but on macOS), and the tool is asked for its list alone.
    let both = [("cuda-q4mix", cuda_q4.as_path()), ("default-q4", q4.as_path())];
    let own = if cfg!(target_os = "macos") { &q4 } else { &cuda_q4 };
    for args in [&["--offline"][..], &["--offline", "--force"]] {
        let offline = pull(&bin, &root, &both, Some("cuda-q4mix"), args);
        assert_eq!(&offline.path(), own, "{args:?}");
        assert_eq!(offline.started, only_its_list, "{args:?}: offline, basert is asked for what it holds and nothing else");
    }

    // A width named with `--target` is the variant of that width, whichever others are installed: the same one
    // offline, where it is chosen among the installed, and after a pull, where basert planned it.
    for others in [("default-f16", f16.as_path()), ("default-q4", q4.as_path()), ("cuda-q4mix", cuda_q4.as_path())] {
        let installed = [others, ("default-q8", q8.as_path())];
        let offline = pull(&bin, &root, &installed, Some("default-q8"), &["--offline", "--target", "base-q8"]);
        assert_eq!(offline.path(), q8, "offline, beside {}", others.0);
        assert_eq!(offline.started, only_its_list, "beside {}: offline, basert is asked for what it holds and nothing else", others.0);
        let online = pull(&bin, &root, &installed, Some("default-q8"), &["--target", "base-q8"]);
        assert_eq!(online.path(), q8, "after a pull, beside {}", others.0);
        assert!(online.started.iter().any(|line| line.ends_with("--target base-q8 --dry-run")), "a pull asks basert its plan: {:?}", online.started);
    }
    // No variant of the width named, offline: as a bare id was picked before, and still nothing but the list.
    let offline = pull(&bin, &root, &[("default-f16", &f16), ("default-q4", &q4)], None, &["--offline", "--target", "base-q8"]);
    assert_eq!((offline.path(), &offline.started[..]), (q4.clone(), &only_its_list[..]));
    let _ = std::fs::remove_dir_all(&root);
}
