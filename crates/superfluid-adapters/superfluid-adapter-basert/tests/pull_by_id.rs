//! A model named by its id is found through the `basert` tool, which the worker looks for by the name the tool's
//! file has on this system: `basert`, and `basert.exe` on Windows. The worker's `pull` is run as `superfluid serve
//! <id>` runs it, offline, with the tool in a directory of PATH.
//!
//! With two variants of the id installed, the one served is the one basert takes for the bare id: where the machine's
//! backend has a bundle of its own (`cuda-q4mix`), that one and not `default-q4`. basert says which, from the catalog
//! it has, without the network.
//!
//! This binary plays both parts: the test, and the `basert` tool when it is started as `basert list --json` or
//! `basert pull <id> --dry-run`.

use std::path::Path;
use std::process::{Command, Output};

const TEST: &str = "a_model_id_is_found_through_the_basert_tool_on_path";
const ID: &str = "basecompute/Qwen3-0.6B-BaseQuant";
/// The model file the tool lists, as the test names it.
const MODEL: &str = "PULL_BY_ID_MODEL";
/// The backend's own bundle of the model, when the test has the tool hold one as well.
const NATIVE: &str = "PULL_BY_ID_NATIVE";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args == ["list", "--json"] {
        let model = std::env::var(MODEL).expect("the model the tool lists");
        let mut installed = vec![serde_json::json!({"id": ID, "variant": "default-q4", "installed": true, "path": model})];
        if let Ok(native) = std::env::var(NATIVE) {
            installed.push(serde_json::json!({"id": ID, "variant": "cuda-q4mix", "installed": true, "path": native}));
        }
        println!("{}", serde_json::Value::Array(installed));
        return;
    }
    if args == ["pull", ID, "--dry-run"] {
        // What basert plans for the bare id where it holds the backend's own bundle. An offline lookup may ask it of
        // the catalog basert has, and of nothing else: asked without that, this tool has no answer.
        let (Ok(native), true) = (std::env::var(NATIVE), std::env::var_os("BASERT_CATALOG_OFFLINE").is_some()) else {
            std::process::exit(1);
        };
        println!("plan: {ID} [cuda-q4mix] already installed at {native}");
        return;
    }
    if args.iter().any(|a| a == "--list") {
        println!("{TEST}: test");
        return;
    }
    a_model_id_is_found_through_the_basert_tool_on_path();
    println!("test {TEST} ... ok");
}

fn pull(path: &Path, root: &Path, model: &Path, native: Option<&Path>) -> Output {
    let mut worker = Command::new(env!("CARGO_BIN_EXE_superfluid-worker-basert"));
    match native {
        Some(native) => worker.env(NATIVE, native),
        None => worker.env_remove(NATIVE),
    };
    worker
        .args(["pull", ID, "--offline"])
        .env("PATH", path)
        .env(MODEL, model)
        .env_remove("BASERT_CLI")
        .env_remove("BASERT_CATALOG_OFFLINE")
        // No libbaseRT is loaded, so there is none to find the tool beside: PATH is what finds it.
        .env("BASERT_LIB", root.join("no-libbaseRT"))
        .env("SUPERFLUID_HOME", root.join("home"))
        .output()
        .expect("the worker runs")
}

fn a_model_id_is_found_through_the_basert_tool_on_path() {
    let root = std::env::temp_dir().join(format!("superfluid-basert-pull-by-id-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let (bin, empty) = (root.join("bin"), root.join("empty"));
    std::fs::create_dir_all(&bin).unwrap();
    std::fs::create_dir_all(&empty).unwrap();
    let tool = bin.join(format!("basert{}", std::env::consts::EXE_SUFFIX));
    std::fs::copy(std::env::current_exe().expect("own path"), &tool).unwrap();
    let model = root.join("models").join("Qwen3-0.6B.base");

    let out = pull(&bin, &root, &model, None);
    assert!(out.status.success(), "the tool is on PATH as {}: {}", tool.display(), String::from_utf8_lossy(&out.stderr));
    let reply: serde_json::Value = serde_json::from_slice(&out.stdout).expect("the worker's reply");
    assert_eq!(reply["path"], serde_json::json!(model), "{reply}");

    // With the backend's own bundle installed beside `default-q4`, the bare id is the one basert takes.
    let native = root.join("models").join("Qwen3-0.6B-cuda-q4mix.base");
    let out = pull(&bin, &root, &model, Some(&native));
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let reply: serde_json::Value = serde_json::from_slice(&out.stdout).expect("the worker's reply");
    assert_eq!(reply["path"], serde_json::json!(native), "the variant basert takes, not default-q4: {reply}");

    // With no tool there, the worker names the file it looked for.
    let out = pull(&empty, &root, &model, None);
    let why = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success() && why.contains(&format!("no basert{} beside libbaseRT or on PATH", std::env::consts::EXE_SUFFIX)), "{why}");
    let _ = std::fs::remove_dir_all(&root);
}
