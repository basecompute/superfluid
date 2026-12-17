//! What installing basert fetches.

use superfluid_adapter_kit::install::{fetch_json, source_name, version_key, Asset, Candidate, Host, Plan, Request, Unlisted};
use serde_json::Value;

fn recipe() -> Value {
    serde_json::from_str(include_str!("../recipe.json")).expect("recipe.json is JSON")
}

/// A release this adapter installs on its own: its bundles with their digests, and the ABI number its engine states (none for 0.3.x).
#[derive(Debug, Clone)]
pub struct Pin {
    pub version: String,
    pub abi: Option<u32>,
    pub assets: Vec<Asset>,
}

pub fn pinned() -> Vec<Pin> {
    let r = recipe();
    let url = |version: &str, name: &str| r["release"].as_str().unwrap_or_default().replace("{version}", version).replace("{name}", name);
    r["pinned"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|p| {
                    let version = p["version"].as_str()?.to_string();
                    let assets = p["assets"]
                        .as_array()?
                        .iter()
                        .filter_map(|x| {
                            let name = x["name"].as_str()?.to_string();
                            Some(Asset { url: url(&version, &name), sha256: Some(x["sha256"].as_str()?.to_string()), size: x["size"].as_u64(), name })
                        })
                        .collect();
                    Some(Pin { abi: p["abi"].as_u64().map(|n| n as u32), version, assets })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The pins this build drives, the ones that install without `--untested`: `compat` names these and no others, as a
/// pin of another line stays in the recipe for `--untested` and `superfluid runtime versions` to say why it does not.
pub fn driven(pins: &[Pin]) -> Vec<&Pin> {
    use superfluid_engine_ffi::libbasert::{abi_built_for, compatible};
    pins.iter().filter(|p| compatible(p.abi, abi_built_for(), &p.version).is_ok()).collect()
}

/// The first baseRT whose engine states an ABI number. A release from it on with no
/// number in its metadata is missing the marker, not stating none.
const FIRST_NUMBERED: &str = "0.4.0";

fn marker_missing(version: &str, abi: Option<u32>) -> bool {
    abi.is_none() && version_key(version) >= version_key(FIRST_NUMBERED)
}

const NO_MARKER: &str = "its release metadata carries no engine ABI (no `basert-engine-abi-<N>.txt` beside its bundles, \
                         nor an `abi` in this superfluid's pin), which every baseRT from 0.4.0 on states";

/// The ABI number a release states beside its bundles, as `basert-engine-abi-<N>.txt`.
fn abi_marked(release: &Value) -> Option<u32> {
    release["assets"].as_array()?.iter().find_map(|a| a["name"].as_str()?.strip_prefix("basert-engine-abi-")?.strip_suffix(".txt")?.parse().ok())
}

/// The AMD GPUs baseRT's ROCm engine carries kernels for, one bundle for both: Strix Halo and Strix Point.
const ROCM_GPUS: [&str; 2] = ["gfx1151", "gfx1150"];

/// The ROCm release the ROCm engine is linked against, which it finds at `/opt/rocm/core-<version>`.
const ROCM_RUNTIME: &str = "10.0";

/// The first baseRT whose Linux ROCm bundle carries that runtime in `rocm/lib` beside the engine (the HIP runtime,
/// hipBLAS, hipBLASLt and rocBLAS with their kernels for both Strix GPUs, and what they load), which the engine looks
/// in first: from it a Linux machine needs only the amdgpu kernel driver, not AMD's ROCm packages.
const ROCM_BUNDLED_FROM: &str = "0.6.1";

/// The HIP SDK release the Windows engine is linked against. From 0.6.0 its bundle carries the SDK's hipBLAS, hipBLASLt
/// and rocBLAS beside the engine, so the machine needs only AMD's display driver (the HIP runtime); the engine loads
/// them from an SDK only when `BASERT_HIP_SDK` names one.
const WINDOWS_HIP_SDK: &str = "7.2";

fn platform(host: &Host) -> Result<(&'static str, &'static str), String> {
    let strix = |g: &String| ROCM_GPUS.contains(&g.as_str());
    match (host.os.as_str(), host.arch.as_str()) {
        ("macos", "arm64") => Ok(("macos-arm64", "metal")),
        ("linux", "arm64") if host.nvidia_driver.is_some() => Ok(("linux-arm64-cuda", "cuda")),
        // The engine runs on HIP device 0 and refuses a GPU it has no kernels for, so device 0 decides, not any GPU.
        ("linux", "x64") if !host.amd_order_unknown && host.amd_gpus.first().is_some_and(strix) => Ok(("linux-x64-rocm", "rocm")),
        // A visibility variable names GPUs by UUID: which one is device 0 is not known here, so the engine's own check of
        // device 0 at start decides rather than a guess from the node order.
        ("linux", "x64") if host.amd_order_unknown && host.amd_gpus.iter().any(strix) => Ok(("linux-x64-rocm", "rocm")),
        // Windows: the same Strix engine on the display driver's HIP runtime. A HIP SDK's hipInfo lists the GPUs in HIP's
        // order; without one the display adapters name them, and with more than one AMD GPU which is device 0 is the
        // engine's own check at start to settle.
        ("windows", "x64") if host.hip_driver && !host.amd_order_unknown && host.amd_gpus.first().is_some_and(strix) => Ok(("windows-x64-rocm", "rocm")),
        ("windows", "x64") if host.hip_driver && host.amd_order_unknown && host.amd_gpus.iter().any(strix) => Ok(("windows-x64-rocm", "rocm")),
        // A Strix GPU without the driver's HIP runtime: the driver is what to install.
        ("windows", "x64") if !host.hip_driver && host.amd_gpus.iter().any(strix) => Err(windows_driver_missing(host)),
        // With no GPU named, one was not found unsupported: on a machine with AMD's driver or an SDK, say what is missing.
        ("windows", "x64") if host.amd_gpus.is_empty() && (host.hip_driver || !windows_sdks(host).is_empty()) => Err(windows_gpu_unnamed(host)),
        ("linux", "x64") if host.amd_gpus.iter().any(strix) => {
            let i = host.amd_gpus.iter().position(strix).unwrap_or(0);
            // HIP_VISIBLE_DEVICES counts the GPUs ROCR_VISIBLE_DEVICES leaves, not the order an earlier HIP list made.
            let selector = host.amd_hip_indices.get(i).copied().unwrap_or(i);
            Err(format!(
                "baseRT's ROCm engine runs on HIP device 0, which is {} here; the {} is HIP device {i}. Run superfluid with \
                 HIP_VISIBLE_DEVICES={selector} to make it device 0, when it installs and when it serves",
                host.amd_gpus[0], host.amd_gpus[i]
            ))
        }
        _ => Err(format!(
            "baseRT publishes engines for Apple silicon, for Linux arm64 with an NVIDIA GPU, and for Linux and Windows x86-64 \
             with an AMD Strix Halo or Strix Point GPU ({}); this is {}",
            ROCM_GPUS.join(", "),
            host.describe()
        )),
    }
}

/// Why a Windows machine with a Strix GPU cannot take the engine: the display driver's HIP runtime, which it runs on,
/// is not here.
fn windows_driver_missing(host: &Host) -> String {
    format!(
        "baseRT's ROCm engine for Windows runs on the HIP runtime AMD's display driver installs (amdhip64_7.dll in System32), \
         which is not here: install or update AMD's display driver (AMD Software: Adrenalin Edition, https://www.amd.com/en/support), \
         then `superfluid runtime install basert` again; this is {}",
        host.describe()
    )
}

/// Why a Windows machine with AMD's display driver or a HIP SDK has no GPU named: the part that is missing, which the
/// engine needs as well.
fn windows_gpu_unnamed(host: &Host) -> String {
    let runs_on = format!("runs on an AMD Strix Halo or Strix Point GPU ({})", ROCM_GPUS.join(", "));
    let sdks = windows_sdks(host);
    let (here, are) = (sdks.join(" and "), if sdks.len() == 1 { "is" } else { "are" });
    let again = "then `superfluid runtime install basert` again";
    if sdks.is_empty() {
        format!(
            "AMD's display driver is here, but Windows lists no AMD GPU among its display adapters, and baseRT's ROCm engine \
             for Windows {runs_on}; this is {}",
            host.describe()
        )
    } else if !host.hip_driver {
        format!(
            "AMD's {here} {are} here, but the display driver's HIP runtime (amdhip64_7.dll in System32) is not, and baseRT's \
             ROCm engine for Windows runs on it: install or update AMD's display driver (AMD Software: Adrenalin Edition), {again}. \
             The engine {runs_on}; this is {}",
            host.describe()
        )
    } else {
        format!(
            "AMD's display driver and {here} are here, but neither hipInfo nor Windows' display adapters name an AMD GPU, and \
             baseRT's ROCm engine for Windows {runs_on}; this is {}",
            host.describe()
        )
    }
}

/// The HIP SDKs on a Windows host, each as it is told from the others: by its release, or by its directory when that
/// is not named for one (an SDK the environment names may be anywhere). The named one is first; a directory that is
/// named and has neither library in it is no SDK.
fn windows_sdks(host: &Host) -> Vec<String> {
    let named = host.hip_sdk_named.as_ref().map(|(_, sdk)| sdk).filter(|sdk| sdk.hipblas || sdk.hipblaslt);
    let mut told: Vec<String> = Vec::new();
    for sdk in named.into_iter().chain(&host.hip_sdks) {
        let one = match &sdk.release {
            Some(release) => format!("HIP SDK {release}"),
            None => format!("HIP SDK in {}", sdk.dir.display()),
        };
        if !told.contains(&one) {
            told.push(one);
        }
    }
    told
}

/// What is wrong with the HIP SDK baseRT's Windows engine is told to load, or None when it is told none or one it will
/// load. The bundle carries hipBLAS, hipBLASLt and rocBLAS beside the engine, which loads them from there; only
/// `BASERT_HIP_SDK` sends it to an SDK instead (`bin\hipblaslt.dll` and `bin\hipblas.dll`, from that one directory,
/// with no other place to look). `HIP_PATH`, which the SDK's installer sets, no longer does.
fn windows_sdk_missing(host: &Host) -> Option<String> {
    let (var, sdk) = host.hip_sdk_named.as_ref().filter(|(var, _)| var == "BASERT_HIP_SDK")?;
    let again = "then `superfluid runtime install basert` again";
    let here = host.describe();
    let dir = sdk.dir.display();
    let from = format!(
        "baseRT's ROCm engine for Windows loads hipBLAS and hipBLASLt from the directory {var} names when it is set (its \
         bundle carries them otherwise)"
    );
    let unset = format!("or unset {var} to use the bundle's own");
    if !sdk.hipblas && !sdk.hipblaslt {
        return Some(format!(
            "{from}, and {var} names {dir}, where there is no HIP SDK (neither bin\\hipblas.dll nor bin\\hipblaslt.dll): point {var} \
             at the HIP SDK {WINDOWS_HIP_SDK}, {unset}, {again}; this is {here}"
        ));
    }
    let lacks = match (sdk.hipblas, sdk.hipblaslt) {
        (false, true) => Some(r"bin\hipblas.dll"),
        (true, false) => Some(r"bin\hipblaslt.dll"),
        _ => None,
    };
    if let Some(dll) = lacks {
        return Some(format!(
            "{from}, both from that one directory, and {var} names {dir}, which has no {dll}: repair or reinstall that SDK, \
             {unset}, {again}; this is {here}"
        ));
    }
    match sdk.release.as_deref() {
        Some(release) if release != WINDOWS_HIP_SDK => Some(format!(
            "{from}, and {var} names the HIP SDK {release} ({dir}): point {var} at the HIP SDK {WINDOWS_HIP_SDK}, {unset}, {again}; \
             this is {here}"
        )),
        _ => None,
    }
}

/// What a release's engine needs here beyond itself: for the ROCm engine of a Linux release before ROCM_BUNDLED_FROM,
/// AMD's ROCm runtime where it was linked to find it.
fn runtime_missing(host: &Host, backend: &str, version: &str) -> Option<String> {
    if backend == "rocm" && host.os == "windows" {
        return windows_sdk_missing(host);
    }
    let bundled = version_key(version) >= version_key(ROCM_BUNDLED_FROM);
    (backend == "rocm" && !bundled && !host.rocm_runtimes.iter().any(|v| v == ROCM_RUNTIME)).then(|| {
        format!(
            "baseRT's ROCm engine runs on AMD's ROCm {ROCM_RUNTIME} runtime, which it finds at /opt/rocm/core-{ROCM_RUNTIME}, and this is {}: \
             install ROCm {ROCM_RUNTIME} (AMD's amdrocm packages, with the BLAS kernels for this GPU), then `superfluid runtime install basert` again, \
             or install baseRT {ROCM_BUNDLED_FROM} or later, whose bundle carries that runtime",
            host.describe()
        )
    })
}

fn minor(v: &str) -> Vec<u64> {
    version_key(v).into_iter().take(2).collect()
}

pub fn version_of(name: &str) -> Option<String> {
    let v = name.strip_prefix("basert-engine-")?.strip_suffix(".tar.gz")?.rsplit('-').next()?;
    (!v.is_empty() && v.chars().next()?.is_ascii_digit()).then(|| v.to_string())
}

pub fn plan(req: &Request, host: &Host) -> Result<Vec<Plan>, String> {
    let pins = pinned();
    // With no version named the newest release is wanted, which only the listing knows; offline the pins answer.
    if req.version.is_none() && req.from.is_none() {
        return plan_newest(req, host, &pins, fetch_json(recipe()["releases"].as_str().unwrap_or_default()));
    }
    plan_with(req, host, &pins, &Value::Null).or_else(|why| {
        if req.from.is_some() {
            return Err(why);
        }
        let releases = fetch_json(recipe()["releases"].as_str().unwrap_or_default())?;
        plan_with(req, host, &pins, &releases)
    })
}

/// The newest release this build drives, from the listing as fetched; when the fetch failed, the newest pin, and the plan
/// says so (`offline`), so that an update is not judged against a pin an installed release is already past.
pub fn plan_newest(req: &Request, host: &Host, pins: &[Pin], listing: Result<Value, String>) -> Result<Vec<Plan>, String> {
    match listing {
        Ok(releases) => plan_with(req, host, pins, &releases),
        Err(listing) => {
            let mut plans = plan_with(req, host, pins, &Value::Null).map_err(|why| format!("{why} ({listing})"))?;
            for p in &mut plans {
                p.why = format!("{} (the newest pinned: {listing})", p.why);
                p.offline = Some(listing.clone());
            }
            Ok(plans)
        }
    }
}

/// What installs beyond the pins without `--untested`: any release this build drives, which `plan` finds in the release listing,
/// the newest of them when no version is named. Which releases those are follows from the engine ABI this build drives alone
/// (the minor it was built for, before ABI numbers), which is what the rule asks.
pub fn unlisted() -> Unlisted {
    use superfluid_engine_ffi::libbasert::{abi_built_for, BUILT_FOR};
    let (newest, requires) = match abi_built_for() {
        Some(n) => (format!("the newest release that states engine ABI {n}"), format!("engine ABI {n}")),
        None => {
            let minor = minor(BUILT_FOR).iter().map(u64::to_string).collect::<Vec<_>>().join(".");
            (format!("the newest baseRT {minor}.x release"), format!("baseRT {minor}.x"))
        }
    };
    let describe = format!("with no version it installs {newest}, listed or not; a release this build does not drive installs with --untested");
    Unlisted { describe, requires }
}

/// The pinned engines, newest first, each planned from the pins alone: the driven ones install, the others say why not.
pub fn versions(host: &Host) -> Vec<Candidate> {
    versions_with(host, &pinned())
}

pub fn versions_with(host: &Host, pins: &[Pin]) -> Vec<Candidate> {
    use superfluid_engine_ffi::libbasert::{abi_built_for, compatible, unnumbered_minor_for, BUILT_FOR};
    let mut pins: Vec<&Pin> = pins.iter().collect();
    pins.sort_by_key(|p| std::cmp::Reverse(version_key(&p.version)));
    let not_driven = |version: &str, abi: Option<u32>| -> String {
        let why = match (abi, abi_built_for()) {
            (Some(n), Some(w)) => format!("states engine ABI {n}; this build drives ABI {w}"),
            (None, Some(w)) if marker_missing(version, abi) => format!("{NO_MARKER}; this build drives ABI {w}"),
            (None, Some(w)) => match unnumbered_minor_for(w) {
                Some(minor) => format!("states no engine ABI and is not a {minor}.x engine; this build drives ABI {w}"),
                None => format!("states no engine ABI; this build drives ABI {w}"),
            },
            (_, None) => format!("is not a baseRT {}.x engine, which this build drives", minor(BUILT_FOR).iter().map(u64::to_string).collect::<Vec<_>>().join(".")),
        };
        format!("{why} (--untested installs it anyway)")
    };
    pins.into_iter()
        .map(|pin| {
            let version = pin.version.clone();
            let here = if compatible(pin.abi, abi_built_for(), &version).is_err() {
                Err(not_driven(&version, pin.abi))
            } else {
                let req = Request { version: Some(version.clone()), ..Request::default() };
                plan_with(&req, host, std::slice::from_ref(pin), &Value::Null).and_then(|mut plans| {
                    if plans.is_empty() {
                        return Err("nothing to install here".to_string());
                    }
                    Ok(plans.remove(0))
                })
            };
            Candidate { version, here }
        })
        .collect()
}

pub fn plan_with(req: &Request, host: &Host, pins: &[Pin], releases: &Value) -> Result<Vec<Plan>, String> {
    use superfluid_engine_ffi::libbasert::{abi_built_for, compatible, unnumbered_minor_for, BUILT_FOR};
    let (part, backend) = platform(host)?;
    if let Some(backend_asked) = &req.backend {
        if backend_asked != backend {
            return Err(format!("baseRT's engine runs on {backend} here, not {backend_asked}"));
        }
    }
    let drives = |v: &str, abi: Option<u32>| compatible(abi, abi_built_for(), v).is_ok();
    let refuse_untested = |v: &str, abi: Option<u32>| -> Result<(), String> {
        match compatible(abi, abi_built_for(), v) {
            Ok(()) => Ok(()),
            Err(_) if req.untested => Ok(()),
            // The library was never asked: the number is missing from what was published about it.
            Err(_) if marker_missing(v, abi) => {
                Err(format!("basert {v} is not an engine this adapter can tell it drives: {NO_MARKER}; pass --untested to install it anyway"))
            }
            Err(why) => Err(format!("basert {v} is not an engine this adapter drives (libbaseRT {why}); pass --untested to install it anyway")),
        }
    };
    let what_it_drives = || match abi_built_for() {
        Some(n) => match unnumbered_minor_for(n) {
            Some(minor) => format!("engine ABI {n}, or a {minor}.x engine that states none"),
            None => format!("engine ABI {n}"),
        },
        None => format!("baseRT {}.x", minor(BUILT_FOR).iter().map(u64::to_string).collect::<Vec<_>>().join(".")),
    };
    let engine = |v: &str| format!("basert-engine-{part}-{v}.tar.gz");
    let pin_of = |v: &str| pins.iter().find(|p| p.version == v);
    let pin = |v: &str| pin_of(v).and_then(|p| p.assets.iter().find(|a| a.name == engine(v))).cloned();
    if let Some(from) = &req.from {
        let name = source_name(from, host.os == "windows").to_string();
        let version = req.version.clone().or_else(|| version_of(&name)).unwrap_or_else(|| "custom".into());
        let abi = pin_of(&version).and_then(|p| p.abi);
        refuse_untested(&version, abi)?;
        let known = pin(&version).filter(|a| a.name == name);
        return Ok(vec![Plan {
            id: "basert".into(),
            install: format!("{version}-{backend}"),
            assets: vec![Asset {
                name,
                url: from.clone(),
                sha256: req.sha256.clone().or_else(|| known.as_ref().and_then(|a| a.sha256.clone())),
                size: known.and_then(|a| a.size),
            }],
            tested: drives(&version, abi),
            why: format!("{from}, as named"),
            version,
            backend: backend.into(),
            offline: None,
            extra: Value::Null,
        }]);
    }
    let prerelease: Vec<String> = releases
        .as_array()
        .into_iter()
        .flatten()
        .filter(|r| r["prerelease"].as_bool().unwrap_or(false))
        .filter_map(|r| Some(r["tag_name"].as_str()?.trim_start_matches('v').to_string()))
        .collect();
    // ISO days compare as text.
    let too_new: Vec<String> = match &req.published_by {
        Some(day) => releases
            .as_array()
            .into_iter()
            .flatten()
            .filter(|r| !r["published_at"].as_str().and_then(|at| at.get(..10)).is_some_and(|at| at <= day.as_str()))
            .filter_map(|r| Some(r["tag_name"].as_str()?.trim_start_matches('v').to_string()))
            .collect(),
        None => Vec::new(),
    };
    let mut published: Vec<(String, Option<u32>, Asset)> = releases
        .as_array()
        .map(|rs| {
            rs.iter()
                .filter(|r| !r["draft"].as_bool().unwrap_or(false))
                .filter_map(|r| {
                    let version = r["tag_name"].as_str()?.trim_start_matches('v').to_string();
                    let want = engine(&version);
                    let a = r["assets"].as_array()?.iter().find(|a| a["name"] == want.as_str())?;
                    // GitHub's own digest of the file as uploaded, the one the release's `.sha256` states too.
                    let sha256 = a["digest"].as_str().and_then(|d| d.strip_prefix("sha256:")).map(str::to_string);
                    let asset = Asset { name: want, url: a["browser_download_url"].as_str()?.to_string(), sha256, size: a["size"].as_u64() };
                    Some((version, abi_marked(r), asset))
                })
                .collect()
        })
        .unwrap_or_default();
    published.sort_by_key(|(v, _, _)| std::cmp::Reverse(version_key(v)));
    let newest = published.first().map(|(v, _, _)| v.clone()).unwrap_or_else(|| "none".into());
    let checked = |version: String, asset: Asset| -> Result<(String, Asset), String> {
        if let Some(pinned) = pin(&version) {
            let sha256 = req.sha256.clone().or(pinned.sha256.clone());
            return Ok((version, Asset { sha256, ..pinned }));
        }
        match req.sha256.clone().or(asset.sha256.clone()) {
            Some(sha) => Ok((version, Asset { sha256: Some(sha), ..asset })),
            None => Err(format!(
                "basert {version} has no SHA-256 pinned in this superfluid, and GitHub lists none for its engine: check the engine's \
                 SHA-256 (baseRT publishes it as {}.sha256) and pass it with --version {version} --sha256 <digest>",
                asset.name
            )),
        }
    };
    let mut pinned_here: Vec<(String, Option<u32>, Asset)> = pins.iter().filter_map(|p| Some((p.version.clone(), p.abi, pin(&p.version)?))).collect();
    pinned_here.sort_by_key(|(v, _, _)| std::cmp::Reverse(version_key(v)));
    let (version, abi, asset) = match &req.version {
        Some(v) => {
            let v = v.trim_start_matches('v');
            let found = pinned_here.into_iter().chain(published).find(|(have, _, _)| have == v).ok_or_else(|| {
                format!("baseRT publishes no basert {v} engine for {part} (the newest is {newest})")
            })?;
            refuse_untested(v, found.1)?;
            let (version, asset) = checked(found.0, found.2)?;
            (version, found.1, asset)
        }
        None => {
            // The newest this build drives, pinned or not; a pin stays ahead of the listed copy of its own version, and a
            // pre-release is installed only when named. Asked for what was out by a day (an automatic update under a
            // wait), a release listed for a later day, or for none, is passed over; the pins are this superfluid's own.
            let listed = published.into_iter().filter(|(v, _, _)| !prerelease.contains(v) && !too_new.contains(v));
            let mut known: Vec<(String, Option<u32>, Asset)> = pinned_here.into_iter().chain(listed).collect();
            known.sort_by_key(|(v, _, _)| std::cmp::Reverse(version_key(v)));
            let found = known.into_iter().find(|(v, abi, _)| drives(v, *abi));
            let found = found.ok_or_else(|| {
                format!(
                    "baseRT publishes no engine this superfluid drives ({}) for {part} yet (the newest is {newest}; this superfluid was built \
                     for baseRT {BUILT_FOR}). Install a bundle with --from <path|url> --sha256 <digest>, or another version with --version <v> --untested",
                    what_it_drives()
                )
            })?;
            let (version, asset) = checked(found.0, found.2)?;
            (version, found.1, asset)
        }
    };
    // A bundle named with --from may be built against another ROCm, or carry its own; a release's engine is known by
    // its version.
    if let Some(why) = runtime_missing(host, backend, &version) {
        return Err(why);
    }
    Ok(vec![Plan {
        id: "basert".into(),
        install: format!("{version}-{backend}"),
        tested: drives(&version, abi),
        why: format!("{}: baseRT's {} engine", host.describe(), match backend { "metal" => "Metal", "rocm" => "ROCm", _ => "CUDA" }),
        assets: vec![asset],
        version,
        backend: backend.into(),
        offline: None,
        extra: Value::Null,
    }])
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn mac() -> Host {
        Host { os: "macos".into(), arch: "arm64".into(), ..Host::default() }
    }

    /// A release as GitHub lists it.
    fn release(v: &str, abi: Option<u32>) -> Value {
        let mut assets = vec![
            json!({"name": format!("basert-engine-macos-arm64-{v}.tar.gz"), "size": 10, "digest": "sha256:ab",
                 "browser_download_url": format!("https://github.com/basecompute/baseRT/releases/download/v{v}/basert-engine-macos-arm64-{v}.tar.gz")}),
            json!({"name": format!("basert-engine-macos-arm64-{v}.tar.gz.sha256"), "size": 1, "browser_download_url": "x"}),
        ];
        if let Some(n) = abi {
            assets.push(json!({"name": format!("basert-engine-abi-{n}.txt"), "size": 2, "browser_download_url": "x"}));
        }
        json!({"tag_name": format!("v{v}"), "draft": false, "assets": assets})
    }

    fn pin(v: &str, abi: Option<u32>, sha: &str) -> Pin {
        let name = format!("basert-engine-macos-arm64-{v}.tar.gz");
        Pin { version: v.to_string(), abi, assets: vec![Asset { url: format!("https://pinned/{name}"), name, sha256: Some(sha.into()), size: Some(10) }] }
    }

    /// The vendored header states ABI 1; the tests below are written for it.
    fn abi() -> u32 {
        superfluid_engine_ffi::libbasert::abi_built_for().expect("the vendored baseRT header states BASERT_ABI_VERSION")
    }

    #[test]
    fn the_newest_pinned_release_this_superfluid_drives_is_installed() {
        let (same, other) = (abi(), abi() + 1);
        // 0.5.0 states another number; 0.4.5 states ours; 0.3.9 states none but is the
        // line that carried ours before it was numbered; 0.2.0 states none and is not.
        let releases = json!([release("0.2.0", None), release("0.3.9", None), release("0.4.5", Some(same)), release("0.5.0", Some(other))]);
        let pins = [pin("0.2.0", None, "ab"), pin("0.3.9", None, "cd"), pin("0.4.5", Some(same), "ef"), pin("0.5.0", Some(other), "01")];
        let p = &plan_with(&Request::default(), &mac(), &pins, &releases).unwrap()[0];
        assert_eq!((p.version.as_str(), p.backend.as_str(), p.tested), ("0.4.5", "metal", true));
        assert_eq!(p.install, "0.4.5-metal");
        assert_eq!(p.assets[0].sha256.as_deref(), Some("ef"), "the pinned digest, not the one the release page shows");
        let p = &plan_with(&Request::default(), &mac(), &pins, &Value::Null).unwrap()[0];
        assert_eq!(p.assets[0].url, "https://pinned/basert-engine-macos-arm64-0.4.5.tar.gz", "a pin needs no release listing");
        let p = &plan_with(&Request::default(), &mac(), &pins[..2], &Value::Null).unwrap()[0];
        assert_eq!((p.version.as_str(), p.tested), ("0.3.9", true));
        for v in ["0.5.0", "0.2.0"] {
            let e = plan_with(&Request { version: Some(v.into()), ..Request::default() }, &mac(), &pins, &releases).unwrap_err();
            assert!(e.contains("--untested") && e.contains("is not an engine this adapter drives"), "{e}");
            let p = &plan_with(&Request { version: Some(v.into()), untested: true, ..Request::default() }, &mac(), &pins, &releases).unwrap()[0];
            assert!(!p.tested && p.version == v, "{p:?}");
        }
        let e = plan_with(&Request::default(), &mac(), &[], &json!([release("0.5.0", Some(other))])).unwrap_err();
        assert!(e.contains(&format!("engine ABI {same}, or a 0.3.x engine that states none")) && e.contains("the newest is 0.5.0"), "{e}");
    }

    #[test]
    fn the_versions_listed_are_the_pins_newest_first_and_only_the_driven_ones_install() {
        let (same, other) = (abi(), abi() + 1);
        let pins = [pin("0.2.0", None, "ab"), pin("0.4.5", Some(same), "ef"), pin("0.5.0", Some(other), "01"), pin("0.3.9", None, "cd")];
        let listed = versions_with(&mac(), &pins);
        assert_eq!(listed.iter().map(|c| c.version.as_str()).collect::<Vec<_>>(), ["0.5.0", "0.4.5", "0.3.9", "0.2.0"]);
        assert_eq!(listed[0].here, Err(format!("states engine ABI {other}; this build drives ABI {same} (--untested installs it anyway)")));
        assert_eq!(listed[3].here, Err(format!("states no engine ABI and is not a 0.3.x engine; this build drives ABI {same} (--untested installs it anyway)")));
        assert_eq!(listed[1].here.as_ref().map(|p| (p.install.as_str(), p.tested)), Ok(("0.4.5-metal", true)));
        assert_eq!(listed[1].here.as_ref().unwrap().assets[0].url, "https://pinned/basert-engine-macos-arm64-0.4.5.tar.gz", "no release listing was needed");
        assert_eq!(listed[2].here.as_ref().map(|p| p.install.as_str()), Ok("0.3.9-metal"), "the unnumbered line");
        // Linux x86-64 with no AMD GPU: no engine for it.
        let linux = Host { os: "linux".into(), arch: "x64".into(), ..Host::default() };
        let elsewhere = versions_with(&linux, &pins);
        for (i, driven) in [(0, false), (1, true), (2, true), (3, false)] {
            let e = elsewhere[i].here.as_ref().unwrap_err();
            assert_eq!(e.contains("baseRT publishes engines for"), driven, "{e}");
            assert_eq!(e.contains("this build drives ABI"), !driven, "{e}");
        }
        assert!(versions(&mac()).iter().any(|c| c.here.is_ok()), "the recipe pins an engine this build drives");
        let driven: Vec<&str> = driven(&pins).iter().map(|p| p.version.as_str()).collect();
        assert_eq!(driven, ["0.4.5", "0.3.9"], "the pins that install without --untested, in the recipe's order");
    }

    #[test]
    fn the_newest_release_this_superfluid_drives_is_installed_pinned_or_not() {
        let (same, other) = (abi(), abi() + 1);
        let pins = [pin("0.3.9", None, "cd"), pin("0.4.5", Some(same), "ef")];
        let mut releases = json!([release("0.3.9", None), release("0.4.5", Some(same)), release("0.4.6", Some(same)), release("0.5.0", Some(other))]);
        let p = &plan_with(&Request::default(), &mac(), &pins, &releases).unwrap()[0];
        assert_eq!((p.version.as_str(), p.tested, p.assets[0].sha256.as_deref()), ("0.4.6", true, Some("ab")), "the digest GitHub lists");
        assert!(p.assets[0].url.starts_with("https://github.com/basecompute/baseRT/releases/download/v0.4.6/"));
        // What `superfluid runtime versions` says of a version it does not list.
        let rule = unlisted();
        assert!(rule.describe.starts_with(&format!("with no version it installs the newest release that states engine ABI {same}, listed or not")), "{rule:?}");
        assert_eq!(rule.requires, format!("engine ABI {same}"), "a build for another ABI asks another");
        let named = &plan_with(&Request { version: Some("0.4.6".into()), ..Request::default() }, &mac(), &pins, &releases).unwrap()[0];
        assert!(named.tested, "a release that states this build's ABI installs by name without --untested, pinned or not");
        assert_eq!(plan_with(&Request::default(), &mac(), &pins, &Value::Null).unwrap()[0].version, "0.4.5", "offline, the newest pin");
        releases.as_array_mut().unwrap().remove(2);
        let p = &plan_with(&Request::default(), &mac(), &pins, &releases).unwrap()[0];
        assert_eq!((p.version.as_str(), p.assets[0].sha256.as_deref()), ("0.4.5", Some("ef")), "a listed release that is pinned keeps its pin");
        assert_eq!(p.assets[0].url, "https://pinned/basert-engine-macos-arm64-0.4.5.tar.gz");
        let mut pre = release("0.4.8", Some(same));
        pre["prerelease"] = json!(true);
        let p = &plan_with(&Request::default(), &mac(), &pins, &json!([pre, release("0.4.7", Some(same))])).unwrap()[0];
        assert_eq!(p.version, "0.4.7", "a pre-release is never the newest");
    }

    #[test]
    fn asked_for_what_was_out_by_a_day_the_newest_release_published_by_then_is_installed() {
        let same = abi();
        let out = |v: &str, at: &str| {
            let mut r = release(v, Some(same));
            r["published_at"] = json!(format!("{at}T09:30:00Z"));
            r
        };
        let pins = [pin("0.4.5", Some(same), "ef")];
        let releases = json!([out("0.4.8", "2026-03-09"), out("0.4.7", "2026-03-05"), out("0.4.6", "2026-03-01"), release("0.4.9", Some(same))]);
        let by = |day: &str| Request { published_by: Some(day.into()), ..Request::default() };
        let planned = |req: &Request| plan_with(req, &mac(), &pins, &releases).unwrap().remove(0).version;
        assert_eq!(planned(&Request::default()), "0.4.9", "with no day, the newest");
        assert_eq!(planned(&by("2026-03-09")), "0.4.8", "out on the day itself; one with no date is never out by a day");
        assert_eq!(planned(&by("2026-03-08")), "0.4.7", "the newest out by then, not none");
        assert_eq!(planned(&by("2026-03-01")), "0.4.6");
        assert_eq!(planned(&by("2026-02-28")), "0.4.5", "none out by then: the pin, which came with this superfluid");
        let named = Request { version: Some("0.4.8".into()), ..by("2026-03-01") };
        assert_eq!(planned(&named), "0.4.8", "a release named is installed whatever the day");
    }

    #[test]
    fn with_no_listing_the_newest_pin_is_planned_and_the_plan_says_so() {
        let same = abi();
        let pins = [pin("0.3.9", None, "cd"), pin("0.4.5", Some(same), "ef")];
        let listed = plan_newest(&Request::default(), &mac(), &pins, Ok(json!([release("0.4.6", Some(same))]))).unwrap().remove(0);
        assert_eq!((listed.version.as_str(), listed.offline.as_deref()), ("0.4.6", None));
        let failed = "fetching https://api.github.com/repos/basecompute/baseRT/releases failed: curl: (28) timed out";
        let p = plan_newest(&Request::default(), &mac(), &pins, Err(failed.into())).unwrap().remove(0);
        assert_eq!((p.version.as_str(), p.install.as_str(), p.tested), ("0.4.5", "0.4.5-metal", true), "offline, the newest pin");
        assert_eq!(p.offline.as_deref(), Some(failed), "and the plan says it was made without the listing");
        assert!(p.why.ends_with(&format!(" (the newest pinned: {failed})")), "{}", p.why);
        let e = plan_newest(&Request::default(), &mac(), &[], Err(failed.into())).unwrap_err();
        assert!(e.contains("publishes no engine this superfluid drives") && e.ends_with(&format!(" ({failed})")), "{e}");
    }

    #[test]
    fn a_pre_release_is_installed_when_named_and_never_as_the_newest() {
        let same = abi();
        let mut pre = release("0.4.8", Some(same));
        pre["prerelease"] = json!(true);
        let releases = json!([pre, release("0.4.7", Some(same))]);
        assert_eq!(plan_with(&Request::default(), &mac(), &[], &releases).unwrap()[0].version, "0.4.7");
        let named = Request { version: Some("0.4.8".into()), ..Request::default() };
        let p = &plan_with(&named, &mac(), &[], &releases).unwrap()[0];
        assert_eq!((p.version.as_str(), p.tested, p.assets[0].sha256.as_deref()), ("0.4.8", true, Some("ab")));
        // One of another ABI, as before: with --untested and a digest of one's own.
        let mut other = release("0.5.1", Some(same + 1));
        other["prerelease"] = json!(true);
        let req = Request { version: Some("0.5.1".into()), untested: true, sha256: Some("12".into()), ..Request::default() };
        let p = &plan_with(&req, &mac(), &[], &json!([other])).unwrap()[0];
        assert_eq!((p.version.as_str(), p.tested, p.assets[0].sha256.as_deref()), ("0.5.1", false, Some("12")));
    }

    #[test]
    fn a_release_with_no_digest_pinned_or_listed_needs_one_named() {
        let same = "0.4.9".to_string();
        let p = &plan_with(&Request::default(), &mac(), &[], &json!([release(&same, Some(abi()))])).unwrap()[0];
        assert_eq!((p.version.as_str(), p.assets[0].sha256.as_deref()), (same.as_str(), Some("ab")));
        let mut unlisted = release(&same, Some(abi()));
        unlisted["assets"][0].as_object_mut().unwrap().remove("digest");
        let releases = json!([unlisted]);
        let e = plan_with(&Request::default(), &mac(), &[], &releases).unwrap_err();
        assert!(e.contains(&format!("basert {same} has no SHA-256 pinned")) && e.contains("GitHub lists none") && e.contains("--sha256"), "{e}");
        assert!(e.contains(&format!("basert-engine-macos-arm64-{same}.tar.gz.sha256")), "{e}");
        let e = plan_with(&Request { version: Some(same.clone()), untested: true, ..Request::default() }, &mac(), &[], &releases).unwrap_err();
        assert!(e.contains("has no SHA-256 pinned"), "--untested is about the version, not the digest: {e}");
        let named = Request { version: Some(same.clone()), sha256: Some("12".into()), ..Request::default() };
        for releases in [releases, json!([release(&same, Some(abi()))])] {
            let p = &plan_with(&named, &mac(), &[], &releases).unwrap()[0];
            assert_eq!((p.assets[0].sha256.as_deref(), p.assets[0].size), (Some("12"), Some(10)), "the digest named wins");
            assert!(p.assets[0].url.starts_with("https://github.com/basecompute/baseRT/releases/download/"));
        }
    }

    #[test]
    fn a_numbered_release_without_its_marker_is_blamed_on_the_metadata() {
        let unmarked = "0.4.7";
        let releases = json!([release(unmarked, None)]);
        let pins = [pin(unmarked, None, "ab")];
        let asked = Request { version: Some(unmarked.into()), ..Request::default() };
        for (pins, releases) in [(&pins[..], &Value::Null), (&[][..], &releases)] {
            let e = plan_with(&asked, &mac(), pins, releases).unwrap_err();
            assert!(e.contains("its release metadata carries no engine ABI") && e.contains("--untested"), "{e}");
            assert!(!e.contains("libbaseRT"), "the library was never asked: {e}");
        }
        let from = Request { from: Some(format!("/x/basert-engine-macos-arm64-{unmarked}.tar.gz")), ..Request::default() };
        assert!(plan_with(&from, &mac(), &[], &Value::Null).unwrap_err().contains("its release metadata carries no engine ABI"));
        let listed = versions_with(&mac(), &pins);
        assert!(listed[0].here.as_ref().unwrap_err().starts_with("its release metadata carries no engine ABI"), "{listed:?}");
        // The line before the number states none of its own: that is not a missing marker.
        let e = plan_with(&Request { version: Some("0.2.0".into()), ..Request::default() }, &mac(), &[], &json!([release("0.2.0", None)])).unwrap_err();
        assert!(e.contains("libbaseRT is 0.2.0 and states no engine ABI"), "{e}");
    }

    #[test]
    fn the_pins_are_whole() {
        let pins = pinned();
        assert!(!pins.is_empty());
        for Pin { version: v, abi, assets } in &pins {
            // The ROCm engine (Linux x86-64) is published from 0.5.0 on, and a release may ship without it.
            let parts: Vec<&str> = assets.iter().filter_map(|a| a.name.strip_prefix("basert-engine-")?.strip_suffix(&format!("-{v}.tar.gz"))).collect();
            assert!(parts.contains(&"macos-arm64") && parts.contains(&"linux-arm64-cuda"), "{v}: an engine for each platform baseRT builds: {parts:?}");
            assert!(parts.len() == assets.len() && parts.iter().all(|p| ["macos-arm64", "linux-arm64-cuda", "linux-x64-rocm"].contains(p)), "{v}: {parts:?}");
            assert!(!marker_missing(v, *abi), "{v}: a pin from {FIRST_NUMBERED} on states its engine's ABI, as its release does");
            for a in assets {
                assert_eq!(version_of(&a.name).as_deref(), Some(v.as_str()));
                assert!(a.sha256.as_ref().is_some_and(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())), "{a:?}");
                assert!(a.size.is_some_and(|s| s > 0) && a.url == format!("https://github.com/basecompute/baseRT/releases/download/v{v}/{}", a.name));
            }
        }
    }

    #[test]
    fn with_no_release_of_its_version_the_error_says_what_there_is() {
        let releases = json!([release("0.0.1", None)]);
        let e = plan_with(&Request::default(), &mac(), &[], &releases).unwrap_err();
        assert!(e.contains("the newest is 0.0.1") && e.contains("--from"), "{e}");
    }

    /// Linux x86-64 with the AMD GPU named and ROCm 10 where the engine looks for it.
    fn strix(gfx: &str) -> Host {
        Host { os: "linux".into(), arch: "x64".into(), rocm: true, amd_gpus: vec![gfx.into()], rocm_runtimes: vec!["10.0".into()], ..Host::default() }
    }

    #[test]
    fn linux_x86_64_with_a_strix_gpu_takes_the_rocm_engine() {
        let (same, v) = (abi(), "0.5.0");
        let rocm = format!("basert-engine-linux-x64-rocm-{v}.tar.gz");
        let mut listed = release(v, Some(same));
        listed["assets"].as_array_mut().unwrap().push(json!({"name": rocm, "size": 30, "digest": "sha256:cd",
            "browser_download_url": format!("https://github.com/basecompute/baseRT/releases/download/v{v}/{rocm}")}));
        let releases = json!([listed]);
        for gfx in ["gfx1151", "gfx1150"] {
            let p = &plan_with(&Request::default(), &strix(gfx), &[], &releases).unwrap()[0];
            assert_eq!((p.version.as_str(), p.backend.as_str(), p.install.as_str(), p.tested), (v, "rocm", "0.5.0-rocm", true));
            assert_eq!((p.assets[0].name.as_str(), p.assets[0].sha256.as_deref()), (rocm.as_str(), Some("cd")), "{gfx}: one bundle for both chips");
            assert_eq!(p.why, format!("Linux x64, AMD {gfx}, ROCm 10.0: baseRT's ROCm engine"));
        }
        let pinned = [Pin { version: v.into(), abi: Some(same), assets: vec![Asset { name: rocm.clone(), url: format!("https://pinned/{rocm}"), sha256: Some("ef".into()), size: Some(30) }] }];
        let p = &plan_with(&Request::default(), &strix("gfx1151"), &pinned, &Value::Null).unwrap()[0];
        assert_eq!((p.assets[0].url.clone(), p.assets[0].sha256.as_deref()), (format!("https://pinned/{rocm}"), Some("ef")), "a pin needs no listing");
        let cuda = Request { backend: Some("cuda".into()), ..Request::default() };
        assert_eq!(plan_with(&cuda, &strix("gfx1151"), &[], &releases).unwrap_err(), "baseRT's engine runs on rocm here, not cuda");
        // A release from before the ROCm engine has none for this machine.
        let e = plan_with(&Request::default(), &strix("gfx1151"), &[], &json!([release("0.4.7", Some(same))])).unwrap_err();
        assert!(e.contains("publishes no engine this superfluid drives") && e.contains("for linux-x64-rocm"), "{e}");
        // Without ROCm 10 where the engine finds it, a release is refused; a bundle named with --from may be built for another ROCm.
        for elsewhere in [vec![], vec!["7.1".to_string()]] {
            let without = Host { rocm_runtimes: elsewhere, ..strix("gfx1151") };
            let e = plan_with(&Request::default(), &without, &pinned, &releases).unwrap_err();
            assert!(e.contains("AMD's ROCm 10.0 runtime, which it finds at /opt/rocm/core-10.0") && e.contains("this is Linux x64, AMD gfx1151"), "{e}");
            let from = Request { from: Some(format!("/x/{rocm}")), ..Request::default() };
            let p = &plan_with(&from, &without, &pinned, &Value::Null).unwrap()[0];
            assert_eq!((p.install.as_str(), p.assets[0].sha256.as_deref()), ("0.5.0-rocm", Some("ef")));
        }
        // From 0.6.1 the bundle carries ROCm's runtime: the newest release installs without it, and a named older one
        // is still refused.
        let carried = "0.6.1";
        let bundled = format!("basert-engine-linux-x64-rocm-{carried}.tar.gz");
        let mut newer = release(carried, Some(same));
        newer["assets"].as_array_mut().unwrap().push(json!({"name": bundled, "size": 186, "digest": "sha256:aa",
            "browser_download_url": format!("https://github.com/basecompute/baseRT/releases/download/v{carried}/{bundled}")}));
        let both = json!([newer, releases[0].clone()]);
        let bare = Host { rocm: false, rocm_runtimes: vec![], ..strix("gfx1151") };
        let p = &plan_with(&Request::default(), &bare, &[], &both).unwrap()[0];
        assert_eq!((p.version.as_str(), p.assets[0].name.as_str()), (carried, bundled.as_str()), "no ROCm installed");
        assert_eq!(p.why, "Linux x64, AMD gfx1151: baseRT's ROCm engine");
        let older = Request { version: Some(v.into()), ..Request::default() };
        let e = plan_with(&older, &bare, &[], &both).unwrap_err();
        assert!(e.contains("/opt/rocm/core-10.0") && e.contains("or install baseRT 0.6.1 or later"), "{e}");
        // Another AMD GPU, or none: refused, naming the ones there is an engine for.
        for gpus in [vec!["gfx1100".to_string()], vec![]] {
            let other = Host { amd_gpus: gpus, ..strix("gfx1151") };
            let e = plan_with(&Request::default(), &other, &pinned, &releases).unwrap_err();
            assert!(e.contains("for Linux and Windows x86-64 with an AMD Strix Halo or Strix Point GPU (gfx1151, gfx1150); this is Linux x64"), "{e}");
        }
        // The engine opens HIP device 0, the first of Host.amd_gpus: a Strix GPU behind another AMD GPU is named, not admitted.
        let behind = Host { amd_gpus: vec!["gfx1100".into(), "gfx1151".into()], ..strix("gfx1151") };
        let e = plan_with(&Request::default(), &behind, &pinned, &releases).unwrap_err();
        assert!(e.contains("HIP device 0, which is gfx1100 here") && e.contains("the gfx1151 is HIP device 1") && e.contains("HIP_VISIBLE_DEVICES=1"), "{e}");
        let first = Host { amd_gpus: vec!["gfx1150".into(), "gfx1100".into()], ..strix("gfx1150") };
        assert_eq!(plan_with(&Request::default(), &first, &[], &releases).unwrap()[0].backend, "rocm", "device 0 is a Strix GPU");
    }

    /// For baseRT `--backend` chooses nothing: each machine runs one engine. Asking for ROCm on a Strix machine plans
    /// exactly what the plain install does, and anywhere else it is refused rather than quietly installing another engine.
    #[test]
    fn backend_rocm_is_the_strix_engine_and_refused_elsewhere() {
        let (same, v) = (abi(), "0.5.0");
        let rocm = format!("basert-engine-linux-x64-rocm-{v}.tar.gz");
        let pinned = [Pin { version: v.into(), abi: Some(same), assets: vec![Asset { name: rocm.clone(), url: format!("https://pinned/{rocm}"), sha256: Some("ef".into()), size: Some(30) }] }];
        let asked = Request { backend: Some("rocm".into()), ..Request::default() };
        for gfx in ["gfx1151", "gfx1150"] {
            let p = plan_with(&asked, &strix(gfx), &pinned, &Value::Null).unwrap();
            assert_eq!((p[0].backend.as_str(), p[0].install.as_str(), p[0].assets[0].name.as_str()), ("rocm", "0.5.0-rocm", rocm.as_str()), "{gfx}");
            assert_eq!(p, plan_with(&Request::default(), &strix(gfx), &pinned, &Value::Null).unwrap(), "{gfx}: the plan without --backend");
        }
        let gb10 = Host { os: "linux".into(), arch: "arm64".into(), nvidia_driver: Some("580.95".into()), ..Host::default() };
        assert_eq!(plan_with(&asked, &mac(), &pinned, &Value::Null).unwrap_err(), "baseRT's engine runs on metal here, not rocm");
        assert_eq!(plan_with(&asked, &gb10, &pinned, &Value::Null).unwrap_err(), "baseRT's engine runs on cuda here, not rocm");
        // Linux x86-64 without a Strix GPU has no baseRT engine, asked for by backend or not.
        let other = Host { amd_gpus: vec!["gfx1100".into()], ..strix("gfx1151") };
        let e = plan_with(&asked, &other, &pinned, &Value::Null).unwrap_err();
        assert!(e.contains("for Linux and Windows x86-64 with an AMD Strix Halo or Strix Point GPU (gfx1151, gfx1150); this is Linux x64"), "{e}");
    }

    /// A Strix machine as detection sees it: the driver's GPUs in node order, then ROCR_VISIBLE_DEVICES and
    /// HIP_VISIBLE_DEVICES as the ROCm runtime reads them.
    fn strix_seeing(kfd: &[&str], rocr: Option<&str>, hip: Option<&str>) -> Host {
        let kfd: Vec<String> = kfd.iter().map(|g| g.to_string()).collect();
        let view = superfluid_adapter_kit::install::hip_view(&kfd, rocr, hip);
        Host { amd_gpus: view.gpus, amd_hip_indices: view.hip_indices, amd_order_unknown: !view.known, ..strix("gfx1151") }
    }

    #[test]
    fn the_visibility_variables_decide_device_0_as_rocm_reads_them() {
        let (same, v) = (abi(), "0.5.0");
        let rocm = format!("basert-engine-linux-x64-rocm-{v}.tar.gz");
        let pinned = [Pin { version: v.into(), abi: Some(same), assets: vec![Asset { name: rocm.clone(), url: format!("https://pinned/{rocm}"), sha256: Some("ef".into()), size: Some(30) }] }];
        let plan = |h: &Host| plan_with(&Request::default(), h, &pinned, &Value::Null);
        // A UUID selector is not resolved here: device 0 is then the engine's to check, not judged from the node order.
        assert!(plan(&strix_seeing(&["gfx1100", "gfx1151"], Some("GPU-1a2b3c4d5e6f7a8b"), Some("0"))).is_ok());
        // ROCm shows no GPU: an empty ROCR_VISIBLE_DEVICES, or a HIP list that is invalid from its first entry.
        for (rocr, hip) in [(Some(""), None), (None, Some("-1"))] {
            assert!(plan(&strix_seeing(&["gfx1151"], rocr, hip)).is_err(), "{rocr:?} {hip:?}");
        }
        // The command offered names the GPU as HIP_VISIBLE_DEVICES counts, and applying it makes that GPU device 0.
        let e = plan(&strix_seeing(&["gfx1151", "gfx1100"], None, Some("1,0"))).unwrap_err();
        assert!(e.contains("the gfx1151 is HIP device 1") && e.contains("HIP_VISIBLE_DEVICES=0"), "{e}");
        assert!(plan(&strix_seeing(&["gfx1151", "gfx1100"], None, Some("0"))).is_ok());
        // HIP_VISIBLE_DEVICES counts what ROCR_VISIBLE_DEVICES leaves: after "1,0,2" the gfx1151 (node 0) is index 1.
        let (kfd, rocr) = (["gfx1151", "gfx1100", "gfx1150"], Some("1,0,2"));
        let e = plan(&strix_seeing(&kfd, rocr, Some("0,1"))).unwrap_err();
        assert!(e.contains("which is gfx1100 here; the gfx1151 is HIP device 1") && e.contains("HIP_VISIBLE_DEVICES=1 "), "{e}");
        assert!(plan(&strix_seeing(&kfd, rocr, Some("1"))).is_ok(), "applying it");
        // A HIP list that leaves no Strix GPU gets the plain refusal: there is nothing to select.
        assert!(plan(&strix_seeing(&kfd, rocr, Some("0"))).unwrap_err().contains("this is Linux x64, AMD gfx1100"));
    }

    #[test]
    fn a_bundle_names_its_version_and_other_machines_are_refused() {
        assert_eq!(version_of("basert-engine-linux-arm64-cuda-0.2.6.tar.gz").as_deref(), Some("0.2.6"));
        assert_eq!(version_of("basert-engine-linux-x64-rocm-0.5.0.tar.gz").as_deref(), Some("0.5.0"));
        // Linux x86-64 with no AMD GPU, and Linux arm64 with no NVIDIA one.
        for arch in ["x64", "arm64"] {
            let linux = Host { os: "linux".into(), arch: arch.into(), ..Host::default() };
            let e = plan_with(&Request::default(), &linux, &[], &json!([])).unwrap_err();
            assert!(e.starts_with("baseRT publishes engines for Apple silicon, for Linux arm64 with an NVIDIA GPU, and for Linux and Windows x86-64 with an AMD"), "{e}");
            assert!(e.ends_with(&format!("; this is Linux {arch}")), "{e}");
        }
        let from = Request { from: Some("/x/basert-engine-macos-arm64-0.0.1.tar.gz".into()), untested: true, ..Request::default() };
        let p = &plan_with(&from, &mac(), &[], &Value::Null).unwrap()[0];
        assert_eq!((p.version.as_str(), p.install.as_str(), p.assets[0].sha256.as_deref()), ("0.0.1", "0.0.1-metal", None));
        let pins = [pin("0.0.1", None, "ab")];
        let p = &plan_with(&Request { from: Some("https://mirror/basert-engine-macos-arm64-0.0.1.tar.gz".into()), ..from }, &mac(), &pins, &Value::Null).unwrap()[0];
        assert_eq!(p.assets[0].sha256.as_deref(), Some("ab"), "a pinned engine is checked fetched from anywhere");
    }

    /// A Windows machine with `gfx` as its GPU and each of `sdks` installed whole in the installer's place.
    fn windows_strix(gfx: &str, sdks: &[&str]) -> Host {
        use superfluid_adapter_kit::install::HipSdk;
        let installed = |release: &&str| HipSdk {
            release: Some(release.to_string()),
            dir: std::path::Path::new(r"C:\Program Files\AMD\ROCm").join(release),
            hipblas: true,
            hipblaslt: true,
        };
        Host {
            os: "windows".into(),
            arch: "x64".into(),
            hip_driver: true,
            amd_gpus: vec![gfx.into()],
            rocm_runtimes: sdks.iter().map(|s| s.to_string()).collect(),
            hip_sdks: sdks.iter().map(installed).collect(),
            ..Host::default()
        }
    }

    fn windows_pin(v: &str) -> Pin {
        let name = format!("basert-engine-windows-x64-rocm-{v}.tar.gz");
        Pin { version: v.to_string(), abi: Some(abi()), assets: vec![Asset { url: format!("https://pinned/{name}"), name, sha256: Some("ab".into()), size: Some(10) }] }
    }

    #[test]
    fn windows_on_a_strix_gpu_takes_the_windows_rocm_engine() {
        for gfx in ROCM_GPUS {
            assert_eq!(platform(&windows_strix(gfx, &["7.2"])).unwrap(), ("windows-x64-rocm", "rocm"), "{gfx}");
        }
        let other = windows_strix("gfx1100", &["7.2"]);
        assert!(platform(&other).unwrap_err().contains("Linux and Windows x86-64"), "a GPU it has no kernels for is named");
    }

    #[test]
    fn the_windows_engine_needs_no_hip_sdk() {
        // The bundle carries hipBLAS, hipBLASLt and rocBLAS: no SDK, another release, or the one it was built with.
        for sdks in [&[][..], &["6.4"], &["7.2"]] {
            assert_eq!(runtime_missing(&windows_strix("gfx1151", sdks), "rocm", "0.6.0"), None, "{sdks:?}");
        }
    }

    #[test]
    fn a_windows_path_names_the_bundle_by_its_file() {
        let host = windows_strix("gfx1151", &["7.2"]);
        let bundle = "basert-engine-windows-x64-rocm-0.6.0.tar.gz";
        for src in [format!(r"C:\Downloads\{bundle}"), format!(r".\files\{bundle}"), format!("C:/Downloads/{bundle}")] {
            let req = Request { from: Some(src.clone()), untested: true, ..Request::default() };
            let p = &plan_with(&req, &host, &[], &Value::Null).unwrap()[0];
            assert_eq!((p.version.as_str(), p.install.as_str()), ("0.6.0", "0.6.0-rocm"), "{src}");
            assert_eq!((p.assets[0].name.as_str(), p.assets[0].url.as_str()), (bundle, src.as_str()), "the file's name is staged; the path is the source");
        }
        // A pinned bundle named by a Windows path is the pinned one: checked against the pin's digest, and installed
        // without --untested when the pin states the ABI this build drives.
        let pinned = Pin {
            version: "0.6.0".into(),
            abi: Some(abi()),
            assets: vec![Asset { url: format!("https://pinned/{bundle}"), name: bundle.into(), sha256: Some("ab".into()), size: Some(10) }],
        };
        let req = Request { from: Some(format!(r"C:\Downloads\{bundle}")), ..Request::default() };
        let p = &plan_with(&req, &host, &[pinned], &Value::Null).unwrap()[0];
        assert_eq!((p.assets[0].sha256.as_deref(), p.assets[0].size, p.tested), (Some("ab"), Some(10), true));
    }

    #[test]
    fn windows_with_the_display_driver_alone_takes_the_engine() {
        // AMD's display driver and a Strix GPU its display adapters name, no HIP SDK: the engine installs.
        let driver_only = Host { os: "windows".into(), arch: "x64".into(), hip_driver: true, vulkan: true, amd_gpus: vec!["gfx1151".into()], ..Host::default() };
        let pins = [windows_pin("0.6.0")];
        let bundle = r"C:\Downloads\basert-engine-windows-x64-rocm-0.6.0.tar.gz";
        for req in [
            Request { version: Some("0.6.0".into()), ..Request::default() },
            Request { from: Some(bundle.into()), untested: true, ..Request::default() },
        ] {
            assert_eq!(plan_with(&req, &driver_only, &pins, &Value::Null).unwrap()[0].install, "0.6.0-rocm", "{req:?}");
        }
        let here = &versions_with(&driver_only, &[windows_pin("0.6.0")])[0].here;
        assert!(here.is_ok(), "{here:?}");
        // Two AMD GPUs the display adapters name, in no known HIP order: a Strix one among them is enough here, and the
        // engine's own check of device 0 decides at start.
        let two = Host { amd_gpus: vec!["pci 1002:73bf".into(), "gfx1151".into()], amd_order_unknown: true, ..driver_only.clone() };
        assert_eq!(platform(&two).unwrap(), ("windows-x64-rocm", "rocm"));
        // A Strix GPU and no display driver: the driver is what is missing, with where to get it.
        let no_driver = Host { hip_driver: false, ..driver_only.clone() };
        let e = plan_with(&Request::default(), &no_driver, &[], &json!([])).unwrap_err();
        assert!(e.contains("amdhip64_7.dll") && e.contains("AMD Software: Adrenalin Edition") && e.contains("amd.com/en/support"), "{e}");
        assert!(!e.contains("HIP SDK"), "the SDK is not asked for: {e}");
        // The driver and no AMD GPU listed: said so, without sending anyone to the SDK.
        let unnamed = Host { amd_gpus: Vec::new(), ..driver_only.clone() };
        let e = plan_with(&Request::default(), &unnamed, &[], &json!([])).unwrap_err();
        assert!(e.contains("no AMD GPU among its display adapters") && !e.contains("install the HIP SDK"), "{e}");
        // A GPU that was named and has no kernels in the engine is still refused as one, SDK or no SDK.
        for sdks in [&["7.2"][..], &[]] {
            let e = plan_with(&Request::default(), &windows_strix("gfx1100", sdks), &[], &json!([])).unwrap_err();
            assert!(e.starts_with("baseRT publishes engines for") && e.contains("AMD gfx1100"), "{e}");
        }
        // And a Windows machine with nothing of AMD's is not sent anywhere.
        let plain = Host { os: "windows".into(), arch: "x64".into(), vulkan: true, ..Host::default() };
        let e = plan_with(&Request::default(), &plain, &[], &json!([])).unwrap_err();
        assert!(e.starts_with("baseRT publishes engines for") && e.ends_with("this is Windows x64, Vulkan"), "{e}");
    }

    #[test]
    fn only_basert_hip_sdk_sends_the_windows_engine_to_an_sdk() {
        use superfluid_adapter_kit::install::windows_host;
        // Directories as a Windows machine has them, read as `Host::detect` reads them; the GPU is given.
        let root = std::env::temp_dir().join(format!("superfluid-basert-windows-sdk-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (system32, program_files) = (root.join("System32"), root.join("Program Files"));
        std::fs::create_dir_all(&system32).unwrap();
        std::fs::write(system32.join("amdhip64_7.dll"), "x").unwrap();
        let installed = program_files.join("AMD").join("ROCm");
        let sdk = |at: &std::path::Path, libraries: &[&str]| {
            let _ = std::fs::remove_dir_all(at);
            std::fs::create_dir_all(at.join("bin")).unwrap();
            for dll in libraries {
                std::fs::write(at.join("bin").join(dll), "x").unwrap();
            }
        };
        let both = ["hipblas.dll", "hipblaslt.dll"];
        let host = |named: Option<(&str, std::path::PathBuf)>| {
            let windows = Host { os: "windows".into(), arch: "x64".into(), ..Host::default() };
            Host { amd_gpus: vec!["gfx1151".into()], ..windows_host(windows, &system32, &program_files, named, &[]) }
        };
        let pins = [windows_pin("0.6.0")];
        let release = |host: &Host| plan_with(&Request { version: Some("0.6.0".into()), ..Request::default() }, host, &pins, &Value::Null);

        // No SDK anywhere: the release installs.
        assert_eq!(release(&host(None)).unwrap()[0].install, "0.6.0-rocm");
        // HIP_PATH left by an SDK since removed, or naming another release: the engine no longer reads it.
        sdk(&installed.join("7.3"), &both);
        for named in [installed.join("7.1"), installed.join("7.3")] {
            assert_eq!(release(&host(Some(("HIP_PATH", named.clone())))).unwrap()[0].install, "0.6.0-rocm", "{}", named.display());
        }
        // BASERT_HIP_SDK sends the engine to that directory and nowhere else: one with no SDK, half of one, or another
        // release is refused, with the variable, the directory and both ways out.
        let nowhere = root.join("nowhere");
        let e = release(&host(Some(("BASERT_HIP_SDK", nowhere.clone())))).unwrap_err();
        assert!(e.contains("BASERT_HIP_SDK names") && e.contains(&nowhere.display().to_string()) && e.contains("no HIP SDK"), "{e}");
        assert!(e.contains("unset BASERT_HIP_SDK to use the bundle's own"), "{e}");
        sdk(&installed.join("7.2"), &["hipblaslt.dll"]);
        let e = release(&host(Some(("BASERT_HIP_SDK", installed.join("7.2"))))).unwrap_err();
        assert!(e.contains(r"no bin\hipblas.dll") && e.contains("BASERT_HIP_SDK"), "{e}");
        let e = release(&host(Some(("BASERT_HIP_SDK", installed.join("7.3"))))).unwrap_err();
        assert!(e.contains("BASERT_HIP_SDK names the HIP SDK 7.3") && e.contains("HIP SDK 7.2"), "{e}");
        // A whole 7.2, or a whole SDK in a directory not named for a release, is taken.
        sdk(&installed.join("7.2"), &both);
        assert!(release(&host(Some(("BASERT_HIP_SDK", installed.join("7.2"))))).is_ok());
        sdk(&root.join("sdk"), &both);
        assert!(release(&host(Some(("BASERT_HIP_SDK", root.join("sdk"))))).is_ok());
        // A bundle named with --from: none of this stands in its way.
        let bundle = Request { from: Some(r"C:\Downloads\basert-engine-windows-x64-rocm-0.6.0.tar.gz".into()), untested: true, ..Request::default() };
        assert_eq!(plan_with(&bundle, &host(Some(("BASERT_HIP_SDK", nowhere))), &pins, &Value::Null).unwrap()[0].install, "0.6.0-rocm");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn an_sdk_without_the_display_driver_is_told_the_driver_is_missing() {
        use superfluid_adapter_kit::install::windows_host;
        // A whole SDK that HIP_PATH or BASERT_HIP_SDK names, in a directory with no release in its name, and no GPU
        // named (here: none is given, as on a machine whose display adapters list none).
        let root = std::env::temp_dir().join(format!("superfluid-basert-unversioned-sdk-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (system32, program_files, my_sdk) = (root.join("System32"), root.join("Program Files"), root.join("mySdk"));
        std::fs::create_dir_all(&system32).unwrap();
        std::fs::create_dir_all(my_sdk.join("bin")).unwrap();
        for dll in ["hipblas.dll", "hipblaslt.dll"] {
            std::fs::write(my_sdk.join("bin").join(dll), "x").unwrap();
        }
        let host = |driver: bool, named: Option<(&str, std::path::PathBuf)>| {
            let dll = system32.join("amdhip64_7.dll");
            match driver {
                true => std::fs::write(&dll, "x").unwrap(),
                false => drop(std::fs::remove_file(&dll)),
            }
            windows_host(Host { os: "windows".into(), arch: "x64".into(), ..Host::default() }, &system32, &program_files, named, &[])
        };
        let refusal = |host: &Host| plan_with(&Request::default(), host, &[], &json!([])).unwrap_err();
        let at = my_sdk.display().to_string();
        for var in ["HIP_PATH", "BASERT_HIP_SDK"] {
            // With the display driver: no GPU is named, and the SDK is not what is missing.
            let with_driver = host(true, Some((var, my_sdk.clone())));
            assert!(with_driver.rocm_runtimes.is_empty() && with_driver.amd_gpus.is_empty(), "{with_driver:?}");
            let e = refusal(&with_driver);
            assert!(e.contains("name an AMD GPU") && e.contains(&at), "{var}: {e}");
            assert!(!e.contains("install the HIP SDK"), "{var}: {e}");
            // Without it: the driver is what is missing, and the machine is not refused as one with nothing of AMD's.
            let e = refusal(&host(false, Some((var, my_sdk.clone()))));
            assert!(e.contains("amdhip64_7.dll") && e.contains("display driver") && e.contains(&at), "{var}: {e}");
            assert!(!e.starts_with("baseRT publishes engines for"), "{var}: {e}");
        }
        // A directory named with no SDK in it is no SDK: with the driver no GPU is named, without it nothing of AMD's is here.
        let nowhere = root.join("gone");
        assert!(refusal(&host(true, Some(("HIP_PATH", nowhere.clone())))).contains("no AMD GPU among its display adapters"));
        assert!(refusal(&host(false, Some(("HIP_PATH", nowhere)))).starts_with("baseRT publishes engines for"));
        let _ = std::fs::remove_dir_all(&root);
    }
}
