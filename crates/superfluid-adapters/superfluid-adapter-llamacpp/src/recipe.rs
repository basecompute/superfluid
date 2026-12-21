//! What installing llama.cpp fetches.

use superfluid_adapter_kit::install::{fetch_json, source_name, version_key, Asset, Host, Plan, Request};
use serde_json::{json, Value};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Archive {
    pub name: String,
    pub size: Option<u64>,
    pub sha256: Option<String>,
    pub version: String,
    pub platform: String,
    pub backend: String,
    pub cudart: bool,
}

/// llama.cpp's Windows archives are zips (`llama-b12470-bin-win-vulkan-x64.zip`), with the CPU
/// build named for what it is (`win-cpu-x64`) and the CUDA runtime's archive for no build
/// (`cudart-llama-bin-win-cuda-12.4-x64.zip`): a release carries the one its CUDA builds run on.
pub fn parse_name(name: &str) -> Option<Archive> {
    let (cudart, rest) = match name.strip_prefix("cudart-") {
        Some(r) => (true, r),
        None => (false, name),
    };
    let rest = rest.strip_prefix("llama-")?;
    let (rest, zip) = match rest.strip_suffix(".tar.gz") {
        Some(r) => (r, false),
        None => (rest.strip_suffix(".zip")?, true),
    };
    let (version, rest) = match rest.strip_prefix("bin-") {
        Some(r) if cudart && zip => ("", r),
        _ => rest.split_once("-bin-")?,
    };
    if !version.is_empty() && (!version.starts_with('b') || !version[1..].chars().all(|c| c.is_ascii_digit())) {
        return None;
    }
    let (os, rest) = rest.split_once('-')?;
    let os = match (os, zip) {
        ("macos", false) => "macos",
        ("ubuntu", false) => "linux",
        ("win", true) => "windows",
        _ => return None,
    };
    let (backend, arch) = match rest.rsplit_once('-') {
        Some((backend, arch)) => (backend.to_string(), arch),
        None => (String::new(), rest),
    };
    if !matches!(arch, "arm64" | "x64") {
        return None;
    }
    let backend = match (os, backend.as_str()) {
        ("macos", "") if arch == "arm64" => "metal".to_string(),
        (_, "") => "cpu".to_string(),
        _ => backend,
    };
    Some(Archive {
        name: name.to_string(),
        size: None,
        sha256: None,
        version: version.to_string(),
        platform: format!("{os}-{arch}"),
        backend,
        cudart,
    })
}

fn release_url(recipe: &Value, version: &str, name: &str) -> String {
    recipe["release"].as_str().unwrap_or_default().replace("{version}", version).replace("{name}", name)
}

fn recipe() -> Value {
    serde_json::from_str(include_str!("../recipe.json")).expect("recipe.json is JSON")
}

pub fn tested() -> Vec<(String, Vec<Archive>)> {
    let r = recipe();
    let mut builds: Vec<(String, Vec<Archive>)> = r["tested"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|b| {
                    let version = b["version"].as_str()?.to_string();
                    let archives = b["assets"].as_array()?.iter().filter_map(archive_of).collect();
                    Some((version, archives))
                })
                .collect()
        })
        .unwrap_or_default();
    builds.sort_by_key(|(v, _)| std::cmp::Reverse(version_key(v)));
    builds
}

/// The tested builds that install on `platform` (`linux-x64`), newest first. A build is tested
/// where its tests ran, and the recipe lists its archives for those platforms alone: one that
/// failed on Windows, or was not tried there, is still a tested build for the rest.
pub fn tested_on(platform: &str) -> Vec<String> {
    tested().into_iter().filter(|(_, archives)| archives.iter().any(|a| a.platform == platform)).map(|(v, _)| v).collect()
}

fn archive_of(a: &Value) -> Option<Archive> {
    let mut archive = parse_name(a["name"].as_str()?)?;
    archive.size = a["size"].as_u64();
    archive.sha256 = a["sha256"].as_str().map(str::to_string).or_else(|| digest(&a["digest"]));
    Some(archive)
}

fn digest(v: &Value) -> Option<String> {
    v.as_str()?.strip_prefix("sha256:").map(str::to_string)
}

fn published(version: &str) -> Result<Vec<Archive>, String> {
    let r = recipe();
    let url = r["api"].as_str().unwrap_or_default().replace("{version}", version);
    let release = fetch_json(&url).map_err(|e| format!("llama.cpp {version}: {e}"))?;
    let archives: Vec<Archive> = release["assets"].as_array().map(|a| a.iter().filter_map(archive_of).collect()).unwrap_or_default();
    if archives.is_empty() {
        return Err(format!("llama.cpp {version} publishes no archive this adapter knows"));
    }
    Ok(archives)
}

fn cuda_major_for_driver(driver_major: u32) -> Option<u32> {
    match driver_major {
        580.. => Some(13),
        525.. => Some(12),
        _ => None,
    }
}

fn cuda_version(backend: &str) -> Option<(u32, u32)> {
    let v = backend.strip_prefix("cuda-")?;
    let (major, minor) = v.split_once('.')?;
    Some((major.parse().ok()?, minor.parse().ok()?))
}

/// The backend `backend` stands for across builds, where llama.cpp renames its archives: a CUDA major (cuda-13.4 and
/// cuda-13.5 are one), else the name before its first dash (rocm-10.0, sycl-fp16).
fn family(backend: &str) -> String {
    match cuda_version(backend) {
        Some((major, _)) => format!("cuda-{major}"),
        None => backend.split('-').next().unwrap_or(backend).to_string(),
    }
}

fn choose(host: &Host, have: &[&Archive]) -> Vec<(String, String)> {
    let builds: Vec<&str> = have.iter().filter(|a| !a.cudart).map(|a| a.backend.as_str()).collect();
    let has = |b: &str| builds.contains(&b);
    let mut out = Vec::new();
    if host.os == "macos" {
        let b = if has("metal") { "metal" } else { "cpu" };
        out.push((b.to_string(), format!("{}: the {} build", host.describe(), if b == "metal" { "Metal" } else { "CPU" })));
        return out;
    }
    if let Some(driver) = host.nvidia_major() {
        match cuda_major_for_driver(driver) {
            Some(max) => {
                let best = builds
                    .iter()
                    .filter_map(|b| cuda_version(b).map(|v| (v, *b)))
                    .filter(|((major, _), _)| *major <= max)
                    .max_by_key(|(v, _)| *v);
                if let Some((_, b)) = best {
                    out.push((b.to_string(), format!("{}: NVIDIA driver {driver} runs CUDA {max}", host.describe())));
                }
            }
            None => out.push((String::new(), format!("NVIDIA driver {driver} is older than any CUDA build here runs"))),
        }
    }
    if host.rocm {
        if let Some(b) = builds.iter().find(|b| b.starts_with("rocm")) {
            out.push((b.to_string(), format!("{}: ROCm", host.describe())));
        }
    }
    // No ROCm install is looked for on Windows (the kit's `Host::detect` says why): `--backend rocm` names one.
    if host.vulkan && has("vulkan") {
        out.push(("vulkan".to_string(), format!("{}: a Vulkan driver", host.describe())));
    }
    if has("cpu") {
        out.push(("cpu".to_string(), format!("{}: the CPU build", host.describe())));
    }
    out.retain(|(b, _)| !b.is_empty());
    out
}

/// How `version`, a build the recipe does not list, stands to the builds it
/// does (`tested`, newest first), for the refusal that asks for `--untested`:
/// one between two tested builds very likely has their C API, since llama.cpp
/// changes it rarely and the builds on either side agree, where one past the
/// newest or the oldest may not. Either installs with `--untested` and is
/// checked at load for the functions and layouts the adapter drives.
fn beside_tested(version: &str, tested: &[&str]) -> String {
    const MAY_DIFFER: &str = "its C API may differ — pass --untested to install it anyway";
    let key = version_key(version);
    let (Some(newest), Some(oldest)) = (tested.first(), tested.last()) else {
        return MAY_DIFFER.into();
    };
    if !version.starts_with('b') || key.is_empty() {
        return MAY_DIFFER.into();
    }
    if key > version_key(newest) {
        return format!("it is newer than {newest}, the newest that is, so {MAY_DIFFER}");
    }
    if key < version_key(oldest) {
        return format!("it is older than {oldest}, the oldest that is, so {MAY_DIFFER}");
    }
    match tested.windows(2).find(|w| version_key(w[0]) > key && key > version_key(w[1])) {
        Some(w) => format!(
            "it lies between {} and {}, which are, so its C API is very likely theirs — pass --untested to install it, \
             checked at load as every build is",
            w[1], w[0]
        ),
        None => MAY_DIFFER.into(),
    }
}

pub fn plan(req: &Request, host: &Host) -> Result<Vec<Plan>, String> {
    plan_from(req, host, tested())
}

/// `plan`, from the tested builds `builds` (newest first) rather than the recipe's.
fn plan_from(req: &Request, host: &Host, builds: Vec<(String, Vec<Archive>)>) -> Result<Vec<Plan>, String> {
    let r = recipe();
    let platform = host.platform();
    let lists_here = |archives: &[Archive]| archives.iter().any(|a| a.platform == platform);
    // Tested here: a build the recipe lists an archive of for this platform.
    let tested_versions: Vec<&str> = builds.iter().filter(|(_, a)| lists_here(a)).map(|(v, _)| v.as_str()).collect();
    let untested = |version: &str| -> Result<(), String> {
        if tested_versions.contains(&version) || req.untested {
            return Ok(());
        }
        if builds.iter().any(|(v, _)| v == version) {
            let here = match tested_versions.is_empty() {
                true => "none is tested there".to_string(),
                false => format!("tested there: {}", tested_versions.join(", ")),
            };
            return Err(format!(
                "llama.cpp {version} was tested with this adapter on other platforms, not on {platform} ({here}); \
                 pass --untested to install it anyway"
            ));
        }
        Err(format!(
            "llama.cpp {version} is not a build this adapter was tested with (tested: {}); {}",
            tested_versions.join(", "),
            beside_tested(version, &tested_versions)
        ))
    };

    if let Some(from) = &req.from {
        let name = source_name(from, host.os == "windows").to_string();
        let parsed = parse_name(&name);
        let version = req.version.clone().or_else(|| parsed.as_ref().map(|a| a.version.clone())).unwrap_or_else(|| "custom".into());
        untested(&version)?;
        let backend = req.backend.clone().or_else(|| parsed.as_ref().map(|a| a.backend.clone())).unwrap_or_else(|| "cpu".into());
        let known = builds.iter().find(|(v, _)| *v == version).and_then(|(_, a)| a.iter().find(|a| a.name == name));
        let sha256 = req.sha256.clone().or_else(|| known.and_then(|a| a.sha256.clone()));
        return Ok(vec![Plan {
            id: "llamacpp".into(),
            install: format!("{version}-{backend}"),
            assets: vec![Asset { name, url: from.clone(), sha256, size: known.and_then(|a| a.size) }],
            tested: tested_versions.contains(&version.as_str()),
            why: format!("{from}, as named"),
            version,
            backend,
            offline: None,
            extra: Value::Null,
        }]);
    }

    // The newest build tested on this platform: the recipe may list one for some platforms and
    // not for the rest.
    let newest = || tested_versions.first().map(|v| v.to_string()).or_else(|| builds.first().map(|(v, _)| v.clone()));
    let version = req.version.clone().or_else(newest).ok_or("the recipe lists no build")?;
    untested(&version)?;
    let archives = match builds.iter().find(|(v, a)| *v == version && lists_here(a)) {
        Some((_, a)) => a.clone(),
        // Not listed, or listed for other platforms alone: what its release publishes.
        None => published(&version)?,
    };
    // Each archive keeps the build it is of: a Windows CUDA runtime's name states none.
    let in_build = |v: &str, a: &Archive| Archive { version: v.to_string(), ..a.clone() };
    let mine: Vec<Archive> = archives.iter().filter(|a| a.platform == platform).map(|a| in_build(&version, a)).collect();
    if mine.is_empty() {
        return Err(format!("llama.cpp {version} publishes no build for {platform}"));
    }
    // What of one build's archives here this host can install: each build, with the CUDA runtime its release carries
    // beside it where the system has none of that major. A build without that runtime is not, nor a runtime alone: the
    // recipe takes a release whose optional archive is missing.
    let usable = |of: &[Archive]| -> Vec<Archive> {
        let mut out = Vec::new();
        for build in of.iter().filter(|a| !a.cudart) {
            match cuda_version(&build.backend) {
                Some((major, _)) if host.cuda_runtime != Some(major) => {
                    if let Some(rt) = of.iter().find(|a| a.cudart && a.backend == build.backend) {
                        out.extend([build.clone(), rt.clone()]);
                    }
                }
                _ => out.push(build.clone()),
            }
        }
        out
    };
    let families = |of: &[Archive]| -> Vec<String> { of.iter().map(|a| family(&a.backend)).collect() };
    let mut pool = usable(&mine);
    // A backend the build has nothing usable of here comes, when no version was named, from the newest tested build
    // that has: llama.cpp turns a release job off at times (Ubuntu's ROCm one from b13489), and a host that build
    // serves keeps it rather than dropping to the next backend. A CUDA build and its runtime come from one build.
    if req.version.is_none() {
        for (v, older) in builds.iter().filter(|(v, a)| version_key(v) < version_key(&version) && lists_here(a)) {
            let have = families(&pool);
            let theirs: Vec<Archive> = older.iter().filter(|a| a.platform == platform).map(|a| in_build(v, a)).collect();
            pool.extend(usable(&theirs).into_iter().filter(|a| !have.contains(&family(&a.backend))));
        }
    }
    // A CUDA build whose runtime its release lacks, where no tested build has both: the build alone, as it always was,
    // for a runtime installed later to serve.
    let have = families(&pool);
    pool.extend(mine.iter().filter(|a| !a.cudart && !have.contains(&family(&a.backend))).cloned());
    let here: Vec<&Archive> = pool.iter().collect();
    let choices: Vec<(String, String)> = match &req.backend {
        Some(want) => {
            let driver_runs = host.nvidia_major().and_then(cuda_major_for_driver);
            let within = |b: &String| match (cuda_version(b), driver_runs) {
                (Some((major, _)), Some(max)) => b == want || major <= max,
                _ => true,
            };
            let names = |b: &str| b == want || b.split('-').next() == Some(want.as_str());
            let named: Vec<String> = here.iter().filter(|a| !a.cudart && names(&a.backend)).map(|a| a.backend.clone()).collect();
            let newest = |of: &[String]| of.iter().max_by_key(|b| cuda_version(b).unwrap_or((0, 0))).cloned();
            let b = newest(&named.iter().filter(|b| within(b)).cloned().collect::<Vec<_>>())
                .or_else(|| newest(&named))
                .ok_or_else(|| {
                    // What this release has here, not what the fallback took from older builds: a build of it that is
                    // left out is one without the CUDA runtime it needs, where no tested build has the pair.
                    if let Some(b) = mine.iter().find(|a| !a.cudart && names(&a.backend)) {
                        let major = cuda_version(&b.backend).map(|(major, _)| major).unwrap_or_default();
                        return format!(
                            "llama.cpp {version}'s {} build for {platform} needs a CUDA {major} runtime: its release carries \
                             none, the system has none, and no tested build has the pair. Install one, or pass --version \
                             {version} to take the build alone",
                            b.backend
                        );
                    }
                    let mut all: Vec<&str> = mine.iter().filter(|a| !a.cudart).map(|a| a.backend.as_str()).collect();
                    all.sort();
                    format!("llama.cpp {version} has no {want} build for {platform} (it has: {})", all.join(", "))
                })?;
            vec![(b, format!("{}: {want}, as named", host.describe()))]
        }
        None => choose(host, &here),
    };
    if choices.is_empty() {
        return Err(format!("no llama.cpp {version} build for {} runs here", host.describe()));
    }
    let asset = |a: &Archive| Asset {
        name: a.name.clone(),
        url: release_url(&r, &a.version, &a.name),
        sha256: a.sha256.clone(),
        size: a.size,
    };
    Ok(choices
        .into_iter()
        .filter_map(|(backend, why)| {
            let build = here.iter().find(|a| !a.cudart && a.backend == backend)?;
            let mut assets = vec![asset(build)];
            let mut why = why;
            let of = build.version.clone();
            if of != version {
                let fam = family(&backend);
                why.push_str(&match mine.iter().any(|a| !a.cudart && family(&a.backend) == fam) {
                    true => format!(
                        "; {version}'s {fam} build for {platform} comes without the CUDA runtime it needs here, so {of}'s, \
                         the newest tested that has both"
                    ),
                    false => format!("; {version} has no {fam} build for {platform}, so {of}'s, the newest tested that has one"),
                });
            }
            if let Some((major, _)) = cuda_version(&backend) {
                if host.cuda_runtime != Some(major) {
                    if let Some(rt) = here.iter().find(|a| a.cudart && a.backend == backend && a.version == of) {
                        assets.push(asset(rt));
                        why.push_str(&format!("; no CUDA {major} runtime on the system, so its archive too"));
                    }
                }
            }
            Some(Plan {
                id: "llamacpp".into(),
                install: format!("{of}-{backend}"),
                tested: tested_versions.contains(&of.as_str()),
                version: of,
                backend,
                assets,
                why,
                offline: None,
                extra: json!({}),
            })
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn host(os: &str, arch: &str) -> Host {
        Host { os: os.into(), arch: arch.into(), ..Host::default() }
    }

    fn backends(plans: &[Plan]) -> Vec<&str> {
        plans.iter().map(|p| p.backend.as_str()).collect()
    }

    /// The linux-x64 backend that starts with `prefix` in the newest tested build that has one, as cuda-13.5 for
    /// "cuda-13.": llama.cpp moves the minor versions in its archive names between builds (cuda-13.4 became cuda-13.5
    /// at b12184), and the recipe follows them; and it stops publishing a backend at times (Ubuntu's ROCm from b13489),
    /// which then installs from the newest build that has it. A CUDA build counts only with its runtime in the same
    /// release, as the hosts these tests make have none. The recipe must keep a build of each.
    fn linux_x64(prefix: &str) -> String {
        tested()
            .iter()
            .find_map(|(_, archives)| {
                let runtime = |b: &str| archives.iter().any(|r| r.platform == "linux-x64" && r.cudart && r.backend == b);
                archives
                    .iter()
                    .filter(|a| a.platform == "linux-x64" && !a.cudart && a.backend.starts_with(prefix))
                    .filter(|a| cuda_version(&a.backend).is_none() || runtime(&a.backend))
                    .map(|a| a.backend.clone())
                    .max_by_key(|b| cuda_version(b))
            })
            .unwrap_or_else(|| panic!("no build the recipe lists has a {prefix}* build for linux-x64"))
    }

    /// A tested build made up for a test, so that what it checks holds whatever llama.cpp publishes next: its linux-x64
    /// archives of `builds` (`cpu`, `rocm-10.0`, `cuda-12.8`) and the CUDA runtimes of `runtimes`.
    fn made_up(version: &str, builds: &[&str], runtimes: &[&str]) -> (String, Vec<Archive>) {
        let names = builds
            .iter()
            .map(|b| match *b {
                "cpu" => format!("llama-{version}-bin-ubuntu-x64.tar.gz"),
                b => format!("llama-{version}-bin-ubuntu-{b}-x64.tar.gz"),
            })
            .chain(runtimes.iter().map(|b| format!("cudart-llama-{version}-bin-ubuntu-{b}-x64.tar.gz")));
        let archives = names.map(|n| Archive { sha256: Some("00".into()), size: Some(1), ..parse_name(&n).unwrap() }).collect();
        (version.to_string(), archives)
    }

    fn from_build(p: &Plan, version: &str, backend: &str, assets: usize) {
        assert_eq!((p.backend.as_str(), p.version.as_str(), p.install.clone(), p.tested), (backend, version, format!("{version}-{backend}"), true), "{p:?}");
        assert_eq!(p.assets.len(), assets, "{:?}", p.assets);
        for a in &p.assets {
            assert!(a.name.contains(&format!("-{version}-")) && a.url.contains(&format!("/download/{version}/")), "{:?}", p.assets);
        }
    }

    #[test]
    fn a_backend_the_newest_build_dropped_comes_from_the_newest_tested_build_that_has_it() {
        // As llama.cpp did at b13489 for Ubuntu's ROCm build (ggml-org/llama.cpp#35140): b3, the newest, has no ROCm
        // and no CUDA 12 build; b2 has both, as b1 does.
        let all = ["cpu", "rocm-10.0", "cuda-12.8", "cuda-13.5"];
        let builds = vec![
            made_up("b3", &["cpu", "cuda-13.5"], &["cuda-13.5"]),
            made_up("b2", &all, &["cuda-12.8", "cuda-13.5"]),
            made_up("b1", &all, &["cuda-12.8", "cuda-13.5"]),
        ];
        let mut amd = host("linux", "x64");
        amd.rocm = true;
        let plans = plan_from(&Request::default(), &amd, builds.clone()).unwrap();
        assert_eq!(backends(&plans), ["rocm-10.0", "cpu"]);
        from_build(&plans[0], "b2", "rocm-10.0", 1);
        assert!(plans[0].why.ends_with("; b3 has no rocm build for linux-x64, so b2's, the newest tested that has one"), "{}", plans[0].why);
        from_build(&plans[1], "b3", "cpu", 1);
        assert!(!plans[1].why.contains("has no"), "{}", plans[1].why);

        // A 12.x driver: the CUDA 12 build and the runtime beside it come from one build.
        let mut nvidia = host("linux", "x64");
        nvidia.nvidia_driver = Some("535.10".into());
        from_build(&plan_from(&Request::default(), &nvidia, builds.clone()).unwrap()[0], "b2", "cuda-12.8", 2);

        // A backend named with no version is the newest build's that has it; with the version named, that build's alone.
        let rocm = Request { backend: Some("rocm".into()), ..Request::default() };
        from_build(&plan_from(&rocm, &amd, builds.clone()).unwrap()[0], "b2", "rocm-10.0", 1);
        let pinned = Request { version: Some("b3".into()), ..Request::default() };
        assert_eq!(backends(&plan_from(&pinned, &amd, builds.clone()).unwrap()), ["cpu"]);
        let e = plan_from(&Request { backend: Some("rocm".into()), ..pinned }, &amd, builds.clone()).unwrap_err();
        assert!(e.contains("llama.cpp b3 has no rocm build for linux-x64"), "{e}");
        // A backend no build has: what the newest has, not what the fallback would have taken from older ones.
        let e = plan_from(&Request { backend: Some("metal".into()), ..Request::default() }, &amd, builds).unwrap_err();
        assert_eq!(e, "llama.cpp b3 has no metal build for linux-x64 (it has: cpu, cuda-13.5)");
    }

    #[test]
    fn a_cuda_build_and_its_runtime_come_from_one_build_that_has_both() {
        // The recipe takes a release whose optional archive is missing: b2, the newest, may have a CUDA 12 build without
        // its runtime, the runtime without the build, or neither. None stands in for the pair b1 has.
        let with = |builds: &[&str], runtimes: &[&str]| vec![made_up("b2", builds, runtimes), made_up("b1", &["cpu", "cuda-12.8"], &["cuda-12.8"])];
        let mut nvidia = host("linux", "x64");
        nvidia.nvidia_driver = Some("535.10".into());
        let auto = |builds: Vec<(String, Vec<Archive>)>, host: &Host| plan_from(&Request::default(), host, builds).unwrap();

        // The runtime alone: the build it goes with is b1's, and so is a `--backend cuda` a 12.x driver runs.
        let runtime_alone = with(&["cpu", "cuda-13.5"], &["cuda-12.8", "cuda-13.5"]);
        let plans = auto(runtime_alone.clone(), &nvidia);
        assert_eq!(backends(&plans), ["cuda-12.8", "cpu"]);
        from_build(&plans[0], "b1", "cuda-12.8", 2);
        assert!(plans[0].why.contains("b2 has no cuda-12 build for linux-x64"), "{}", plans[0].why);
        from_build(&plans[1], "b2", "cpu", 1);
        let cuda = Request { backend: Some("cuda".into()), ..Request::default() };
        from_build(&plan_from(&cuda, &nvidia, runtime_alone).unwrap()[0], "b1", "cuda-12.8", 2);

        // Neither: b1's pair.
        from_build(&auto(with(&["cpu"], &[]), &nvidia)[0], "b1", "cuda-12.8", 2);

        // The build alone, with no CUDA 12 runtime on the system: b1's pair, and the reason says what was missing.
        let build_alone = with(&["cpu", "cuda-12.8"], &[]);
        let p = &auto(build_alone.clone(), &nvidia)[0];
        from_build(p, "b1", "cuda-12.8", 2);
        assert!(p.why.contains("b2's cuda-12 build for linux-x64 comes without the CUDA runtime it needs here"), "{}", p.why);
        // With the system's runtime b2's build serves on its own; with b2 named, it goes alone as ever.
        let mut runtime_installed = nvidia.clone();
        runtime_installed.cuda_runtime = Some(12);
        from_build(&auto(build_alone.clone(), &runtime_installed)[0], "b2", "cuda-12.8", 1);
        let pinned = Request { version: Some("b2".into()), ..Request::default() };
        from_build(&plan_from(&pinned, &nvidia, build_alone).unwrap()[0], "b2", "cuda-12.8", 1);

        // A newer minor in a whole pair is the newest build's, not a fall back to b1's older minor.
        from_build(&auto(with(&["cpu", "cuda-12.9"], &["cuda-12.9"]), &nvidia)[0], "b2", "cuda-12.9", 2);

        // A newer minor's build alone: b1's pair. Named in full, it is refused for the runtime it lacks, not as missing;
        // with b2 named too, it goes alone.
        let newer_alone = with(&["cpu", "cuda-12.9"], &["cuda-12.8"]);
        from_build(&auto(newer_alone.clone(), &nvidia)[0], "b1", "cuda-12.8", 2);
        let exact = Request { backend: Some("cuda-12.9".into()), ..Request::default() };
        let e = plan_from(&exact, &nvidia, newer_alone.clone()).unwrap_err();
        assert!(e.starts_with("llama.cpp b2's cuda-12.9 build for linux-x64 needs a CUDA 12 runtime: its release carries none"), "{e}");
        assert!(e.ends_with("pass --version b2 to take the build alone"), "{e}");
        let exact_of_b2 = Request { version: Some("b2".into()), ..exact };
        from_build(&plan_from(&exact_of_b2, &nvidia, newer_alone).unwrap()[0], "b2", "cuda-12.9", 1);
    }

    #[test]
    fn archive_names_say_version_platform_and_backend() {
        let a = parse_name("llama-b11284-bin-ubuntu-cuda-13.4-arm64.tar.gz").unwrap();
        assert_eq!((a.version.as_str(), a.platform.as_str(), a.backend.as_str(), a.cudart), ("b11284", "linux-arm64", "cuda-13.4", false));
        let a = parse_name("cudart-llama-b11284-bin-ubuntu-cuda-12.8-x64.tar.gz").unwrap();
        assert_eq!((a.platform.as_str(), a.backend.as_str(), a.cudart), ("linux-x64", "cuda-12.8", true));
        assert_eq!(parse_name("llama-b11284-bin-macos-arm64.tar.gz").unwrap().backend, "metal");
        assert_eq!(parse_name("llama-b11284-bin-macos-x64.tar.gz").unwrap().backend, "cpu");
        assert_eq!(parse_name("llama-b11284-bin-ubuntu-x64.tar.gz").unwrap().backend, "cpu");
        assert_eq!(parse_name("llama-b11284-bin-ubuntu-openvino-2026.4-x64.tar.gz").unwrap().backend, "openvino-2026.4");
        let a = parse_name("llama-b12470-bin-win-vulkan-x64.zip").unwrap();
        assert_eq!((a.version.as_str(), a.platform.as_str(), a.backend.as_str(), a.cudart), ("b12470", "windows-x64", "vulkan", false));
        assert_eq!(parse_name("llama-b12470-bin-win-cpu-x64.zip").unwrap().backend, "cpu");
        let a = parse_name("cudart-llama-bin-win-cuda-12.4-x64.zip").unwrap();
        assert_eq!((a.version.as_str(), a.platform.as_str(), a.backend.as_str(), a.cudart), ("", "windows-x64", "cuda-12.4", true));
        for bad in ["llama-b11284-bin-win-cpu-x64.tar.gz", "llama-b11284-bin-ubuntu-x64.zip", "llama-bin-win-cuda-12.4-x64.zip", "llama-b11284-xcframework.zip", "llama-v1-bin-ubuntu-x64.tar.gz", "llama-b1-bin-ubuntu-s390x.tar.gz"] {
            assert_eq!(parse_name(bad), None, "{bad}");
        }
    }

    #[test]
    fn windows_takes_the_vulkan_build_where_a_driver_is_and_the_cpu_build_beside_it() {
        let mut win = host("windows", "x64");
        let plans = plan(&Request::default(), &win).unwrap();
        assert_eq!(backends(&plans), ["cpu"]);
        assert!(plans[0].assets[0].name.ends_with("-bin-win-cpu-x64.zip"), "{:?}", plans[0].assets);
        win.vulkan = true;
        let plans = plan(&Request::default(), &win).unwrap();
        assert_eq!(backends(&plans), ["vulkan", "cpu"]);
        assert!(plans[0].why.starts_with("Windows x64, Vulkan"), "{}", plans[0].why);
        // A CUDA build is taken by name, with the runtime its release carries.
        let cuda = plan(&Request { backend: Some("cuda".into()), ..Request::default() }, &win).unwrap();
        assert!(cuda[0].backend.starts_with("cuda-13."), "{}", cuda[0].backend);
        let names: Vec<&str> = cuda[0].assets.iter().map(|a| a.name.as_str()).collect();
        assert!(names.len() == 2 && names[1].starts_with("cudart-llama-bin-win-cuda-13."), "{names:?}");
    }

    #[test]
    fn windows_with_the_amd_display_driver_takes_vulkan_and_rocm_only_by_name() {
        // System32 as AMD's display driver leaves it, read as `Host::detect` reads it: the driver's HIP runtime, which
        // baseRT's engine runs on, and the Vulkan loader.
        let root = std::env::temp_dir().join(format!("superfluid-llamacpp-amd-windows-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let system32 = root.join("System32");
        std::fs::create_dir_all(&system32).unwrap();
        for dll in ["amdhip64_7.dll", "vulkan-1.dll"] {
            std::fs::write(system32.join(dll), "x").unwrap();
        }
        let mut win = superfluid_adapter_kit::install::windows_host(host("windows", "x64"), &system32, &root.join("Program Files"), None, &[]);
        let _ = std::fs::remove_dir_all(&root);
        assert!(win.vulkan, "{win:?}");
        assert_eq!(backends(&plan(&Request::default(), &win).unwrap()), ["vulkan", "cpu"], "the driver alone");
        // With the HIP SDK and a Strix GPU as well, which is what baseRT's engine asks for: the same.
        win.rocm_runtimes = vec!["7.2".into()];
        win.amd_gpus = vec!["gfx1151".into()];
        let plans = plan(&Request::default(), &win).unwrap();
        assert_eq!(backends(&plans), ["vulkan", "cpu"], "the driver, the HIP SDK and a Strix GPU");
        assert!(plans[0].why.ends_with("a Vulkan driver"), "{}", plans[0].why);
        // The ROCm build is still taken when it is named.
        let rocm = plan(&Request { backend: Some("rocm".into()), ..Request::default() }, &win).unwrap();
        assert!(backends(&rocm).len() == 1 && rocm[0].backend.starts_with("rocm-"), "{:?}", backends(&rocm));
        assert!(rocm[0].assets[0].name.contains("-bin-win-rocm-") && rocm[0].assets[0].name.ends_with("-x64.zip"), "{:?}", rocm[0].assets);
    }

    #[test]
    fn a_windows_path_names_the_archive_by_its_file() {
        let win = host("windows", "x64");
        let archive = plan(&Request::default(), &win).unwrap()[0].assets[0].name.clone();
        let version = tested_on("windows-x64")[0].clone();
        for src in [format!(r"C:\Downloads\{archive}"), format!(r".\files\{archive}"), format!("C:/Downloads/{archive}")] {
            let p = &plan(&Request { from: Some(src.clone()), ..Request::default() }, &win).unwrap()[0];
            assert_eq!((p.version.as_str(), p.backend.as_str()), (version.as_str(), "cpu"), "{src}");
            assert_eq!((p.assets[0].name.as_str(), p.assets[0].url.as_str()), (archive.as_str(), src.as_str()), "the file's name is staged; the path is the source");
            assert!(p.assets[0].sha256.is_some(), "a tested archive is checked against the recipe's digest: {src}");
        }
    }

    #[test]
    fn windows_with_an_nvidia_driver_takes_the_cuda_build_it_runs_before_vulkan() {
        let mut win = host("windows", "x64");
        win.vulkan = true;
        // A driver of the 580 branch runs CUDA 13; the machine has no CUDA runtime, so the release's comes too.
        win.nvidia_driver = Some("581.15".into());
        let plans = plan(&Request::default(), &win).unwrap();
        assert_eq!(plans.iter().map(|p| p.backend.split('-').next().unwrap()).collect::<Vec<_>>(), ["cuda", "vulkan", "cpu"]);
        assert!(plans[0].backend.starts_with("cuda-13."), "{}", plans[0].backend);
        assert!(plans[0].assets.len() == 2 && plans[0].assets[1].name.starts_with("cudart-llama-bin-win-cuda-13."), "{:?}", plans[0].assets);
        // With the toolkit's runtime on PATH, the build alone.
        win.cuda_runtime = Some(13);
        assert_eq!(plan(&Request::default(), &win).unwrap()[0].assets.len(), 1);
        // An older driver runs CUDA 12 and not 13.
        win.nvidia_driver = Some("566.36".into());
        let plans = plan(&Request::default(), &win).unwrap();
        assert!(plans[0].backend.starts_with("cuda-12."), "{}", plans[0].backend);
        assert_eq!(plans[0].assets.len(), 2, "the runtime here is 13, so 12's comes with the build");
        // One too old for either leaves Vulkan first.
        win.nvidia_driver = Some("472.12".into());
        assert_eq!(backends(&plan(&Request::default(), &win).unwrap()), ["vulkan", "cpu"]);
    }

    #[test]
    fn a_build_is_tested_on_the_platforms_the_recipe_lists_it_for() {
        let all: Vec<String> = tested().into_iter().map(|(v, _)| v).collect();
        // The legs a nightly needs to pass: every build has their archives.
        assert_eq!(tested_on("macos-arm64"), all);
        assert_eq!(tested_on("linux-x64"), all);
        // Windows came later, and a build that fails there is listed without it.
        let windows = tested_on("windows-x64");
        assert!(!windows.is_empty() && windows.len() < all.len(), "{windows:?}");
        assert!(windows.iter().all(|v| all.contains(v)));
        assert!(tested_on("windows-arm64").is_empty());

        // With no version asked for, each platform takes the newest build tested on it.
        let win = host("windows", "x64");
        assert_eq!(plan(&Request::default(), &win).unwrap()[0].version, windows[0]);
        assert_eq!(plan(&Request::default(), &host("linux", "x64")).unwrap()[0].version, all[0]);

        // A build tested elsewhere alone is asked for by name: refused, with where it is tested.
        let elsewhere = all.iter().find(|v| !windows.contains(v)).unwrap();
        let asked = Request { version: Some(elsewhere.clone()), ..Request::default() };
        let e = plan(&asked, &win).unwrap_err();
        assert!(e.contains("on other platforms, not on windows-x64") && e.contains(&format!("tested there: {}", windows.join(", "))), "{e}");
        assert!(e.contains("--untested"), "{e}");
        assert!(plan(&asked, &host("linux", "x64")).unwrap()[0].tested);
        let e = plan(&Request::default(), &host("windows", "arm64")).unwrap_err();
        assert!(e.contains("not on windows-arm64 (none is tested there)"), "{e}");
    }

    #[test]
    fn the_recipe_lists_a_tested_build_with_every_archive_checked() {
        let builds = tested();
        let (version, archives) = &builds[0];
        assert!(version.starts_with('b'), "{version}");
        assert!(archives.iter().all(|a| a.sha256.as_ref().is_some_and(|s| s.len() == 64) && a.size.is_some_and(|s| s > 0)));
        for platform in ["macos-arm64", "linux-x64", "linux-arm64"] {
            assert!(archives.iter().any(|a| a.platform == platform && !a.cudart), "{platform}");
        }
    }

    #[test]
    fn apple_silicon_gets_metal_and_an_intel_mac_the_cpu_build() {
        let plans = plan(&Request::default(), &host("macos", "arm64")).unwrap();
        assert_eq!(backends(&plans), ["metal"]);
        let p = &plans[0];
        assert_eq!(p.install, format!("{}-metal", p.version));
        assert!(p.tested && p.assets.len() == 1 && p.assets[0].url.starts_with("https://github.com/ggml-org/llama.cpp/releases/download/"));
        assert_eq!(backends(&plan(&Request::default(), &host("macos", "x64")).unwrap()), ["cpu"]);
    }

    #[test]
    fn linux_picks_the_newest_cuda_its_driver_runs_then_falls_back() {
        let (cuda13, cuda12) = (linux_x64("cuda-13."), linux_x64("cuda-12."));
        let mut h = host("linux", "x64");
        h.nvidia_driver = Some("580.95.05".into());
        h.vulkan = true;
        let plans = plan(&Request::default(), &h).unwrap();
        assert_eq!(backends(&plans), [cuda13.as_str(), "vulkan", "cpu"]);
        assert_eq!(plans[0].assets.len(), 2, "no CUDA runtime on the system: its archive comes too");
        assert!(plans[0].assets[1].name.starts_with("cudart-"));
        h.cuda_runtime = Some(13);
        assert_eq!(plan(&Request::default(), &h).unwrap()[0].assets.len(), 1, "the system's CUDA 13 runtime serves");
        h.nvidia_driver = Some("535.10".into());
        assert_eq!(backends(&plan(&Request::default(), &h).unwrap())[0], cuda12, "a 12.x driver runs CUDA 12 only");
        let mut arm = host("linux", "arm64");
        arm.nvidia_driver = Some("535.10".into());
        assert_eq!(backends(&plan(&Request::default(), &arm).unwrap()), ["cpu"], "no CUDA 12 build for arm64");
        let mut amd = host("linux", "x64");
        amd.rocm = true;
        assert_eq!(backends(&plan(&Request::default(), &amd).unwrap()), [linux_x64("rocm-").as_str(), "cpu"]);
    }

    #[test]
    fn a_named_backend_is_the_only_one_and_must_exist() {
        let (cuda13, cuda12) = (linux_x64("cuda-13."), linux_x64("cuda-12."));
        let mut h = host("linux", "x64");
        h.nvidia_driver = Some("580.1".into());
        let named = |b: &str| plan(&Request { backend: Some(b.into()), ..Request::default() }, &h);
        assert_eq!(backends(&named("vulkan").unwrap()), ["vulkan"]);
        assert_eq!(backends(&named("cuda").unwrap()), [cuda13.as_str()], "a family names its newest");
        assert_eq!(backends(&named(&cuda12).unwrap()), [cuda12.as_str()]);
        assert!(named("metal").unwrap_err().contains("has no metal build for linux-x64"));
        h.nvidia_driver = Some("535.10".into());
        let named = |b: &str| plan(&Request { backend: Some(b.into()), ..Request::default() }, &h);
        assert_eq!(backends(&named("cuda").unwrap()), [cuda12.as_str()]);
        assert_eq!(backends(&named(&cuda13).unwrap()), [cuda13.as_str()], "a build named in full is the one asked for");
        h.nvidia_driver = None;
        let named = |b: &str| plan(&Request { backend: Some(b.into()), ..Request::default() }, &h);
        assert_eq!(backends(&named("cuda").unwrap()), [cuda13.as_str()]);
    }

    #[test]
    fn an_untested_build_needs_the_operator_to_say_so() {
        let refused = |v: &str| plan(&Request { version: Some(v.into()), ..Request::default() }, &host("macos", "arm64")).unwrap_err();
        let builds = tested();
        let (newest, oldest) = (&builds[0].0, &builds[builds.len() - 1].0);
        let e = refused("b1");
        assert!(e.contains("not a build this adapter was tested with") && e.contains("--untested"), "{e}");
        assert!(e.contains(&format!("older than {oldest}, the oldest that is")), "{e}");
        let e = refused("b99999999");
        assert!(e.contains(&format!("newer than {newest}, the newest that is")) && e.contains("--untested"), "{e}");
        // A build between two tested ones, where the recipe leaves a gap (it lists what a nightly tested, not every build).
        let gap = builds.windows(2).find(|w| version_key(&w[0].0)[0] > version_key(&w[1].0)[0] + 1).expect("two tested builds with a build between");
        let (above, below) = (&gap[0].0, &gap[1].0);
        let e = refused(&format!("b{}", version_key(below)[0] + 1));
        assert!(e.contains(&format!("lies between {below} and {above}, which are")) && e.contains("--untested"), "{e}");
        assert!(e.contains("checked at load"), "{e}");
    }

    #[test]
    fn a_named_archive_of_a_tested_build_is_checked_against_the_recipe() {
        let (version, archives) = &tested()[0];
        let mac = archives.iter().find(|a| a.platform == "macos-arm64").unwrap();
        let req = Request { from: Some(format!("https://mirror.example/llama/{}", mac.name)), ..Request::default() };
        let plans = plan(&req, &host("linux", "x64")).unwrap();
        assert_eq!(plans.len(), 1);
        let p = &plans[0];
        assert_eq!((p.version.as_str(), p.backend.as_str(), p.install.clone()), (version.as_str(), "metal", format!("{version}-metal")));
        assert_eq!(p.assets[0].sha256, mac.sha256, "the recipe's digest, fetched from anywhere");
        let custom = Request { from: Some("/tmp/llama-custom.tar.gz".into()), ..Request::default() };
        assert!(plan(&custom, &host("linux", "x64")).unwrap_err().contains("custom is not a build"));
        let custom = Request { untested: true, backend: Some("vulkan".into()), ..custom };
        let p = &plan(&custom, &host("linux", "x64")).unwrap()[0];
        assert_eq!((p.install.as_str(), p.tested, p.assets[0].sha256.clone()), ("custom-vulkan", false, None));
    }
}
