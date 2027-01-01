//! Where Blender is. Stoked runs it without a window: to read sets, and to draw finals.
use std::{
    ffi::OsStr,
    path::{Path, PathBuf},
};
use stoked_core::Diagnostic;

type Res<T> = Result<T, Vec<Diagnostic>>;

/// The program among what a name may stand for: the program itself, its folder, or Blender.app.
fn inside(given: &Path) -> Option<PathBuf> {
    if given.is_file() {
        return Some(given.into());
    }
    ["blender", "Contents/MacOS/Blender", "Blender.app/Contents/MacOS/Blender"]
        .iter()
        .map(|p| given.join(p))
        .find(|p| p.is_file())
}
/// The version in the name of an unpacked download, `blender-5.3.1-linux-x64`.
fn version(folder: &Path) -> Option<Vec<u32>> {
    folder
        .file_name()?
        .to_str()?
        .strip_prefix("blender-")?
        .split('-')
        .next()?
        .split('.')
        .map(|n| n.parse().ok())
        .collect()
}
/// Where to look, in this order: STOKED_BLENDER alone if it is set; else the PATH, the usual places, and downloads
/// unpacked in the home folder, the newest first.
fn places(named: Option<&OsStr>, path: Option<&OsStr>, home: Option<&Path>) -> Vec<PathBuf> {
    if let Some(n) = named {
        return vec![n.into()];
    }
    let mut all: Vec<PathBuf> = path.iter().flat_map(std::env::split_paths).map(|d| d.join("blender")).collect();
    all.extend(
        ["/Applications/Blender.app", "/opt/blender", "/usr/local/blender", "/snap/bin/blender"].map(PathBuf::from),
    );
    all.extend(home.iter().flat_map(|h| [h.join("blender"), h.join("Applications/Blender.app")]));
    let mut found: Vec<(Vec<u32>, PathBuf)> = home
        .iter()
        .flat_map(|h| [h.to_path_buf(), h.join("Downloads"), h.join("Applications"), "/opt".into()])
        .filter_map(|d| std::fs::read_dir(d).ok())
        .flatten()
        .flatten()
        .filter_map(|e| Some((version(&e.path())?, e.path())))
        .collect();
    found.sort();
    found.reverse();
    all.extend(found.into_iter().map(|f| f.1));
    all
}
/// The first Blender that has its Python with it, or else the first one. What Homebrew puts on the PATH is a script that
/// starts Blender.app, with nothing beside it.
fn best(places: &[PathBuf]) -> Option<PathBuf> {
    let all: Vec<PathBuf> = places.iter().filter_map(|p| inside(p)).collect();
    all.iter().find(|p| python_of(p).is_some()).or(all.first()).cloned()
}
pub fn program() -> Res<PathBuf> {
    let named = std::env::var_os("STOKED_BLENDER").filter(|n| !n.is_empty());
    let home = std::env::var_os("HOME").map(PathBuf::from);
    if let Some(p) = best(&places(named.as_deref(), std::env::var_os("PATH").as_deref(), home.as_deref())) {
        return std::path::absolute(&p)
            .map_err(|e| vec![Diagnostic::error("IO", p.display().to_string(), e.to_string())]);
    }
    Err(vec![match named {
        Some(n) => Diagnostic::error(
            "NO_BLENDER",
            "STOKED_BLENDER",
            format!(
                "there is no Blender at {}. Name the program `blender`, the folder it lies in, or Blender.app; or unset STOKED_BLENDER and it is looked for",
                Path::new(&n).display()
            ),
        ),
        None => Diagnostic::error(
            "NO_BLENDER",
            "PATH",
            "Blender was not found on the PATH, in /Applications, /opt, or in a folder `blender` or `blender-5.3.1-...` in your home folder or Downloads. Get 5.3 from https://www.blender.org/download/, unpack it, and set STOKED_BLENDER to its folder",
        ),
    }])
}
/// Blender's own Python, which has numpy and can write VDB files without starting Blender.
pub fn python() -> Res<PathBuf> {
    let program = program()?;
    python_of(&program).ok_or_else(|| {
        vec![Diagnostic::error("NO_BLENDER", program.display().to_string(), "this Blender comes without a Python of its own, as those from a Linux distribution or a store often do. Get the one from https://www.blender.org/download/ and set STOKED_BLENDER to its folder")]
    })
}
fn python_of(program: &Path) -> Option<PathBuf> {
    // `blender` may be a link to the real one, whose folder holds the rest. In Blender.app that is beside the program's
    // folder.
    let real = std::fs::canonicalize(program).unwrap_or_else(|_| program.into());
    [real.as_path(), program]
        .iter()
        .filter_map(|p| p.parent())
        .flat_map(|d| [d.to_path_buf(), d.join("../Resources")])
        .filter_map(|d| std::fs::read_dir(d).ok())
        .flatten()
        .flatten()
        .filter_map(|v| std::fs::read_dir(v.path().join("python/bin")).ok())
        .flatten()
        .flatten()
        .map(|p| p.path())
        .find(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("python3.")))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn blender_is_found_by_program_folder_app_and_download() {
        let dir = std::env::temp_dir().join(format!("stoked-where-{}", std::process::id()));
        for f in [
            "blender-5.3.1-linux-x64/blender",
            "blender-5.10.0-linux-x64/blender",
            "app/Blender.app/Contents/MacOS/Blender",
            "blender-notes/blender",
        ] {
            let f = dir.join(f);
            std::fs::create_dir_all(f.parent().unwrap()).unwrap();
            std::fs::write(f, "").unwrap();
        }
        let old = dir.join("blender-5.3.1-linux-x64");
        for given in [old.join("blender"), old.clone()] {
            assert_eq!(inside(&given), Some(old.join("blender")));
        }
        let app = dir.join("app/Blender.app");
        for given in [app.clone(), dir.join("app")] {
            assert_eq!(inside(&given), Some(app.join("Contents/MacOS/Blender")));
        }
        assert_eq!(inside(&dir), None);
        // What is named counts alone, even if it is wrong.
        assert_eq!(
            places(Some(OsStr::new("/nowhere")), Some(old.as_os_str()), Some(&dir)),
            [PathBuf::from("/nowhere")]
        );
        let all = places(None, Some(old.as_os_str()), Some(&dir));
        assert_eq!(all[0], old.join("blender"));
        // 5.10 is newer than 5.3.
        let mine: Vec<_> = all.iter().filter(|p| p.parent() == Some(&dir)).collect();
        assert_eq!(mine, [&dir.join("blender"), &dir.join("blender-5.10.0-linux-x64"), &old]);
        // A script on the PATH that only starts Blender.app: the app is meant, if it has its Python.
        let script = dir.join("blender-notes/blender");
        assert_eq!(best(&[script.clone(), app.clone()]), Some(script.clone()));
        let python = app.join("Contents/Resources/5.3/python/bin/python3.13");
        std::fs::create_dir_all(python.parent().unwrap()).unwrap();
        std::fs::write(&python, "").unwrap();
        assert_eq!(best(&[script, app.clone()]), Some(app.join("Contents/MacOS/Blender")));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
