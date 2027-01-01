//! `stoked new`: a folder with a shot that runs as it is, for effects of which the set is made from numbers, not
//! footage.
use crate::{Res, blender, io_err, shoot::fail};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};
use stoked_core::Diagnostic;

pub struct Template {
    pub name: &'static str,
    pub about: &'static str,
    /// Frames worth looking at first.
    look: &'static str,
    /// What to change for what one may be told, in plain words.
    knobs: &'static [[&'static str; 2]],
    files: &'static [(&'static str, &'static str)],
}
const KIT: (&str, &str) = ("kit.py", include_str!("../templates/kit.py"));
macro_rules! file {
    ($dir:literal, $name:literal) => {
        ($name, include_str!(concat!("../templates/", $dir, "/", $name)))
    };
}
pub const TEMPLATES: [Template; 5] = [
    Template {
        name: "wall",
        about: "a masonry wall is blown out by two charges; pieces fly, dust rolls toward the camera",
        look: "14,24,36,60,90",
        knobs: &[
            ["how long the shot is", "`LAST` in build_set.py, then `stoked set` with this folder"],
            ["when a blast goes off", "`frame` of the charge in NAME.json (24 frames a second)"],
            [
                "how large it is",
                "`gas` (cubic meters), `push` (m/s at which pieces fly) and the box `min`, `max` of the charge: what it reaches",
            ],
            ["which way the pieces fly", "`from` of the charge: they fly away from that place"],
            [
                "where it is",
                "the same box, and `from`; the wall is at y = 0, x from -10 to 10, 5.6 high; the camera stands at y = -14",
            ],
            ["how much dust", "`torn`, `blast` in dust.metal"],
            ["how soon the dust clears", "`settle` in dust.metal"],
            ["how fast dust reaches the camera", "`drift` in dust.metal, `gas` of the charge"],
            ["size of the pieces", "`size` of the step `pieces`"],
        ],
        files: &[
            KIT,
            file!("wall", "build_set.py"),
            file!("wall", "shot.json"),
            file!("wall", "checks.json"),
            file!("wall", "dust.metal"),
        ],
    },
    Template {
        name: "blast",
        about: "a charge in open ground: black cloud, jets of earth, falling clods",
        look: "3,8,20,50,100",
        knobs: &[
            ["how long the shot is", "`LAST` in build_set.py, then `stoked set` with this folder"],
            ["how high it goes", "`rise`, `cool` in blast.metal"],
            ["how black it is", "`soot`; `thick` for how dense"],
            ["threads and falling earth", "`threads`, `veil`"],
            ["wind", "`wind`, m/s along x"],
            ["the jets themselves", "the lists AIM, BODY and LATE in blast.metal"],
        ],
        files: &[
            KIT,
            file!("blast", "build_set.py"),
            file!("blast", "shot.json"),
            file!("blast", "checks.json"),
            file!("blast", "blast.metal"),
        ],
    },
    Template {
        name: "fire",
        about: "a small building burns at dusk: flames out of door, windows and roof, dark smoke",
        look: "1,30,60,90,120",
        knobs: &[
            ["how long the shot is", "`LAST` in build_set.py, then `stoked set` with this folder"],
            ["how fierce it is", "`feed` in fire.metal"],
            ["that it grows during the shot", "`grow` below 1"],
            [
                "how much and how black the smoke is",
                "`sooty`, `soot`; for black smoke in good air see \"Black smoke\" in docs/programs.md",
            ],
            ["wind", "`wind`, m/s along x"],
            ["how bright the fire is", "`bright`"],
            ["daylight instead of dusk", "`sky` and a `sun` in build_set.py"],
        ],
        files: &[
            KIT,
            file!("fire", "build_set.py"),
            file!("fire", "shot.json"),
            file!("fire", "checks.json"),
            file!("fire", "fire.metal"),
        ],
    },
    Template {
        name: "water",
        about: "a wall of water runs down a channel and breaks on blocks and posts",
        look: "8,16,24,40,70",
        knobs: &[
            ["how long the shot is", "`LAST` in build_set.py, then `stoked set` with this folder"],
            ["how much water", "the body `Water` in build_set.py"],
            ["how fast it comes", "`start` in water.metal, m/s"],
            ["that it goes on running", "`after`, meters deep"],
            ["foam and spray", "`aerate`, `foam`, `spray`"],
            ["how clear it is", "`clear`, meters light gets"],
            ["what it runs into", "the blocks and posts in build_set.py"],
        ],
        files: &[
            KIT,
            file!("water", "build_set.py"),
            file!("water", "shot.json"),
            file!("water", "checks.json"),
            file!("water", "water.metal"),
        ],
    },
    Template {
        name: "tank",
        about: "a brick tank bursts from the water in it; the flood carries crates and planks off",
        look: "2,10,20,36,60,110",
        knobs: &[
            ["how long the shot is", "`LAST` in build_set.py, then `stoked set` with this folder"],
            ["how much water", "`DEEP` in build_set.py, meters: the wall bears the cube of it"],
            [
                "whether and when the wall gives",
                "`strength` of the step `fall` in NAME.json; the report says under `standing` how near to breaking it stands at the start, 1 being there; `toughness` is how long it takes",
            ],
            ["size of the pieces of the wall", "`size` of the step `pieces`"],
            ["how high things float", "`densities`, kg/m3: water has 1000"],
            ["what else is swept along", "a closed box in build_set.py, its name in `of` and `whole` of `pieces`"],
            ["foam and spray", "`aerate`, `foam`, `spray` in water.metal"],
        ],
        files: &[
            KIT,
            file!("tank", "build_set.py"),
            file!("tank", "shot.json"),
            file!("tank", "checks.json"),
            file!("tank", "water.metal"),
        ],
    },
];
pub fn list() -> String {
    TEMPLATES.iter().map(|t| format!("  {:<7}{}", t.name, t.about)).collect::<Vec<_>>().join("\n")
}

/// Make `set.blend` from its script.
fn build(dir: &Path) -> Res<()> {
    let out = Command::new(blender::program()?)
        .args(["-b", "--factory-startup", "--python-exit-code", "1", "--python"])
        .arg(dir.join("build_set.py"))
        .arg("--")
        .arg(dir.join("set.blend"))
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .output()
        .map_err(|e| fail("start", e))?;
    if out.status.success() && dir.join("set.blend").is_file() {
        return Ok(());
    }
    let text = String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
    let lines: Vec<&str> = text.lines().collect();
    Err(fail("build_set.py", lines[lines.len().saturating_sub(12)..].join("\n")))
}

/// Make the set of a shot again. `shot`: its folder, or a file in it.
pub fn again(shot: &Path) -> Res<Value> {
    if !shot.exists() {
        return Err(vec![Diagnostic::error(
            "NOT_FOUND",
            shot.display().to_string(),
            "there is no such folder or file; name the folder of a shot, as `stoked new` made it",
        )]);
    }
    let dir = if shot.is_dir() {
        shot
    } else {
        shot.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."))
    };
    let script = dir.join("build_set.py");
    if !script.is_file() {
        return Err(vec![Diagnostic::error(
            "NO_SCRIPT",
            script.display().to_string(),
            "there is no build_set.py here. It is the script that makes set.blend; a set made by hand is changed and saved in Blender",
        )]);
    }
    build(dir)?;
    Ok(json!({"set": dir.join("set.blend"), "next": "shoot the shot again: Stoked reads the new set by itself"}))
}

pub fn new(name: &str, from: &str, within: &Path) -> Res<Value> {
    if name.is_empty() || name.starts_with('-') || !name.chars().all(|c| c.is_ascii_alphanumeric() || "-_".contains(c))
    {
        return Err(vec![Diagnostic::error("BAD_NAME", name, "use letters, digits, - and _: it becomes a folder")]);
    }
    let t = TEMPLATES.iter().find(|t| t.name == from).ok_or_else(|| { let d = Diagnostic::error("UNKNOWN_EFFECT", from, format!("there is no template of that name{}\nThere are:\n{}\nFor other effects copy a shot from the table in docs/start.md", stoked_core::diag::perhaps(from, TEMPLATES.iter().map(|t| t.name)), list())); vec![d.with(TEMPLATES.iter().map(|t| t.name))] })?;
    let dir = within.join(name);
    if dir.exists() {
        return Err(vec![Diagnostic::error(
            "EXISTS",
            dir.display().to_string(),
            "this folder is there already, and nothing in it was touched; take another name",
        )]);
    }
    fs::create_dir_all(&dir).map_err(io_err(&dir))?;
    let mut files: Vec<PathBuf> = vec![];
    for (file, text) in t.files {
        let to = dir.join(if *file == "shot.json" { format!("{name}.json") } else { file.to_string() });
        fs::write(
            &to,
            if *file == "checks.json" { text.replace("NAME.json", &format!("{name}.json")) } else { text.to_string() },
        )
        .map_err(io_err(&to))?;
        files.push(to);
    }
    let shot = dir.join(format!("{name}.json"));
    let notes = dir.join("NOTES.md");
    let knobs: String = t.knobs.iter().map(|[a, b]| format!("| {a} | {} |\n", b.replace("NAME", name))).collect();
    fs::write(&notes, format!("# {name}\n\nBegun from the template `{}`: {}. It copies nobody's film; do with it what you like.\n\n| To change | look at |\n|---|---|\n{knobs}\nAfter a change to build_set.py make the set again: `stoked set {}`.\nIs it still sound? `stoked check {}` measures what `checks.json` lists and names the first setting to try. Its limits are those of the template: where you change the shot on purpose, change them too.\nWhat was changed and why:\n", t.name, t.about, dir.display(), dir.display())).map_err(io_err(&notes))?;
    files.push(notes);
    // Without Blender the folder is still good: the set can be made later.
    let shoot = |rest: &str| format!("stoked shoot {} {rest}--out out/{name}", shot.display());
    let next = json!([shoot(&format!("--frames {} ", t.look)), shoot(""), format!("stoked check {}", dir.display())]);
    build(&dir).map_err(|mut d| {
        for x in &mut d {
            x.message +=
                &format!("\nThe files are in {}. Once this is cured: stoked set {}", dir.display(), dir.display());
        }
        d
    })?;
    files.push(dir.join("set.blend"));
    Ok(
        json!({"shot": shot, "files": files, "to_change": t.knobs.iter().map(|[a, b]| (a.to_string(), json!(b.replace("NAME", name)))).collect::<serde_json::Map<_, _>>(), "next": next}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Every template has a shot whose files are all there and whose settings are all known.
    #[test]
    fn templates_are_whole() {
        let dir = std::env::temp_dir().join(format!("stoked-new-{}", std::process::id()));
        for t in &TEMPLATES {
            let to = dir.join(t.name);
            fs::create_dir_all(&to).unwrap();
            for (f, text) in t.files {
                fs::write(to.join(f), text).unwrap();
            }
            let shot = stoked_rigs::steps::Shot::load(&to.join("shot.json")).unwrap();
            for s in shot.steps.values() {
                match s {
                    stoked_rigs::steps::Step::Gas { program, .. } => {
                        stoked_rigs::gas::Effect::load(&to.join(program)).unwrap();
                    }
                    stoked_rigs::steps::Step::Water { program } => {
                        stoked_rigs::water::Effect::load(&to.join(program)).unwrap();
                    }
                    _ => {}
                }
            }
            crate::span(t.look.split(',').next().unwrap()).unwrap();
            // Every setting that is named to a user is there.
            let all: String = t.files.iter().map(|f| f.1).collect();
            for word in t.knobs.iter().flat_map(|k| k[1].split('`').skip(1).step_by(2)) {
                assert!(all.contains(word), "{}: `{word}` is nowhere", t.name);
            }
        }
        fs::remove_dir_all(&dir).unwrap();
    }
    #[test]
    fn a_wrong_name_is_answered_with_the_nearest() {
        let e = new("x", "watter", Path::new("/nowhere")).unwrap_err();
        assert!(e[0].message.contains("did you mean `water`"), "{}", e[0].message);
        assert_eq!(new("a/b", "water", Path::new("/nowhere")).unwrap_err()[0].code, "BAD_NAME");
    }
}
