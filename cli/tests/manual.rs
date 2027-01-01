//! The manual must not lie: every link leads somewhere, and every command that is shown is one that the program has.
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn pages() -> Vec<PathBuf> {
    let top = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let list = |d: PathBuf| fs::read_dir(d).unwrap().flatten().map(|e| e.path()).collect::<Vec<_>>();
    let mut all = vec![top.join("README.md"), top.join("AGENTS.md")];
    all.extend(list(top.join("docs")).into_iter().filter(|p| p.extension().is_some_and(|e| e == "md")));
    all.extend(list(top.join("skills")).into_iter().map(|d| d.join("SKILL.md")).filter(|p| p.is_file()));
    all
}
/// A heading as its link names it: "Smoke, fire" is `smoke-fire`.
fn anchor(heading: &str) -> String {
    heading
        .trim()
        .to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric() || "-_ ".contains(*c))
        .map(|c| if c == ' ' { '-' } else { c })
        .collect()
}

#[test]
fn every_link_leads_somewhere() {
    let mut dead = vec![];
    for page in pages() {
        let text = fs::read_to_string(&page).unwrap();
        for link in text
            .split("](")
            .skip(1)
            .filter_map(|l| l.split(')').next())
            .filter(|l| !l.contains("://") && !l.contains(' '))
        {
            let (file, part) = link.split_once('#').unwrap_or((link, ""));
            let to = if file.is_empty() { page.clone() } else { page.parent().unwrap().join(file) };
            let there = to.exists()
                && (part.is_empty()
                    || fs::read_to_string(&to).is_ok_and(|t| {
                        t.lines().any(|l| l.starts_with('#') && anchor(l.trim_start_matches('#')) == part)
                    }));
            if !there {
                dead.push(format!("{}: {link}", page.display()));
            }
        }
    }
    assert!(dead.is_empty(), "\n{}", dead.join("\n"));
}

#[test]
fn every_command_shown_is_there() {
    let known =
        |c: &str| Command::new(env!("CARGO_BIN_EXE_stoked")).args([c, "--help"]).output().unwrap().status.success();
    let mut shown: BTreeSet<(String, PathBuf)> = BTreeSet::new();
    for page in pages() {
        for l in fs::read_to_string(&page).unwrap().split(['\n', '`', '(']).map(str::trim) {
            if let Some(word) = l.strip_prefix("stoked ").and_then(|r| r.split_whitespace().next())
                && word.len() > 1
                && word.chars().all(|c| c.is_ascii_lowercase())
            {
                shown.insert((word.into(), page.clone()));
            }
        }
    }
    assert!(shown.len() > 10, "nothing was found to check");
    let words: BTreeSet<&String> = shown.iter().map(|x| &x.0).collect();
    let missing: BTreeSet<&String> = words.into_iter().filter(|w| !known(w)).collect();
    assert!(missing.is_empty(), "{:?}", shown.iter().filter(|x| missing.contains(&x.0)).collect::<Vec<_>>());
}
