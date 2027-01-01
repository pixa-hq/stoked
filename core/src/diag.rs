//! What the engine tells its user when something is wrong or doubtful: a code, a place, a sentence and ways out.
use serde::Serialize;

/// How bad it is. Only an `Error` stops the work.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Info,
    Warning,
    Error,
}

/// A machine-readable finding. `alternatives` lists valid ways forward.
#[derive(Clone, Debug, Serialize)]
pub struct Diagnostic {
    pub code: &'static str,
    pub severity: Severity,
    pub path: String,
    pub message: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub alternatives: Vec<String>,
}

impl Diagnostic {
    /// Something that stops the work. `path` says where in the shot or which file.
    pub fn error(code: &'static str, path: impl Into<String>, message: impl Into<String>) -> Self {
        Self { code, severity: Severity::Error, path: path.into(), message: message.into(), alternatives: vec![] }
    }
    /// Something that lets the work go on but may not be what was meant.
    pub fn warning(code: &'static str, path: impl Into<String>, message: impl Into<String>) -> Self {
        Self { severity: Severity::Warning, ..Self::error(code, path, message) }
    }
    /// The same, with what could be written instead.
    pub fn with(mut self, alternatives: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.alternatives = alternatives.into_iter().map(Into::into).collect();
        self
    }
}

impl std::fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} at {}: {}", self.code, self.path, self.message)
    }
}
impl std::error::Error for Diagnostic {}

/// Letters to put in, take out, change or swap to get from one word to the other.
fn apart(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut rows = vec![(0..=b.len()).collect::<Vec<usize>>()];
    for i in 1..=a.len() {
        let mut row = vec![i];
        for j in 1..=b.len() {
            let mut best =
                (rows[i - 1][j] + 1).min(row[j - 1] + 1).min(rows[i - 1][j - 1] + usize::from(a[i - 1] != b[j - 1]));
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                best = best.min(rows[i - 2][j - 2] + 1);
            }
            row.push(best);
        }
        rows.push(row);
    }
    rows[a.len()][b.len()]
}
/// The word of `known` that was probably meant, if one is near enough.
pub fn nearest<'a>(word: &str, known: impl IntoIterator<Item = &'a str>) -> Option<&'a str> {
    let word = word.to_lowercase();
    known
        .into_iter()
        .map(|k| {
            let l = k.to_lowercase();
            (
                if l.len().min(word.len()) > 3 && (l.starts_with(&word) || word.starts_with(&l)) {
                    1
                } else {
                    apart(&word, &l)
                },
                k,
            )
        })
        .filter(|(d, _)| *d <= 1 + word.chars().count() / 4)
        .min_by_key(|x| x.0)
        .map(|x| x.1)
}
/// `; did you mean `x`?` or nothing.
pub fn perhaps<'a>(word: &str, known: impl IntoIterator<Item = &'a str>) -> String {
    nearest(word, known).map_or(String::new(), |k| format!("; did you mean `{k}`?"))
}

/// What serde says about a setting, in words that help: which name is wrong, the nearest right one, and the line it
/// stands in. `text` is the file.
pub fn plainly(text: &str, said: &serde_json::Error) -> String {
    let whole = said.to_string();
    let quoted: Vec<&str> = whole.split('`').skip(1).step_by(2).collect();
    let named = |what: &str| -> Option<String> {
        let (wrong, known) = quoted.split_first()?;
        let line = text.lines().position(|l| l.contains(&format!("\"{wrong}\""))).map_or(said.line(), |i| i + 1);
        let mut known = known.to_vec();
        known.sort_unstable();
        Some(format!(
            "line {line}: {what} `{wrong}`{}{}",
            perhaps(wrong, known.iter().copied()),
            if known.is_empty() { String::new() } else { format!(" There are: {}", known.join(", ")) }
        ))
    };
    let found = if whole.starts_with("unknown field") {
        named("there is no setting")
    } else if whole.starts_with("unknown variant") {
        named("there is no")
    } else {
        None
    };
    found.unwrap_or_else(|| {
        // The place is said once, in front.
        let bare = whole.rsplit_once(" at line ").map_or(whole.as_str(), |x| x.0);
        if said.line() > 0 { format!("line {}: {bare}", said.line()) } else { bare.into() }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[derive(serde::Deserialize, Debug)]
    #[serde(deny_unknown_fields)]
    #[allow(dead_code)]
    struct Two {
        strength: f64,
        #[serde(default)]
        shear: f64,
    }
    #[test]
    fn a_mistyped_setting_names_the_right_one_and_its_line() {
        let text = "{\n \"shear\": 1,\n \"strenght\": 2\n}";
        let said = plainly(text, &serde_json::from_str::<Two>(text).unwrap_err());
        assert_eq!(said, "line 3: there is no setting `strenght`; did you mean `strength`? There are: shear, strength");
        let text = "{\n \"shear\": 1\n}";
        assert_eq!(plainly(text, &serde_json::from_str::<Two>(text).unwrap_err()), "line 3: missing field `strength`");
    }
    #[test]
    fn far_words_are_not_guessed() {
        assert_eq!(nearest("frames", ["strength", "shear"]), None);
        assert_eq!(nearest("fric", ["strength", "friction"]), Some("friction"));
        assert_eq!(nearest("Wind", ["wind"]), Some("wind"));
    }
}
