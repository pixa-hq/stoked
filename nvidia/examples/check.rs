//! `check [--rays] FILE...`: compile Metal files, put one behind the other, for the card, and say what is wrong.
#[cfg(target_os = "linux")]
fn main() {
    let mut files: Vec<String> = std::env::args().skip(1).collect();
    let rays = files.iter().position(|f| f == "--rays").map(|i| files.remove(i)).is_some();
    let text: String =
        files.iter().map(|f| format!("#line 1 \"{f}\"\n{}\n", std::fs::read_to_string(f).expect(f))).collect();
    match stoked_nvidia::check(&text, rays) {
        Ok(k) => println!("{} kernels: {}", k.len(), k.join(" ")),
        Err(e) => {
            println!("{e}");
            std::process::exit(1)
        }
    }
}
#[cfg(not(target_os = "linux"))]
fn main() {}
