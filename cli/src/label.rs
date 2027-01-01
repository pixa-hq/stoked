//! Burns a short caption into the corner of an RGB image.
const GLYPHS: &str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-_./";
/// 3x5 bitmaps, one octal digit per row, top to bottom.
const ROWS: [u16; 40] = [
    0o75557, 0o26227, 0o71747, 0o71717, 0o55711, 0o74717, 0o74757, 0o71122, 0o75757, 0o75717, // 0-9
    0o25755, 0o65656, 0o34443, 0o65556, 0o74647, 0o74644, 0o34553, 0o55755, 0o72227, 0o11152, // A-J
    0o55655, 0o44447, 0o57755, 0o65555, 0o25552, 0o65644, 0o25573, 0o65655, 0o34216, 0o72222, // K-T
    0o55557, 0o55552, 0o55775, 0o55255, 0o55222, 0o71247, 0o00700, 0o00007, 0o00002, 0o11244, // U-Z - _ . /
];

pub fn draw(rgb: &mut [u8], w: usize, h: usize, text: &str) {
    let s = (h / 180).max(1);
    let (bw, bh) = ((text.len() * 4 + 3) * s, 9 * s);
    let mut put = |x: usize, y: usize, f: fn(u8) -> u8| {
        if x < w && y < h {
            for c in &mut rgb[(y * w + x) * 3..][..3] {
                *c = f(*c);
            }
        }
    };
    for y in 0..bh {
        for x in 0..bw {
            put(x, y, |c| c / 4);
        }
    }
    for (i, ch) in text.to_ascii_uppercase().chars().enumerate() {
        let Some(g) = GLYPHS.find(ch) else { continue };
        for y in 0..5 * s {
            for x in 0..3 * s {
                if ROWS[g] >> ((4 - y / s) * 3 + 2 - x / s) & 1 == 1 {
                    put((2 + i * 4) * s + x, 2 * s + y, |_| 235);
                }
            }
        }
    }
}
