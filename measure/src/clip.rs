//! Reading clips and frame folders through ffmpeg.
use rayon::prelude::*;
use std::{
    io::Read,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};
use stoked_core::Diagnostic;

/// Frames of 8-bit RGB, all the same size and evenly spaced in time.
#[derive(Clone)]
pub struct Clip {
    pub w: usize,
    pub h: usize,
    pub fps: f64,
    pub frames: Vec<Vec<u8>>,
}
impl Clip {
    /// How bright frame `k` is, 0 to 255.
    pub fn gray(&self, k: usize) -> super::Gray {
        super::Gray {
            w: self.w,
            h: self.h,
            v: self.frames[k]
                .chunks_exact(3)
                .map(|c| 0.2126 * c[0] as f32 + 0.7152 * c[1] as f32 + 0.0722 * c[2] as f32)
                .collect(),
        }
    }
    /// Half the size, averaging four pixels into one.
    pub fn half(&self) -> Clip {
        let (w, h) = (self.w / 2, self.h / 2);
        let frames = self
            .frames
            .par_iter()
            .map(|f| {
                let mut out = vec![0u8; w * h * 3];
                for y in 0..h {
                    for x in 0..w {
                        for c in 0..3 {
                            let at = |i: usize, j: usize| f[((y * 2 + j) * self.w + x * 2 + i) * 3 + c] as u16;
                            out[(y * w + x) * 3 + c] = ((at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1) + 2) / 4) as u8;
                        }
                    }
                }
                out
            })
            .collect();
        Clip { w, h, fps: self.fps, frames }
    }
}

/// One picture of 8-bit RGB.
#[derive(Clone)]
pub struct Still {
    pub w: usize,
    pub h: usize,
    pub rgb: Vec<u8>,
}
impl Still {
    /// A picture file, or the first frame of a video.
    pub fn read(path: &Path) -> Result<Self, Diagnostic> {
        if path.is_dir() {
            return Err(fail("NOT_A_PICTURE", path, "this is a folder; name one picture in it"));
        }
        let s = Source::open(path, 24.0)?;
        let out = Command::new("ffmpeg")
            .args(["-v", "error", "-nostdin"])
            .args(&s.input)
            .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            .output()
            .map_err(|e| fail("NO_FFMPEG", path, e.to_string()))?;
        if out.stdout.len() != s.w * s.h * 3 {
            return Err(fail(
                "NOT_A_PICTURE",
                path,
                String::from_utf8_lossy(&out.stderr).lines().next().unwrap_or("could not be read").to_string(),
            ));
        }
        Ok(Self { w: s.w, h: s.h, rgb: out.stdout })
    }
}

/// A file or numbered pictures on disk, not read yet.
#[derive(Clone, Debug)]
pub struct Source {
    pub path: PathBuf,
    input: Vec<String>,
    pub w: usize,
    pub h: usize,
    pub fps: f64,
    pub seconds: f64,
}

fn fail(code: &'static str, p: &Path, m: impl Into<String>) -> Diagnostic {
    Diagnostic::error(code, p.display().to_string(), m)
}

impl Source {
    /// `fps` is for frame folders, which do not say how fast they run.
    pub fn open(path: &Path, fps: f64) -> Result<Self, Diagnostic> {
        if !path.exists() {
            return Err(fail("NO_CLIP", path, "no such file or folder")
                .with(["a video file", "a folder of numbered pictures such as 0001.png"]));
        }
        let mut input = vec!["-i".to_string(), format!("file:{}", path.display())];
        let mut count = None;
        if path.is_dir() {
            let mut found: Vec<(u64, usize, String)> = std::fs::read_dir(path)
                .map_err(|e| fail("IO", path, e.to_string()))?
                .flatten()
                .filter_map(|e| {
                    let p = e.path();
                    let (stem, ext) = (p.file_stem()?.to_str()?.to_string(), p.extension()?.to_str()?.to_string());
                    (["png", "jpg", "jpeg"].contains(&ext.as_str()) && stem.bytes().all(|b| b.is_ascii_digit()))
                        .then(|| (stem.parse().unwrap_or(0), stem.len(), ext))
                })
                .collect();
            found.sort();
            let Some(first) = found.first().cloned() else {
                return Err(fail("NO_FRAMES", path, "the folder holds no numbered pictures")
                    .with(["render the whole clip: `stoked shoot` without --frames"]));
            };
            if let Some(g) = found.windows(2).find(|w| w[1].0 != w[0].0 + 1) {
                return Err(fail(
                    "FRAMES_MISSING",
                    path,
                    format!("frame {} is followed by {}; every frame is needed to measure motion", g[0].0, g[1].0),
                )
                .with(["render without --frames", "pass the clip.mp4 instead"]));
            }
            count = Some(found.len());
            let pattern = path.display().to_string().replace('%', "%%");
            input = vec![
                "-framerate".into(),
                fps.to_string(),
                "-start_number".into(),
                first.0.to_string(),
                "-i".into(),
                format!("file:{pattern}/%0{}d.{}", first.1, first.2),
            ];
        }
        let out = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,avg_frame_rate:format=duration",
                "-of",
                "json",
            ])
            .args(&input)
            .output()
            .map_err(|_| {
                fail("NO_FFMPEG", path, "ffmpeg and ffprobe are needed to read clips").with(["brew install ffmpeg"])
            })?;
        let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap_or_default();
        let s = &v["streams"][0];
        let (Some(w), Some(h)) = (s["width"].as_u64(), s["height"].as_u64()) else {
            return Err(fail(
                "NOT_VIDEO",
                path,
                format!(
                    "no pictures in it: {}",
                    String::from_utf8_lossy(&out.stderr).lines().next().unwrap_or("ffprobe found no video")
                ),
            ));
        };
        let rate = s["avg_frame_rate"]
            .as_str()
            .and_then(|r| {
                let (a, b) = r.split_once('/')?;
                Some(a.parse::<f64>().ok()? / b.parse::<f64>().ok()?)
            })
            .filter(|r| r.is_finite() && *r > 0.0)
            .unwrap_or(fps);
        let seconds = count
            .map(|n| n as f64 / fps)
            .or(v["format"]["duration"].as_str().and_then(|d| d.parse().ok()))
            .unwrap_or(0.0);
        Ok(Self {
            path: path.into(),
            input,
            w: w as usize,
            h: h as usize,
            fps: if count.is_some() { fps } else { rate },
            seconds,
        })
    }
    /// `seconds` from `start` at `fps`, cut to `crop` (x, y, w, h in its own pixels) and resized to w x h.
    /// `worn`: squeezed hard first, as a stand-in for a worse copy of the same film.
    pub fn read(
        &self,
        start: f64,
        seconds: f64,
        fps: f64,
        crop: [usize; 4],
        w: usize,
        h: usize,
        worn: bool,
    ) -> Result<Clip, Diagnostic> {
        let [cx, cy, cw, ch] = crop;
        let filter = format!("fps={fps},crop={cw}:{ch}:{cx}:{cy},scale={w}:{h}:flags=area,setsar=1");
        let source = |c: &mut Command| {
            c.args(["-v", "error", "-nostdin"]);
            if start > 0.0 {
                c.args(["-ss", &format!("{start:.4}")]);
            }
            c.args(["-t", &format!("{seconds:.4}")])
                .args(&self.input)
                .args(["-an", "-sn", "-map", "0:v:0", "-vf", &filter]);
        };
        let raw = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"];
        let mut first = None;
        let mut c = Command::new("ffmpeg");
        if worn {
            let mut a = Command::new("ffmpeg");
            source(&mut a);
            let mut child = a
                .args([
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-crf",
                    "27",
                    "-pix_fmt",
                    "yuv420p",
                    "-f",
                    "nut",
                    "-",
                ])
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| fail("NO_FFMPEG", &self.path, e.to_string()))?;
            c.args(["-v", "error", "-i", "-"]).args(raw).stdin(child.stdout.take().unwrap());
            first = Some(child);
        } else {
            source(&mut c);
            c.args(raw);
        }
        let mut child = c
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| fail("NO_FFMPEG", &self.path, e.to_string()))?;
        let mut err = child.stderr.take().unwrap();
        let said = std::thread::spawn(move || {
            let mut s = String::new();
            let _ = err.read_to_string(&mut s);
            s
        });
        let mut out = child.stdout.take().unwrap();
        let mut frames = vec![];
        loop {
            let mut f = vec![0u8; w * h * 3];
            if out.read_exact(&mut f).is_err() {
                break;
            }
            frames.push(f);
        }
        let _ = child.wait();
        if let Some(mut a) = first {
            let _ = a.wait();
        }
        let said = said.join().unwrap_or_default();
        if frames.len() < 12 {
            return Err(fail(
                "TOO_SHORT",
                &self.path,
                format!(
                    "only {} frames from {start:.2} s on; at least 12 are needed. The clip lasts {:.2} s. {}",
                    frames.len(),
                    self.seconds,
                    said.lines().next().unwrap_or("")
                ),
            ));
        }
        Ok(Clip { w, h, fps, frames })
    }
}
