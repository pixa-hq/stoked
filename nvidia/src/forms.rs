//! The ray program in two forms. The called one, with the search along a ray as one function, is built in seconds; the
//! laid-in one takes OptiX a minute and draws faster. Runs start with the first and change to the second between two
//! frames, once a thread beside them has built it. Both give the same bits (`the_change_of_form_does_not_show` in the
//! renderer's tests), because ray programs are compiled without fusing multiply and add: fused, the compiler does that
//! in other places in each form.
use crate::{
    Memory, compile, complain,
    cuda::{Card, Handle, card},
    rays::{self, Program},
};
use std::{
    path::PathBuf,
    sync::{
        Arc, Condvar, Mutex, OnceLock, Weak,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

/// For tests and timing, STOKED_NV_RAYS says it: `called` never changes; `laid` waits before the first frame; `after:N`
/// waits after N frames.
#[derive(Clone, Copy)]
enum How {
    WhenBuilt,
    Never,
    After(usize),
}
fn how() -> How {
    static HOW: OnceLock<How> = OnceLock::new();
    *HOW.get_or_init(|| match std::env::var("STOKED_NV_RAYS").as_deref() {
        Ok("called") => How::Never,
        Ok("laid") => How::After(0),
        Ok(s) => s.strip_prefix("after:").and_then(|n| n.parse().ok()).map_or(How::WhenBuilt, How::After),
        Err(_) => How::WhenBuilt,
    })
}

/// The compiled laid-in form, and the seconds OptiX took; 0 if it was there.
type Made = Result<(Arc<Vec<u8>>, f64), String>;
/// The laid-in form of one program, while it is built and after.
struct Laid {
    made: Mutex<Option<Made>>,
    done: Condvar,
}
static BUILDS: Mutex<Vec<Arc<Laid>>> = Mutex::new(vec![]);
impl Laid {
    fn begin(card: &Card, source: &str) -> Arc<Self> {
        let it = Arc::new(Self { made: Mutex::new(None), done: Condvar::new() });
        BUILDS.lock().unwrap().push(it.clone());
        leave_at_once_if_building();
        let known = compile::laid_key(card, source).ok().and_then(|k| mark(card, &k)).is_some_and(|m| m.exists());
        let (to, source) = (it.clone(), source.to_string());
        std::thread::spawn(move || {
            let m = make(&source);
            *to.made.lock().unwrap() = Some(m);
            to.done.notify_all();
        });
        // OptiX has it in its own store, most likely: then no frame needs the slower form.
        if known {
            it.wait(Duration::from_secs(2));
        }
        it
    }
    fn wait(&self, most: Duration) -> Option<Made> {
        let (m, _) = self.done.wait_timeout_while(self.made.lock().unwrap(), most, |m| m.is_none()).unwrap();
        m.clone()
    }
}
/// A command may end while OptiX still builds. The system then takes OptiX's memory apart under the thread that is in
/// it: eight of eight such commands ended with a segmentation fault, their work done. So what runs first at the end of
/// a process looks whether a build goes on, and if so leaves with the exit code given and without taking anything
/// apart. Asked for once OptiX is loaded: the last asked for runs first.
fn leave_at_once_if_building() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    unsafe extern "C" {
        fn on_exit(what: extern "C" fn(i32, *mut std::ffi::c_void), with: *mut std::ffi::c_void) -> i32;
        fn _exit(code: i32) -> !;
    }
    extern "C" fn leave(code: i32, _: *mut std::ffi::c_void) {
        // No waiting here: a lock that is held means that somebody is at work.
        let quiet = BUILDS.try_lock().is_ok_and(|b| b.iter().all(|l| l.made.try_lock().is_ok_and(|m| m.is_some())));
        // SAFETY: ends the process; Rust has written out its own output before the system calls this.
        if !quiet {
            unsafe { _exit(code) }
        }
    }
    // SAFETY: `leave` is a function that lives as long as the process.
    ONCE.call_once(|| {
        unsafe { on_exit(leave, std::ptr::null_mut()) };
    });
}
/// A file that says: this form was built here, for this card and driver. The form itself is in OptiX's store.
fn mark(card: &Card, key: &str) -> Option<PathBuf> {
    let driver = std::fs::read_to_string("/sys/module/nvidia/version").unwrap_or_default();
    let store = std::env::var_os("OPTIX_CACHE_PATH").unwrap_or_default();
    let name = blake3::hash(format!("{key} {:?} {} {store:?}", card.arch, driver.trim()).as_bytes()).to_hex();
    compile::folder().map(|f| f.join(format!("laid-{name}")))
}
/// Held by whoever builds a form, so that commands side by side do not all build it. The system lets go of it when the
/// holder ends, however that happens.
fn only_one(mark: &std::path::Path) -> Option<std::fs::File> {
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn flock(file: i32, what: i32) -> i32;
    }
    std::fs::create_dir_all(mark.parent()?).ok()?;
    let f = std::fs::File::create(mark.with_extension("lock")).ok()?;
    // SAFETY: the file is open; 2 waits until it is ours.
    (unsafe { flock(f.as_raw_fd(), 2) } == 0).then_some(f)
}
fn make(source: &str) -> Made {
    let c = card()?;
    c.enter();
    let code = compile::laid(c, source)?;
    let mark = mark(c, &code.key);
    let _mine = mark.as_deref().and_then(only_one);
    let there = mark.as_ref().is_some_and(|m| m.exists());
    let begun = Instant::now();
    rays::module(c, &code.binary, "the laid-in form", true)?;
    if let Some(m) = mark.filter(|_| !there) {
        let _ = std::fs::write(m, "");
    }
    Ok((Arc::new(code.binary), if there { 0.0 } else { begun.elapsed().as_secs_f64() }))
}

/// What a library keeps for its kernels that follow rays.
pub struct Source {
    pub text: String,
    pub called: Vec<u8>,
    laid: OnceLock<Option<Arc<Laid>>>,
}
impl Source {
    pub fn new(text: &str, called: Vec<u8>) -> Self {
        Self { text: text.into(), called, laid: OnceLock::new() }
    }
}

/// A kernel that follows rays.
pub struct Both {
    name: String,
    called: Program,
    later: Option<Arc<Laid>>,
    laid: OnceLock<Option<Program>>,
    changed: AtomicBool,
}
static KERNELS: Mutex<Vec<Weak<Both>>> = Mutex::new(vec![]);
impl Both {
    pub fn new(card: &Card, source: &Source, name: &str) -> Result<Arc<Self>, String> {
        let called = Program::new(card, &source.called, name)?;
        // Only now, or the two would share the processor while somebody waits for the first picture.
        let later =
            source.laid.get_or_init(|| (!matches!(how(), How::Never)).then(|| Laid::begin(card, &source.text))).clone();
        let it =
            Arc::new(Self { name: name.into(), called, later, laid: OnceLock::new(), changed: AtomicBool::new(false) });
        let mut all = KERNELS.lock().unwrap();
        all.retain(|k| k.strong_count() > 0);
        all.push(Arc::downgrade(&it));
        Ok(it)
    }
    pub fn launch(&self, card: &Card, stream: Handle, args: &[u8], n: [usize; 3]) -> Result<Memory, String> {
        match self.laid.get() {
            Some(Some(p)) if self.changed.load(Ordering::Acquire) => p.launch(card, stream, args, n),
            _ => self.called.launch(card, stream, args, n),
        }
    }
    /// Whether the other form is there and was not tried yet; with `wait` also while it is still being built.
    fn due(&self, wait: bool) -> bool {
        self.laid.get().is_none() && self.later.as_ref().is_some_and(|l| wait || l.wait(Duration::ZERO).is_some())
    }
    fn change(&self, wait: bool) {
        let Some(l) = self.later.as_ref().filter(|_| !self.changed.load(Ordering::Acquire)) else { return };
        let made = match l.wait(if wait { Duration::from_secs(3600) } else { Duration::ZERO }) {
            None => return,
            Some(m) => m,
        };
        let there = self
            .laid
            .get_or_init(|| match made.and_then(|(code, _)| Program::new(card()?, &code, &self.name)) {
                Ok(p) => Some(p),
                Err(e) => {
                    complain("the quicker ray tracing program (drawing goes on with the other)", e);
                    None
                }
            })
            .is_some();
        self.changed.store(there, Ordering::Release);
    }
}

/// Counts the frames that are being drawn and those begun. Several are drawn at once (`stoked shoot` has four threads
/// for it), so a pause may never come by itself: when a change is due, new frames wait here until those under way are
/// done.
struct Gate {
    frames: Mutex<(usize, usize)>,
    left: Condvar,
}
impl Gate {
    const fn new() -> Self {
        Self { frames: Mutex::new((0, 0)), left: Condvar::new() }
    }
    /// `due` is told how many frames were begun; `change` runs while none is drawn, and afterwards `due` must say no.
    fn enter(&self, due: impl Fn(usize) -> bool, change: impl Fn()) {
        let mut f = self.frames.lock().unwrap();
        while due(f.1) {
            if f.0 == 0 {
                change();
                break;
            }
            f = self.left.wait(f).unwrap();
        }
        f.0 += 1;
        f.1 += 1;
    }
    fn leave(&self) {
        self.frames.lock().unwrap().0 -= 1;
        self.left.notify_all();
    }
}
static GATE: Gate = Gate::new();
fn kernels() -> Vec<Arc<Both>> {
    KERNELS.lock().unwrap().iter().filter_map(Weak::upgrade).collect()
}
/// Held while a frame is drawn. The form of the ray programs changes only when one begins and no other is on the way.
/// Whoever holds one must not ask for a second: at a change that would wait for itself.
pub struct Frame(());
pub fn frame() -> Frame {
    let due = |begun| {
        let wait = match how() {
            How::WhenBuilt => false,
            How::After(n) if begun >= n => true,
            _ => return false,
        };
        kernels().iter().any(|k| k.due(wait))
    };
    GATE.enter(due, || {
        let wait = matches!(how(), How::After(_));
        for k in kernels() {
            k.change(wait);
        }
    });
    Frame(())
}
impl Drop for Frame {
    fn drop(&mut self) {
        GATE.leave();
    }
}
/// Which form the kernels have now: how many are called, how many laid in.
pub fn forms() -> (usize, usize) {
    let all = kernels();
    let laid = all.iter().filter(|k| k.changed.load(Ordering::Acquire)).count();
    (all.len() - laid, laid)
}
/// Waits until every laid-in form begun so far is built. The seconds OptiX took for the longest; 0 if they were there.
pub fn built() -> Result<f64, String> {
    let all = BUILDS.lock().unwrap().clone();
    let mut most = 0f64;
    for l in all {
        most = most.max(l.wait(Duration::from_secs(3600)).ok_or("the build does not end")??.1);
    }
    Ok(most)
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Frames that overlap without end: the change still comes, with none on the way, and only once.
    #[test]
    fn a_change_that_is_due_holds_new_frames_back() {
        let gate = Gate::new();
        let (ready, changes, drawn) = (AtomicBool::new(false), Mutex::new(vec![]), Mutex::new(0));
        let due = |_| ready.load(Ordering::Acquire) && changes.lock().unwrap().is_empty();
        let change = || changes.lock().unwrap().push(*drawn.lock().unwrap());
        gate.enter(due, change);
        *drawn.lock().unwrap() += 1;
        gate.enter(due, change);
        *drawn.lock().unwrap() += 1;
        assert!(changes.lock().unwrap().is_empty());
        ready.store(true, Ordering::Release);
        std::thread::scope(|t| {
            let third = t.spawn(|| gate.enter(due, change));
            std::thread::sleep(Duration::from_millis(50));
            assert!(!third.is_finished(), "a frame began while a change was due and two were drawn");
            *drawn.lock().unwrap() -= 1;
            gate.leave();
            std::thread::sleep(Duration::from_millis(50));
            assert!(!third.is_finished(), "a frame began while a change was due and one was drawn");
            *drawn.lock().unwrap() -= 1;
            gate.leave();
            third.join().unwrap();
        });
        gate.enter(due, change);
        assert_eq!((changes.into_inner().unwrap(), gate.frames.into_inner().unwrap()), (vec![0], (2, 4)));
    }
}
