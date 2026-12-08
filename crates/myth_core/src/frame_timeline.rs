//! Native CPU timeline for clients built with the `frame_timeline` feature.
//! To record, set MYTH_FRAME_TIMELINE to a new CSV file
//! before process startup. Each row is an observation on the emitting thread. On Windows
//! wall_counter uses raw QPC and thread_cpu_100ns is cumulative kernel + user time;
//! on other native platforms wall_counter is process-relative nanoseconds and CPU is absent.
//! CPU clock resolution can be much coarser than its unit. A present-return row records
//! an API boundary, and does not tell when a compositor displayed the image.

use std::fmt::{self, Display};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::{Mutex, OnceLock};

/// Sparse join keys. Scene publication has no intrinsic application tick. A subsequent
/// renderer attempt supplies both. Distinct views can consume the same publication.
#[derive(Debug, Default, Clone, Copy)]
pub struct FrameKeys {
    pub tick: Option<u64>,
    pub renderer: Option<u64>,
    pub attempt: Option<u64>,
    pub scene: Option<u32>,
    pub publication: Option<u64>,
    pub view: Option<u128>,
    pub target_generation: Option<u64>,
}

impl FrameKeys {
    #[must_use]
    pub fn tick(tick: u64) -> Self {
        Self {
            tick: Some(tick),
            ..Self::default()
        }
    }
}

const HEADER: &str = "event,detail,tick,renderer,attempt,scene,publication,view,target_generation,thread_id,wall_counter,wall_frequency,thread_cpu_100ns,thread_cycles";
static OUTPUT: OnceLock<Option<Mutex<BufWriter<File>>>> = OnceLock::new();

fn output() -> Option<&'static Mutex<BufWriter<File>>> {
    OUTPUT
        .get_or_init(|| {
            if cfg!(target_arch = "wasm32") {
                return None;
            }
            let path = std::env::var_os("MYTH_FRAME_TIMELINE").filter(|p| !p.is_empty())?;
            let file = OpenOptions::new().write(true).create_new(true).open(&path);
            let writer = file.and_then(|file| {
                let mut writer = BufWriter::with_capacity(64 * 1024, file);
                writeln!(writer, "{HEADER}")?;
                writer.flush()?;
                Ok(writer)
            });
            match writer {
                Ok(writer) => Some(Mutex::new(writer)),
                Err(error) => {
                    log::warn!(
                        "cannot open frame timeline {}: {error}",
                        Path::new(&path).display()
                    );
                    None
                }
            }
        })
        .as_ref()
}

#[inline]
#[must_use]
pub fn enabled() -> bool {
    !cfg!(target_arch = "wasm32") && output().is_some()
}

struct Field<T>(Option<T>);
impl<T: Display> Display for Field<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(value) = &self.0 {
            value.fmt(f)?;
        }
        Ok(())
    }
}

/// Preserve ordinary labels verbatim and quote CSV delimiters in application text.
struct CsvText<'a>(&'a str);

impl Display for CsvText<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.0.contains([',', '"', '\r', '\n']) {
            return f.write_str(self.0);
        }
        f.write_str("\"")?;
        for part in self.0.split_inclusive('"') {
            f.write_str(part)?;
            if part.ends_with('"') {
                f.write_str("\"")?;
            }
        }
        f.write_str("\"")
    }
}

/// Emit a boundary. Event names and arbitrary formatted details are CSV escaped.
/// Failure to write diagnostics must never change the outcome of a GPU submission.
#[inline]
pub fn mark(keys: FrameKeys, event: &'static str, detail: impl Display) {
    use std::fmt::Write as _;
    thread_local! {
        static DETAIL: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
    }
    if !enabled() {
        return;
    }
    let (wall, thread, cpu, cycles) = clock::sample();
    // Format caller-supplied text before locking the shared writer. Avoid allocations
    // in steady state and ignore recursive logging from a custom Display implementation.
    let _ = DETAIL.try_with(|buffer| {
        let Ok(mut buffer) = buffer.try_borrow_mut() else {
            return;
        };
        buffer.clear();
        if write!(buffer, "{detail}").is_err() {
            return;
        }
        if let Some(mut writer) = output().and_then(|output| output.lock().ok()) {
            let _ = writeln!(
                writer,
                "{},{},{},{},{},{},{},{},{},{thread},{wall},{},{},{}",
                CsvText(event),
                CsvText(&buffer),
                Field(keys.tick),
                Field(keys.renderer),
                Field(keys.attempt),
                Field(keys.scene),
                Field(keys.publication),
                Field(keys.view),
                Field(keys.target_generation),
                clock::frequency(),
                Field(cpu),
                Field(cycles)
            );
            if matches!(
                event,
                "attempt_end" | "skip" | "redraw_end" | "publication_end"
            ) {
                let _ = writer.flush();
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::CsvText;

    #[test]
    fn csv_quotes_application_text_and_preserves_plain_phase_names() {
        assert_eq!(CsvText("Extract").to_string(), "Extract");
        assert_eq!(CsvText("").to_string(), "");
        assert_eq!(CsvText("a,b").to_string(), "\"a,b\"");
        assert_eq!(CsvText("a\"b\r\nc\"").to_string(), "\"a\"\"b\r\nc\"\"\"");
    }
}

#[cfg(windows)]
mod clock {
    use std::ffi::c_void;
    use std::sync::OnceLock;

    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct FileTime {
        low: u32,
        high: u32,
    }

    impl FileTime {
        fn ticks(self) -> u64 {
            u64::from(self.high) << 32 | u64::from(self.low)
        }
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn QueryPerformanceCounter(value: *mut i64) -> i32;
        fn QueryPerformanceFrequency(value: *mut i64) -> i32;
        fn QueryThreadCycleTime(thread: *mut c_void, cycles: *mut u64) -> i32;
        fn GetCurrentThreadId() -> u32;
        fn GetCurrentThread() -> *mut c_void;
        fn GetThreadTimes(
            thread: *mut c_void,
            created: *mut FileTime,
            exited: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
    }

    pub(super) fn frequency() -> i64 {
        static FREQUENCY: OnceLock<i64> = OnceLock::new();
        *FREQUENCY.get_or_init(|| {
            let mut value = 0;
            // SAFETY: QPF writes a single aligned i64; it always succeeds on supported Windows.
            unsafe {
                QueryPerformanceFrequency(&raw mut value);
            }
            value
        })
    }

    pub(super) fn sample() -> (i64, u32, Option<u64>, Option<u64>) {
        let mut counter = 0;
        let mut cycles = 0;
        let [mut created, mut exited, mut kernel, mut user] = [FileTime::default(); 4];
        // SAFETY: each output points to a distinct initialized value of the Win32 ABI type.
        // GetCurrentThread returns a pseudo-handle valid for this calling thread.
        unsafe {
            QueryPerformanceCounter(&raw mut counter);
            let thread = GetCurrentThread();
            let has_cycles = QueryThreadCycleTime(thread, &raw mut cycles) != 0;
            let ok = GetThreadTimes(
                thread,
                &raw mut created,
                &raw mut exited,
                &raw mut kernel,
                &raw mut user,
            );
            (
                counter,
                GetCurrentThreadId(),
                (ok != 0).then(|| kernel.ticks() + user.ticks()),
                has_cycles.then_some(cycles),
            )
        }
    }
}

#[cfg(not(windows))]
mod clock {
    use std::fmt;
    use std::sync::OnceLock;
    use std::time::Instant;

    pub(super) const fn frequency() -> u64 {
        1_000_000_000
    }

    pub(super) fn sample() -> (u128, impl fmt::Display, Option<u64>, Option<u64>) {
        static START: OnceLock<Instant> = OnceLock::new();
        struct ThreadId(std::thread::ThreadId);
        impl fmt::Display for ThreadId {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{:?}", self.0)
            }
        }
        (
            START.get_or_init(Instant::now).elapsed().as_nanos(),
            ThreadId(std::thread::current().id()),
            None,
            None,
        )
    }
}
