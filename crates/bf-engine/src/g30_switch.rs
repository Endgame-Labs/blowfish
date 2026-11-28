//! TEMPORARY (Round G30 measurement only; removed before the round ends): arms read from the file
//! named by `BF_G30_SWITCH`, re-read every 250 ms.
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// The switch file's trimmed text, or an empty string when there is none.
pub(crate) fn arm() -> String {
    static LAST: OnceLock<Mutex<(Instant, String)>> = OnceLock::new();
    let last =
        LAST.get_or_init(|| Mutex::new((Instant::now() - Duration::from_secs(10), String::new())));
    let mut last = last.lock().unwrap_or_else(|e| e.into_inner());
    if last.0.elapsed() > Duration::from_millis(250) {
        last.1 = std::env::var("BF_G30_SWITCH")
            .ok()
            .and_then(|path| std::fs::read_to_string(path).ok())
            .map(|text| text.trim().to_string())
            .unwrap_or_default();
        last.0 = Instant::now();
    }
    last.1.clone()
}
/// Whether the arm names `word`.
pub(crate) fn has(word: &str) -> bool {
    arm().split(',').any(|w| w == word)
}
/// The number after `name=` in the arm, if any.
pub(crate) fn value(name: &str) -> Option<usize> {
    arm()
        .split(',')
        .find_map(|w| w.strip_prefix(name)?.strip_prefix('=')?.parse().ok())
}
