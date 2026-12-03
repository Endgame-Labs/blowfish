//! Round F3 tuning knobs: with the `tune` feature, a constant can be read from the file named by
//! `BF_TUNE_FILE` (lines of `name=value`, re-read every half second) so one server can be measured at
//! many settings without a restart. Without the feature this is the default and nothing else.

#[cfg(feature = "tune")]
pub(crate) fn knob(name: &str, default: f64) -> f64 {
    use std::{sync::Mutex, time::Instant};
    static CACHE: Mutex<Option<(Instant, Vec<(String, f64)>)>> = Mutex::new(None);
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if cache
        .as_ref()
        .is_none_or(|(at, _)| at.elapsed().as_millis() > 500)
    {
        let parsed = std::env::var("BF_TUNE_FILE")
            .ok()
            .and_then(|path| std::fs::read_to_string(path).ok())
            .unwrap_or_default()
            .lines()
            .filter_map(|l| {
                let (k, v) = l.split_once('=')?;
                Some((k.trim().to_string(), v.trim().parse().ok()?))
            })
            .collect();
        *cache = Some((Instant::now(), parsed));
    }
    cache
        .as_ref()
        .and_then(|(_, v)| v.iter().find(|(k, _)| k == name).map(|(_, v)| *v))
        .unwrap_or(default)
}

#[cfg(not(feature = "tune"))]
#[inline(always)]
pub(crate) fn knob(_name: &str, default: f64) -> f64 {
    default
}
