//! TEMPORARY measurement hook for Round G36 (not committed): a switch file and an `ef` pin,
//! both re-read every 250 ms from the paths in `BF_G36_SWITCH` and `BF_G36_PIN`.
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
static BITS: AtomicU32 = AtomicU32::new(0);
static PIN: AtomicUsize = AtomicUsize::new(0);
fn start() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let read = |var: &str| {
            std::env::var(var)
                .ok()
                .and_then(|p| std::fs::read_to_string(p).ok())
                .and_then(|t| t.trim().parse::<usize>().ok())
        };
        let (sw, pin) = (read("BF_G36_SWITCH"), read("BF_G36_PIN"));
        BITS.store(sw.unwrap_or(0) as u32, Ordering::Relaxed);
        PIN.store(pin.unwrap_or(0), Ordering::Relaxed);
        std::thread::spawn(|| {
            loop {
                std::thread::sleep(std::time::Duration::from_millis(250));
                let sw = std::env::var("BF_G36_SWITCH")
                    .ok()
                    .and_then(|p| std::fs::read_to_string(p).ok())
                    .and_then(|t| t.trim().parse::<u32>().ok())
                    .unwrap_or(0);
                BITS.store(sw, Ordering::Relaxed);
                let pin = std::env::var("BF_G36_PIN")
                    .ok()
                    .and_then(|p| std::fs::read_to_string(p).ok())
                    .and_then(|t| t.trim().parse::<usize>().ok())
                    .unwrap_or(0);
                PIN.store(pin, Ordering::Relaxed);
            }
        });
    });
}
pub fn bits() -> u32 {
    start();
    BITS.load(Ordering::Relaxed)
}
pub fn pin_ef() -> Option<usize> {
    start();
    Some(PIN.load(Ordering::Relaxed)).filter(|p| *p > 0)
}
