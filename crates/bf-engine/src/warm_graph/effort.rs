//! Paired query recall controls effort; common query difficulty cancels in the difference.
use std::collections::VecDeque;

/// The lowest effort the controller serves. Round G46: at degree 48 a graph reaches IVF's recall
/// (0.96) near `ef` 40 to 50, so the floor sits below that (it was 64, twice the degree 32).
const MIN: usize = 32;
/// Where a fresh graph's controller starts: near the effort a degree-48 graph needs for IVF's
/// recall on NQ, so it settles in the fewest steps (a graph that falls short climbs by a fifth,
/// one that clears IVF steps down by a fifth).
const START: usize = 48;
const MAX: usize = 4096;
const FIRST: usize = 32;
pub(super) const WINDOW: usize = 512;
/// The window of a step *below* a serving effort: the replay bank, eight full windows (Round GR1).
/// A window of [`WINDOW`] has a standard error near 0.0055, so its 95 percent lower bound clears
/// -0.002 only when the graph is already about 0.009 above IVF, and a graph at parity passes one
/// window in twenty: the controller floored at an effort 0.009 to 0.012 above IVF (PL2 served
/// `ef` 94 at recall 0.963 against IVF's 0.951, where the recall slope says about 60 matches it).
/// Eight windows cut the standard error by a factor of 2.8, to about 0.002, and the same bound and
/// the same rules decide.
pub(super) const DEEP: usize = 8 * WINDOW;

#[derive(Clone)]
pub(super) struct Effort {
    pub trial: usize,
    pub serving: Option<usize>,
    /// An effort has been accepted at some time (it may have been withdrawn since).
    validated: bool,
    bad: usize,
    samples: VecDeque<(f64, f64)>,
}
pub(super) struct Update {
    pub accepted: bool,
    pub changed: bool,
    pub exhausted: bool,
}
impl Effort {
    pub fn new() -> Self {
        Self {
            trial: START,
            serving: None,
            validated: false,
            bad: 0,
            samples: VecDeque::new(),
        }
    }
    /// Start the walk at `effort`, an effort the replaced graph served at, instead of at the
    /// floor. Nothing is accepted by it: an effort that falls short climbs from here, and the
    /// first acceptance is held to the bar of a step below a serving effort (Round G40b): a full
    /// window needs a point estimate at or above IVF *and* a lower bound above -0.002, not the
    /// bare point estimate that accepts a fresh walk's first trial. The old graph's effort was one
    /// lucky draw (0.975 against 0.971), and a bare point estimate carried it forward.
    pub fn start_at(&mut self, effort: usize) {
        if self.is_fresh() {
            self.trial = effort.clamp(MIN, MAX);
            self.validated = true;
        }
    }
    /// True before any observation has moved or accepted anything: a controller just created.
    pub fn is_fresh(&self) -> bool {
        self.serving.is_none()
            && !self.validated
            && self.trial == START
            && self.bad == 0
            && self.samples.is_empty()
    }
    /// True once the controller has measured or accepted something: it holds samples, a serving
    /// effort, or a failed lower bound. A controller that only `start_at` an inherited effort has
    /// none of these.
    pub fn has_evidence(&self) -> bool {
        self.serving.is_some() || self.bad > 0 || !self.samples.is_empty()
    }
    /// Forget the window (keeping the serving effort, the trial, and the failed lower bound), so
    /// the next samples measure the plan as it is now.
    pub fn restart_window(&mut self) {
        self.samples.clear();
    }
    pub fn len(&self) -> usize {
        self.samples.len()
    }
    /// How many samples the current trial's decision reads: [`DEEP`] for a step below a serving
    /// effort, [`WINDOW`] otherwise (a first look, a climb, or the serving effort itself, whose
    /// withdrawal needs evidence at any length and whose recovery should stay quick).
    fn window(&self) -> usize {
        match self.serving {
            Some(serving) if self.trial < serving => DEEP,
            _ => WINDOW,
        }
    }
    /// Means and an approximate 95% interval for paired query recall differences.
    /// Query units preserve correlation among a query's neighbors. A variance floor prevents
    /// an all-equal early window from claiming zero uncertainty.
    pub fn statistics(&self) -> (f64, f64, f64, f64) {
        self.bounds(1.96)
    }
    /// The same, with the interval `z` standard errors wide.
    fn bounds(&self, z: f64) -> (f64, f64, f64, f64) {
        let n = self.len();
        if n == 0 {
            return (0., 0., -1., 1.);
        }
        let graph = self.samples.iter().map(|x| x.0).sum::<f64>() / n as f64;
        let ivf = self.samples.iter().map(|x| x.1).sum::<f64>() / n as f64;
        let gap = graph - ivf;
        let variance = self
            .samples
            .iter()
            .map(|(g, i)| (g - i - gap).powi(2))
            .sum::<f64>()
            / n.saturating_sub(1).max(1) as f64;
        let radius = z * ((variance + 0.25 / n as f64) / n as f64).sqrt();
        (graph, ivf, gap - radius, gap + radius)
    }
    /// Standard errors an early decision needs. The window is read after every sample, and a
    /// 95 percent interval read that often crosses zero by luck: Round G32 measured a graph
    /// accepted on a window of 0.994 against IVF's 0.953 that was noise, and the effort stepped
    /// down on such windows (112, 89, 71) until recall against exact fell below IVF's. Samples
    /// arrive slowly (tens a minute), so most decisions are early, and a full window slides, so it is
    /// read again at every sample. The bar falls from 3.5 standard errors on the first look to 2.4
    /// on a full window (the reported interval stays at 1.96).
    fn z(&self) -> f64 {
        2.4 + 1.1 * (1. - self.len().min(WINDOW) as f64 / WINDOW as f64)
    }
    pub fn settled(&self) -> bool {
        self.serving == Some(self.trial)
            && (self.trial == MIN
                || (self.bad >= MIN && self.trial - self.bad <= self.trial.div_ceil(8)))
    }
    fn lower(&self) -> usize {
        if self.bad < MIN {
            (self.trial * 4 / 5).max(MIN)
        } else if self.trial - self.bad > self.trial.div_ceil(8) {
            self.bad + (self.trial - self.bad) / 2
        } else {
            self.trial
        }
    }
    /// A full window accepts a trial at parity. The first acceptance (nothing validated yet) takes
    /// a point estimate at or above IVF. A step *below* an effort that was already serving must
    /// show that the graph is no more than 0.002 below IVF at the interval's lower bound: at 512
    /// samples the standard error is about 0.0055, so a bare `g >= i` let a true deficit of 0.01
    /// through about one window in eight, and a margin of half the radius did not stop the M4 delta
    /// store accepting effort 90 on a window of 0.9670 against 0.9615 and serving recall 0.958
    /// against IVF's 0.9608 (Round G32). Every step down repeats the draw.
    fn proves_parity(&self, g: f64, i: f64) -> bool {
        if !self.validated || g >= 0.999 {
            return true;
        }
        let (_, _, lower, _) = self.statistics();
        g >= i && lower > -0.002
    }
    pub fn observe(&mut self, graph: f64, ivf: f64) -> Update {
        let previous = self.serving;
        let before = self.trial;
        let mut exhausted = false;
        if graph.is_finite() && ivf.is_finite() {
            self.samples
                .push_back((graph.clamp(0., 1.), ivf.clamp(0., 1.)));
            if self.len() > self.window() {
                self.samples.pop_front();
            }
        }
        if self.len() >= FIRST {
            let (g, i, lower, upper) = self.bounds(self.z());
            // Increase only with evidence of inferiority, or a deficit beyond the dead band at
            // the bounded observation limit. A noisy eight-query window cannot ratchet effort.
            // A bare `g < i` on a full window is a coin flip for a graph at parity (the standard
            // error is 0.0055), and it withdrew the serving effort: the graph stopped answering
            // and a delta store fell from 12,400 to 1,760 q/s for two and a half minutes (Round
            // G32). Only evidence (`upper < 0`) withdraws a serving effort; a deficit inside the
            // window's bound raises the effort that is explored and leaves serving in place.
            let band = {
                let (_, _, lo, up) = self.statistics();
                (up - lo) / 8.
            };
            if upper < 0. || (self.len() == self.window() && g - i < -band) {
                self.bad = self.bad.max(self.trial);
                if upper < 0. && self.serving == Some(self.trial) {
                    self.serving = None;
                }
                if self.trial == MAX {
                    exhausted = self.serving.is_none();
                } else if let Some(good) = self.serving.filter(|good| *good > self.bad) {
                    self.trial = if good - self.bad <= good.div_ceil(8) {
                        good
                    } else {
                        self.bad + (good - self.bad) / 2
                    };
                } else {
                    self.trial = (self.trial * 5).div_ceil(4).min(MAX);
                }
            } else if lower > 0.
                || (self.len() == self.window() && g >= i && self.proves_parity(g, i))
            {
                // Accept on a positive lower bound, or on a full window with no deficit. A
                // shorter window's mean alone is too noisy: at 150 queries the interval is
                // about +-0.022, and a 0.015 deficit passed on luck (Round G26).
                // Preserve a validated serving effort while cheaper trials explore below it.
                self.serving = Some(self.trial);
                self.validated = true;
                if self.len() == self.window() && lower > 0. {
                    self.bad = 0; // Revisit an old lower bound after sustained excess quality.
                }
                self.trial = self.lower();
            }
        }
        let changed = before != self.trial;
        if changed {
            self.samples.clear();
        }
        Update {
            accepted: self.serving != previous && self.serving.is_some(),
            changed,
            exhausted,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn uniform(seed: &mut u64) -> f64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 11) as f64 / (1u64 << 53) as f64
    }
    fn stream(initial: usize) -> (Effort, usize) {
        let mut e = Effort::new();
        e.trial = initial;
        let mut seed = 17;
        let mut changes = 0;
        for _ in 0..12_000 {
            let probability = (0.91 + e.trial as f64 * 0.0005).min(0.999);
            // Correlated hard queries and shared per-neighbor noise are present in both
            // plans. The graph matches IVF's true recall at effort 100.
            let hard = uniform(&mut seed) < 0.04;
            let mut graph = 0.;
            let mut ivf = 0.;
            for _ in 0..10 {
                let u = uniform(&mut seed);
                graph += f64::from(u8::from(!hard && u < probability));
                ivf += f64::from(u8::from(!hard && u < 0.96));
            }
            let update = e.observe(graph / 10., ivf / 10.);
            changes += usize::from(update.changed);
            assert!(!update.exhausted);
            assert!(e.len() <= DEEP);
        }
        (e, changes)
    }
    #[test]
    fn noisy_paired_recall_settles_near_the_true_effort_from_both_directions() {
        for initial in [MIN, 512] {
            let (e, changes) = stream(initial);
            let serving = e
                .serving
                .expect("paired controller must find a serving effort");
            assert!((90..=125).contains(&serving), "{initial}: {serving}");
            assert!(
                changes < 160,
                "unbounded noise-driven oscillation: {changes}"
            );
        }
    }
    /// Round G32: the graph's recall at the effort the controller settles on must not sit below
    /// IVF's, whatever the noise. The graph matches IVF's true recall (0.96) at effort 100 and
    /// loses 0.0005 per step below it; the samples arrive slowly (about 40 a minute), so the
    /// controller sees a few dozen to a few hundred of them per effort. Before this round it looked
    /// at every sample with a 95 percent interval, so a dip it could not see (a true deficit of
    /// 0.01 to 0.03 is invisible in 60 samples) was taken for parity, and the effort drifted down.
    #[test]
    fn the_settled_effort_never_sits_below_ivf_by_more_than_the_noise_floor() {
        let mut worst: f64 = 0.;
        let mut lowest = usize::MAX;
        for seed in 1..=40u64 {
            let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            let mut e = Effort::new();
            for _ in 0..6_000 {
                let probability = (0.91 + e.trial as f64 * 0.0005).min(0.999);
                let hard = uniform(&mut rng) < 0.04;
                let mut graph = 0.;
                let mut ivf = 0.;
                for _ in 0..10 {
                    let u = uniform(&mut rng);
                    graph += f64::from(u8::from(!hard && u < probability));
                    ivf += f64::from(u8::from(!hard && u < 0.96));
                }
                e.observe(graph / 10., ivf / 10.);
            }
            let serving = e.serving.expect("an effort is accepted") as f64;
            let gap = ((0.91 + serving * 0.0005).min(0.999) - 0.96).min(0.);
            worst = worst.min(gap);
            lowest = lowest.min(serving as usize);
        }
        assert!(
            worst > -0.0035,
            "a settled effort sat {worst:.4} below IVF (lowest serving {lowest})"
        );
    }
    /// Round G40: a graph that replaces a served one starts its walk at the old effort, accepts
    /// nothing without evidence, and still climbs when that effort is not enough.
    #[test]
    fn a_walk_that_starts_at_an_inherited_effort_still_needs_evidence_and_can_climb() {
        let mut e = Effort::new();
        e.start_at(100);
        assert_eq!((e.trial, e.serving), (100, None));
        assert!(!e.is_fresh());
        assert!(e.validated, "the first look is held to the lower bound");
        e.start_at(500);
        assert_eq!(e.trial, 100, "a walk that has begun is not restarted");
        for _ in 0..20 {
            e.observe(1., 1.);
        }
        assert_eq!(
            e.serving, None,
            "no acceptance before the first look at 32 samples"
        );
        // An effort that falls short is withdrawn from the trial and climbs, as from the floor.
        for _ in 0..200 {
            e.observe(0.5, 1.);
        }
        assert!(e.trial > 100 && e.serving.is_none());
        let mut f = Effort::new();
        f.start_at(1);
        assert_eq!(f.trial, MIN);
        let mut g = Effort::new();
        g.start_at(MAX * 2);
        assert_eq!(g.trial, MAX, "bounded");
    }
    /// Round G40b: a lucky full window (a point estimate above IVF whose lower bound is well
    /// below it) is accepted by a fresh walk but not by one that started at an inherited effort.
    #[test]
    fn an_inherited_effort_must_clear_the_lower_bound_on_its_first_full_window() {
        let window = |e: &mut Effort| {
            // Paired differences of +0.1 and -0.098 in turn: a mean of +0.001 whose 95 percent
            // lower bound on 512 samples is near -0.008.
            for k in 0..WINDOW {
                let (g, i) = if k % 2 == 0 {
                    (0.95, 0.85)
                } else {
                    (0.85, 0.948)
                };
                e.observe(g, i);
                if e.serving.is_some() {
                    break;
                }
            }
        };
        let mut fresh = Effort::new();
        fresh.trial = 100;
        window(&mut fresh);
        let mut inherited = Effort::new();
        inherited.start_at(100);
        window(&mut inherited);
        assert!(
            fresh.serving.is_some(),
            "the first look of a fresh walk takes a point estimate"
        );
        assert!(
            inherited.serving.is_none(),
            "an inherited effort needs the lower bound too"
        );
    }
    /// Round G32: stepping down from a validated effort takes more than a point estimate at parity.
    /// With the standard error of a full window near 0.0055, a true deficit of 0.0104 (effort 112
    /// here) passed one window in thirty when `g >= i` was enough, and every step down drew again.
    /// Round G32: re-testing the serving effort on a full window at parity must not withdraw it.
    #[test]
    fn a_serving_effort_at_parity_is_never_withdrawn_by_a_full_window() {
        let mut withdrawn = 0;
        for seed in 1..=200u64 {
            let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            let mut e = Effort::new();
            e.validated = true;
            e.serving = Some(100);
            e.trial = 100;
            for _ in 0..(3 * WINDOW) {
                let hard = uniform(&mut rng) < 0.04;
                let pg = 0.96 + (uniform(&mut rng) - 0.5) * 0.28;
                let pi = 0.96 + (uniform(&mut rng) - 0.5) * 0.28;
                let (mut graph, mut ivf) = (0., 0.);
                for _ in 0..10 {
                    graph += f64::from(u8::from(!hard && uniform(&mut rng) < pg));
                    ivf += f64::from(u8::from(!hard && uniform(&mut rng) < pi));
                }
                e.observe(graph / 10., ivf / 10.);
                if e.serving.is_none() {
                    withdrawn += 1;
                    break;
                }
            }
        }
        assert!(
            withdrawn <= 4,
            "{withdrawn} of 200 parity runs lost their serving effort"
        );
    }

    /// Round GR1: a step below a serving effort reads [`DEEP`] samples, so the same bound (a lower
    /// bound above -0.002 at 1.96 standard errors) is tight enough for a graph a few thousandths
    /// above IVF to pass, while a true deficit still fails.
    #[test]
    fn a_step_below_a_serving_effort_needs_a_margin_over_ivf() {
        // The share of deep windows that accept a step whose graph is `deficit` below IVF, and how
        // many samples the accepted ones read.
        let accepted = |deficit: f64, window: usize| {
            let mut passed = 0;
            for seed in 1..=100u64 {
                let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
                let mut e = Effort::new();
                e.validated = true;
                e.serving = Some(125);
                e.trial = 112;
                for _ in 0..window {
                    let hard = uniform(&mut rng) < 0.04;
                    // Per-query luck for each plan (a paired deviation near 0.125).
                    let pg = 0.96 - deficit + (uniform(&mut rng) - 0.5) * 0.28;
                    let pi = 0.96 + (uniform(&mut rng) - 0.5) * 0.28;
                    let (mut graph, mut ivf) = (0., 0.);
                    for _ in 0..10 {
                        graph += f64::from(u8::from(!hard && uniform(&mut rng) < pg));
                        ivf += f64::from(u8::from(!hard && uniform(&mut rng) < pi));
                    }
                    e.observe(graph / 10., ivf / 10.);
                    if e.serving == Some(112) {
                        passed += 1;
                        break;
                    }
                    if e.trial != 112 {
                        break;
                    }
                }
            }
            passed
        };
        let (large, small, parity, near, better) = (
            accepted(0.0104, DEEP),
            accepted(0.0032, DEEP),
            accepted(0., DEEP),
            accepted(-0.004, DEEP),
            accepted(-0.01, DEEP),
        );
        // Before this round a bare `g >= i` accepted 13 of 100 draws of the first.
        assert!(large <= 1, "{large} of 100 accepted a 0.0104 deficit");
        assert!(small <= 5, "{small} of 100 accepted a 0.0032 deficit");
        assert!(
            near > parity && better > near,
            "more gain must pass more often ({parity}, {near}, {better})"
        );
        assert!(
            better >= 90,
            "a gain of 0.01 must nearly always pass: {better} of 100"
        );
        // A graph 0.004 above IVF passed about one window in four at [`WINDOW`] samples.
        let shallow = accepted(-0.004, WINDOW);
        assert!(
            near >= 2 * shallow.max(1),
            "reading {DEEP} samples must at least double the passes of a graph 0.004 above IVF \
             ({near} against {shallow} at {WINDOW})"
        );
    }

    #[test]
    fn an_early_difficult_window_cannot_ratchet_and_failed_lower_trials_keep_serving() {
        let mut e = Effort::new();
        for _ in 0..8 {
            e.observe(0., 1.);
        }
        assert_eq!(e.trial, START);
        assert!(e.serving.is_none());
        e.trial = 128;
        e.samples.clear();
        for _ in 0..128 {
            e.observe(1., 0.9);
            if e.trial != 128 {
                break;
            }
        }
        assert_eq!(e.serving, Some(128));
        assert!(e.trial < 128);
        while e.trial != 128 {
            e.observe(0.8, 0.9);
            assert_eq!(e.serving, Some(128));
        }
        assert!(e.settled());
    }
    #[test]
    fn invalid_samples_are_ignored_and_an_unattainable_target_exhausts_the_bound() {
        let mut e = Effort::new();
        e.observe(f64::NAN, 1.);
        assert_eq!(e.len(), 0);
        for _ in 0..20_000 {
            if e.observe(0.8, 0.95).exhausted {
                assert_eq!(e.trial, MAX);
                assert!(e.serving.is_none());
                return;
            }
        }
        panic!("unattainable quality did not terminate");
    }

    #[test]
    fn parity_is_accepted_only_on_the_full_window() {
        // Round G26: a 150-query window accepted a graph 0.012 below IVF on real data, because the
        // sample mean was above zero by luck. Without a positive lower bound, only a full window
        // may decide, and then only on a gap of at least zero.
        let mut e = Effort::new();
        for n in 1..=WINDOW {
            let d = if n % 2 == 0 { 0.1 } else { -0.1 };
            e.observe(0.9 + d, 0.9);
            if n < WINDOW {
                assert!(e.serving.is_none(), "accepted at {n} samples");
            }
        }
        assert_eq!(e.serving, Some(START));
    }

    #[test]
    fn a_graph_below_ivf_is_never_accepted_at_that_effort() {
        let mut e = Effort::new();
        for n in 0..WINDOW {
            // Query noise around a true deficit of 0.012.
            let noise = if n % 2 == 0 { 0.05 } else { -0.05 };
            e.observe(0.9 + noise - 0.012, 0.9 + noise);
            assert_ne!(e.serving, Some(MIN));
            if e.trial != MIN {
                break;
            }
        }
        assert!(e.trial > MIN, "the deficit must raise the effort");
    }
}
