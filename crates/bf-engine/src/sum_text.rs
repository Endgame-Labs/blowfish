//! Exact top-k of a monotone expression over plain BM25 clauses without scoring every allowed row.
//!
//! The expression is a tree of `Sum`, `Max`, constant `Product`, and `Saturate` over BM25 clauses,
//! constants, predicate bonuses, and row-wise terms with no BM25 (a recency decay, a saturated
//! attribute). Every node is non-decreasing in each child, so a row outside every clause's list
//! totals at most the expression at the clauses' cutoffs. A row-wise term is bounded by a static
//! upper bound and evaluated exactly for the listed rows only.
//!
//! A `Sum` of two clauses over several segments runs staged rounds instead (`SharedRound`): the
//! segments share one floor per clause and a lower bound for the `k`th total, so the expensive
//! clause is searched only above the floor that bound allows. The acceptance test below is the same.
//!
//! Each segment returns every clause's best `n` rows. The union of those rows is scored exactly
//! under every clause (a search masked to just the union), and the answer is accepted when the
//! `k`th union total is strictly above the sum of every clause's `n`th score: a row outside all of
//! the lists scores at most that sum, so it cannot reach the top `k`, not even on a tie. Otherwise
//! the lists double a bounded number of times, and then the caller runs the full scorer.
use crate::{NamespaceState, segment, snapshot};
use bf_storage::Storage;
use bf_types::*;
use roaring::RoaringBitmap;
use serde_json::Value;
use std::{
    collections::HashMap,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

/// How `Sum` queries have been decided since the process started.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SumOutcomes {
    /// The bound held at the first list length.
    pub first: u64,
    /// The bound held after the lists grew.
    pub grown: u64,
    /// No list length proved the answer, and the full scorer ran.
    pub fallback: u64,
    /// Rounds of a multi-segment `Sum` whose segments fanned out over threads.
    pub parallel_rounds: u64,
    /// Rounds of a multi-segment `Sum` whose segments were driven together on one thread.
    pub sequential_rounds: u64,
    /// Rounds that ran as a staged round (see `SharedRound`), whichever schedule drove them.
    pub staged_rounds: u64,
    /// Rows a staged round's stage 4 ruled out by the cap alone, before the cheap clause scored them.
    pub cap_dropped: u64,
}
static FIRST: AtomicU64 = AtomicU64::new(0);
static GROWN: AtomicU64 = AtomicU64::new(0);
static FALLBACK: AtomicU64 = AtomicU64::new(0);
pub(crate) static PARALLEL_ROUNDS: AtomicU64 = AtomicU64::new(0);
pub(crate) static SEQUENTIAL_ROUNDS: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAGED_ROUNDS: AtomicU64 = AtomicU64::new(0);
static CAP_DROPPED: AtomicU64 = AtomicU64::new(0);
/// Counts of `Sum` queries accepted at the first list length, accepted after growing, and sent
/// to the full scorer, for benchmarks that report how often the bound holds.
pub fn sum_outcomes() -> SumOutcomes {
    SumOutcomes {
        first: FIRST.load(Ordering::Relaxed),
        grown: GROWN.load(Ordering::Relaxed),
        fallback: FALLBACK.load(Ordering::Relaxed),
        parallel_rounds: PARALLEL_ROUNDS.load(Ordering::Relaxed),
        sequential_rounds: SEQUENTIAL_ROUNDS.load(Ordering::Relaxed),
        staged_rounds: STAGED_ROUNDS.load(Ordering::Relaxed),
        cap_dropped: CAP_DROPPED.load(Ordering::Relaxed),
    }
}
/// Record one query's outcome: `Some(round)` for the round (0 first) that accepted, `None` for
/// the fallback. Also traced as a stage line when stage tracing is on.
pub(crate) fn record(round: Option<usize>) {
    let (counter, name) = match round {
        Some(0) => (&FIRST, "first"),
        Some(_) => (&GROWN, "grown"),
        None => (&FALLBACK, "fallback"),
    };
    counter.fetch_add(1, Ordering::Relaxed);
    if crate::ann::trace_stages() {
        eprintln!(
            "STAGE sum outcome {name} round {}",
            round.map_or(-1, |r| r as i64)
        );
    }
}

/// Largest per-clause list a `Sum` query will try before it scores everything.
const MAX_LIST: usize = 4096;
/// Smallest per-clause list.
const MIN_LIST: usize = 64;
/// Most rows a `Decay` search scores exactly per segment while it looks for rows matching no text.
const MAX_WINDOW: usize = 1 << 18;

/// Weights outside this range could overflow or underflow the scaled scores, and then two
/// different BM25 scores could map to one value, so such clauses keep the full scorer.
const WEIGHT_RANGE: std::ops::RangeInclusive<f64> = 1e-9..=1e9;
/// `Saturate` midpoints and exponents outside these ranges could overflow `powf` or collapse
/// most scores to 0 or 1, so such clauses keep the full scorer.
const MIDPOINT_RANGE: std::ops::RangeInclusive<f64> = 1e-6..=1e12;
const EXPONENT_RANGE: std::ops::RangeInclusive<f64> = 0.05..=20.0;
/// Deepest nest of transforms around one clause that still takes the list paths.
const MAX_NEST: usize = 4;

/// One monotone transform applied to a clause's score by the full scorer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Step {
    /// `weight * score` (a constant `Product`, weight in `WEIGHT_RANGE`).
    Mul(f64),
    /// `Saturate`: `1 - 1 / (1 + (max(score, 0) / midpoint) ^ exponent)`.
    Saturate { midpoint: f64, exponent: f64 },
}
/// The transforms around a clause, innermost first. Each is non-decreasing in the score, so
/// the clause keeps its order (rounding may make unequal scores equal, never reverse them).
pub(crate) type Chain = Vec<Step>;

impl Step {
    fn apply(self, s: f64) -> f64 {
        match self {
            Step::Mul(w) => w * s,
            Step::Saturate { midpoint, exponent } => {
                // Exactly `query::score`: ratio first, then one minus it.
                let ratio = 1.0 / (1.0 + (s.max(0.0) / midpoint).powf(exponent));
                1.0 - ratio
            }
        }
    }
}
/// True when scaling can map two different scores to one (so ties need a transformed check).
pub(crate) fn lossy(chain: &[Step]) -> bool {
    chain.iter().any(|s| matches!(s, Step::Saturate { .. }))
}

/// The transforms around a plain BM25 clause, innermost first, or `None` when `x` is anything
/// else (including a weight of 0 or one outside its range, or odd `Saturate` parameters).
pub(crate) fn weights_of(x: &RankBy) -> Option<Chain> {
    match x {
        RankBy::Bm25 { .. } => Some(vec![]),
        RankBy::Product { weight, expr, .. } if WEIGHT_RANGE.contains(weight) => {
            let mut inner = weights_of(expr)?;
            inner.push(Step::Mul(*weight));
            (inner.len() <= MAX_NEST).then_some(inner)
        }
        RankBy::Saturate { expr, params } => {
            let midpoint = crate::query::parameter(params, "midpoint", 1.0).ok()?;
            let exponent = crate::query::parameter(params, "exponent", 1.0).ok()?;
            if !MIDPOINT_RANGE.contains(&midpoint) || !EXPONENT_RANGE.contains(&exponent) {
                return None;
            }
            let mut inner = weights_of(expr)?;
            inner.push(Step::Saturate { midpoint, exponent });
            (inner.len() <= MAX_NEST).then_some(inner)
        }
        _ => None,
    }
}

/// The transforms around a predicate, innermost first: constant positive `Product`s only.
fn bonus_of(x: &RankBy) -> Option<(&Filter, Chain)> {
    match x {
        RankBy::Filter(f) => Some((f, vec![])),
        RankBy::Product { weight, expr, .. } if WEIGHT_RANGE.contains(weight) => {
            let (f, mut inner) = bonus_of(expr)?;
            inner.push(Step::Mul(*weight));
            (inner.len() <= MAX_NEST).then_some((f, inner))
        }
        _ => None,
    }
}

/// A clause's score after its transforms, applied innermost first in `f64` exactly as
/// `query::score` does, so the result has the full scorer's bits.
pub(crate) fn scaled(chain: &[Step], score: f32) -> f64 {
    chain.iter().fold(f64::from(score), |s, step| step.apply(s))
}

/// The transforms of each clause of a flat `Max` of text clauses (or of one transformed clause
/// alone), in `text_clauses` order; `None` when the rank is another shape. A flat `Max` takes
/// each clause's own list, with shared floors (see `Floors`).
pub(crate) fn clause_weights(rank: Option<&RankBy>) -> Option<Vec<Chain>> {
    match rank? {
        RankBy::Max(xs) if !xs.is_empty() => xs.iter().map(weights_of).collect(),
        _ => None,
    }
}
/// Most predicate bonuses one rank may carry (rows split into `2^n` classes, each searched).
const MAX_BONUSES: usize = 2;

/// A rank the bound-and-list path can answer: any monotone expression over BM25 clauses (see
/// `shape_of`), except a flat `Max` of clauses, which has its own, faster path.
pub(crate) fn sum_of_text(rank: Option<&RankBy>) -> bool {
    let flat_max = clause_weights(rank).is_some();
    !flat_max && shape_of(rank).is_some()
}

/// Smallest first list for a plan whose bound is loose (a `Saturate` compresses the scores, and
/// a row-wise term adds slack): it rarely proves the answer at 64 rows, and each wasted round
/// costs as much as the next, so these plans start here.
const LOOSE_LIST: usize = 256;

/// First list length for a query that needs `k` rows, or `None` when the lists would be too long
/// to beat scoring everything.
pub(crate) fn first_list(k: usize, loose: bool) -> Option<usize> {
    let start = if loose { LOOSE_LIST } else { MIN_LIST };
    (1..=MAX_LIST).contains(&k).then(|| k.max(start))
}

/// First list length of a staged round (see `SharedRound`): a quarter of `MAX_LIST`, or `None` when
/// the query wants more than `MAX_LIST / MIN_LIST` rows (past that no list is deep enough, and the
/// query keeps the unstaged ladder: measured on NQ at limit 100 and 1,000, a staged round that fails
/// costs up to 2.6 times the ladder it replaces). A deeper cheap list lowers the floor the expensive
/// clause must be searched with, and the cheap clause costs a fraction of the expensive one, so the
/// list is as short as proves most queries: measured on NQ (2.68M rows, `title` and `text`) with
/// the expensive clause's windows gated by the cheap clause's bounds, 1,024 was the cheapest at limit
/// 50 (13.7 CPU-ms against 15.6 at 4,096) and level with the best at limit 10 (512 was 6 percent
/// cheaper, within the spread of the runs).
pub(crate) fn first_shared_list(k: usize) -> Option<usize> {
    (k >= 1 && k.saturating_mul(MIN_LIST) <= MAX_LIST).then_some(MAX_LIST / 4)
}

/// The list length that asks for every matching row: the last round before the full scorer.
pub(crate) const ALL_MATCHES: usize = usize::MAX;

/// The stream length after `MAX_LIST` for a plan with streams: a stream's rows need no column reads
/// (their values come from the attribute's dictionary), so it can run deeper than the text lists,
/// which a boost that is flat near its top needs to bound the rows it leaves out.
pub(crate) const STREAM_LIST: usize = 16384;

/// The next list length after `n`: four times as long up to `MAX_LIST`, then every matching row
/// (which scores only the rows that match some clause, and needs no bound), then `None`.
pub(crate) fn next_list(n: usize, streams: bool) -> Option<usize> {
    match n {
        MAX_LIST if streams => Some(STREAM_LIST),
        ALL_MATCHES => None,
        n if n * 4 <= MAX_LIST => Some(n * 4),
        _ => Some(ALL_MATCHES),
    }
}

/// One clause with its tokens, parameters, and corpus statistics.
pub(crate) struct Clause<'a> {
    pub attribute: &'a str,
    pub key: Vec<u8>,
    pub query: bf_text::Query,
    pub cfg: FullTextConfig,
    pub stats: &'a bf_text::CorpusStats,
}

/// A predicate bonus: rows matching `filter` gain `weights` applied to 1.
pub(crate) struct Bonus<'a> {
    pub filter: &'a Filter,
    pub weights: Chain,
}

/// A node of the expression. Children are evaluated and combined exactly as `query::score` does
/// (`f64`, in rank order), so totals carry the full scorer's bits.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Expr {
    /// The raw BM25 score of text clause `i`.
    Text(usize),
    /// The transformed value of predicate bonus `j` for the row's class.
    Bonus(usize),
    /// Row-wise term `j` (no BM25), evaluated per listed row.
    Doc(usize),
    Const(f64),
    Sum(Vec<Expr>),
    /// `Max` starts from 0, as the full scorer's does.
    Max(Vec<Expr>),
    Mul(f64, Box<Expr>),
    Saturate {
        midpoint: f64,
        exponent: f64,
        expr: Box<Expr>,
    },
    /// `Dist` of a text clause: `|score - origin|`, not monotone, so only the root may be one
    /// (see `Shape::dist`).
    Dist {
        origin: f64,
        expr: Box<Expr>,
    },
    /// `Decay`: non-increasing in its child, so only the root may be one (see `Shape::decreasing`).
    Decay {
        midpoint: f64,
        exponent: f64,
        expr: Box<Expr>,
    },
}

/// A term with no BM25 whose value depends on the row (attributes), with a static upper bound.
pub(crate) struct DocTerm<'a> {
    pub rank: &'a RankBy,
    /// No row's value exceeds this (as the full scorer computes it); `None` for a term with no
    /// static bound (a bare attribute), which needs a stream.
    pub upper: Option<f64>,
    /// Attributes the term reads.
    pub columns: std::collections::BTreeSet<String>,
    /// The term is a non-decreasing function of this one attribute alone, so a segment can list its
    /// rows from the largest value down (the attribute's sorted dictionary) as a second source of
    /// candidates, and bound every row not yet listed by the term at the last value listed.
    pub stream: Option<String>,
}

/// A rank the list paths can answer: its expression and the pieces it refers to.
pub(crate) struct Shape<'a> {
    pub expr: Expr,
    pub bonuses: Vec<(&'a Filter, Chain)>,
    pub docs: Vec<DocTerm<'a>>,
    /// Text clauses, in `text_clauses` order.
    pub texts: usize,
    /// The root is a `Decay` of an expression over text alone: the best rows are the ones that
    /// match least, so the rows that match no text win and the bound-and-list search does not apply.
    pub decreasing: bool,
    /// The root is `Dist(BM25, origin)`: the winners are the rows farthest from the origin, which
    /// are the best-scoring rows or the rows that match no text (see `SegmentSum::dist_candidates`).
    pub dist: Option<f64>,
}

fn has_text(x: &RankBy) -> bool {
    match x {
        RankBy::Bm25 { .. } => true,
        RankBy::Sum(xs) | RankBy::Max(xs) => xs.iter().any(has_text),
        RankBy::Product { expr, .. }
        | RankBy::Saturate { expr, .. }
        | RankBy::Decay { expr, .. }
        | RankBy::Dist { expr, .. } => has_text(expr),
        _ => false,
    }
}

/// `Saturate` and `Decay` parameters that keep the result in `[0, 1]`.
pub(crate) fn bounded_params(params: &serde_json::Value) -> Option<(f64, f64)> {
    let midpoint = crate::query::parameter(params, "midpoint", 1.0).ok()?;
    let exponent = crate::query::parameter(params, "exponent", 1.0).ok()?;
    (MIDPOINT_RANGE.contains(&midpoint) && EXPONENT_RANGE.contains(&exponent))
        .then_some((midpoint, exponent))
}

/// A static upper bound of a term with no BM25, or `None` when there is none (an attribute on its
/// own is unbounded). Bounds are computed with the same `f64` operations as the full scorer, which
/// are monotone, so no row's value exceeds them.
fn upper_of(x: &RankBy, columns: &mut std::collections::BTreeSet<String>) -> Option<f64> {
    match x {
        RankBy::Constant(n) => n.as_f64().filter(|v| v.is_finite() && *v >= 0.0),
        // A predicate beyond the classes' limit: 1 where it matches, 0 elsewhere.
        RankBy::Filter(f) => {
            filter_columns(f, columns);
            Some(1.0)
        }
        RankBy::Saturate { expr, params } | RankBy::Decay { expr, params } => {
            bounded_params(params)?;
            // The inner value must be computable per row; its own bound is not needed.
            inner_columns(expr, columns)?;
            Some(1.0)
        }
        RankBy::Product { weight, expr, .. } if weight.is_finite() => {
            Some(weight * upper_of(expr, columns)?)
        }
        RankBy::Sum(xs) if !xs.is_empty() => xs
            .iter()
            .map(|x| upper_of(x, columns))
            .collect::<Option<Vec<_>>>()
            .map(|v| v.into_iter().sum()),
        RankBy::Max(xs) if !xs.is_empty() => xs
            .iter()
            .map(|x| upper_of(x, columns))
            .collect::<Option<Vec<_>>>()
            .map(|v| v.into_iter().fold(0.0, f64::max)),
        _ => None,
    }
}

/// The attributes a predicate reads (`id` is always in a row's document).
fn filter_columns(f: &Filter, columns: &mut std::collections::BTreeSet<String>) {
    match f {
        Filter::And(fs) | Filter::Or(fs) => fs.iter().for_each(|f| filter_columns(f, columns)),
        Filter::Not(f) => filter_columns(f, columns),
        Filter::Compare { attribute, .. } => {
            if attribute != "id" {
                columns.insert(attribute.clone());
            }
        }
    }
}

/// The attributes an unbounded inner term reads (`Attribute`, `Dist`, and arithmetic over them);
/// `None` for anything else.
fn inner_columns(x: &RankBy, columns: &mut std::collections::BTreeSet<String>) -> Option<()> {
    match x {
        RankBy::Constant(_) => Some(()),
        RankBy::Attribute(name) => {
            columns.insert(name.clone());
            Some(())
        }
        RankBy::Dist { expr, .. } => inner_columns(expr, columns),
        RankBy::Product { expr, .. }
        | RankBy::Saturate { expr, .. }
        | RankBy::Decay { expr, .. } => inner_columns(expr, columns),
        RankBy::Sum(xs) | RankBy::Max(xs) => xs.iter().try_for_each(|x| inner_columns(x, columns)),
        _ => None,
    }
}

/// The one attribute a term reads when the term is non-decreasing in that attribute's numeric value
/// (as `Attribute` reads it: a missing or non-numeric value is 0): constants, `Attribute`,
/// non-negative constant `Product`s, and `Sum`, `Max`, and `Saturate` of such terms. `None` when the
/// term reads no attribute, reads two, or is not monotone (`Dist`, `Decay`, a predicate).
pub(crate) fn monotone_attribute(x: &RankBy) -> Option<String> {
    fn go(x: &RankBy, attr: &mut Option<String>) -> bool {
        match x {
            RankBy::Constant(n) => n.as_f64().is_some_and(f64::is_finite),
            RankBy::Attribute(name) => match attr {
                Some(a) => a == name,
                None => {
                    *attr = Some(name.clone());
                    true
                }
            },
            RankBy::Product { weight, expr, .. } => {
                weight.is_finite() && *weight >= 0.0 && go(expr, attr)
            }
            RankBy::Sum(xs) | RankBy::Max(xs) => !xs.is_empty() && xs.iter().all(|x| go(x, attr)),
            RankBy::Saturate { expr, params } => bounded_params(params).is_some() && go(expr, attr),
            _ => false,
        }
    }
    let mut attr = None;
    go(x, &mut attr).then_some(attr).flatten()
}

struct Build<'a> {
    texts: usize,
    bonuses: Vec<(&'a Filter, Chain)>,
    docs: Vec<DocTerm<'a>>,
}

impl<'a> Build<'a> {
    fn expr(&mut self, x: &'a RankBy) -> Option<Expr> {
        if !has_text(x) {
            return self.rowwise(x);
        }
        Some(match x {
            RankBy::Bm25 { .. } => {
                self.texts += 1;
                Expr::Text(self.texts - 1)
            }
            RankBy::Sum(xs) if !xs.is_empty() => {
                Expr::Sum(xs.iter().map(|x| self.expr(x)).collect::<Option<_>>()?)
            }
            RankBy::Max(xs) if !xs.is_empty() => {
                Expr::Max(xs.iter().map(|x| self.expr(x)).collect::<Option<_>>()?)
            }
            RankBy::Product { weight, expr, .. } if WEIGHT_RANGE.contains(weight) => {
                Expr::Mul(*weight, Box::new(self.expr(expr)?))
            }
            RankBy::Saturate { expr, params } => {
                let (midpoint, exponent) = bounded_params(params)?;
                Expr::Saturate {
                    midpoint,
                    exponent,
                    expr: Box::new(self.expr(expr)?),
                }
            }
            _ => return None,
        })
    }
    /// A term with no BM25: a constant, a predicate bonus, or a row-wise term.
    fn rowwise(&mut self, x: &'a RankBy) -> Option<Expr> {
        if let RankBy::Constant(n) = x {
            return n
                .as_f64()
                .filter(|v| v.is_finite() && *v >= 0.0)
                .map(Expr::Const);
        }
        // The first predicates split rows into classes (exact); later ones are row-wise terms.
        if self.bonuses.len() < MAX_BONUSES
            && let Some((filter, chain)) = bonus_of(x)
        {
            self.bonuses.push((filter, chain));
            return Some(Expr::Bonus(self.bonuses.len() - 1));
        }
        let stream = monotone_attribute(x);
        // A combination of several attributes is not one stream, but each of its monotone pieces
        // can be: its nodes join the expression tree and every piece lists its own best rows.
        if stream.is_none() {
            let (docs, bonuses) = (self.docs.len(), self.bonuses.len());
            if let Some(expr) = self.split(x) {
                return Some(expr);
            }
            self.docs.truncate(docs);
            self.bonuses.truncate(bonuses);
        }
        let mut columns = Default::default();
        let upper = upper_of(x, &mut columns);
        if upper.is_none() {
            // Without a static bound the term needs a stream, and every row's value must be computable.
            stream.as_ref()?;
            columns.extend(stream.clone());
        }
        self.docs.push(DocTerm {
            rank: x,
            upper,
            columns,
            stream,
        });
        Some(Expr::Doc(self.docs.len() - 1))
    }
}

impl<'a> Build<'a> {
    /// A term with no BM25 that combines pieces (`Sum`, `Max`, a positive `Product`, or `Saturate`),
    /// as expression nodes over its pieces, each a row-wise term of its own. The nodes evaluate
    /// exactly as `query::arithmetic` does, and every one is non-decreasing in its children.
    fn split(&mut self, x: &'a RankBy) -> Option<Expr> {
        Some(match x {
            RankBy::Sum(xs) if !xs.is_empty() => {
                Expr::Sum(xs.iter().map(|x| self.rowwise(x)).collect::<Option<_>>()?)
            }
            RankBy::Max(xs) if !xs.is_empty() => {
                Expr::Max(xs.iter().map(|x| self.rowwise(x)).collect::<Option<_>>()?)
            }
            RankBy::Product { weight, expr, .. } if WEIGHT_RANGE.contains(weight) => {
                Expr::Mul(*weight, Box::new(self.rowwise(expr)?))
            }
            RankBy::Saturate { expr, params } => {
                let (midpoint, exponent) = bounded_params(params)?;
                Expr::Saturate {
                    midpoint,
                    exponent,
                    expr: Box::new(self.rowwise(expr)?),
                }
            }
            _ => return None,
        })
    }
}

/// The expression of a rank the list paths can answer, or `None` for another shape.
pub(crate) fn shape_of(rank: Option<&RankBy>) -> Option<Shape<'_>> {
    let rank = rank?;
    // A bare clause has its own, faster path.
    if matches!(rank, RankBy::Bm25 { .. }) {
        return None;
    }
    let mut build = Build {
        texts: 0,
        bonuses: vec![],
        docs: vec![],
    };
    let mut decreasing = false;
    let mut dist = None;
    let expr = match rank {
        RankBy::Dist { expr, origin } => {
            // Only a plain clause: the other expressions keep the full scorer.
            let (RankBy::Bm25 { .. }, Some(t)) = (&**expr, origin.as_f64()) else {
                return None;
            };
            if !t.is_finite() {
                return None;
            }
            dist = Some(t);
            Expr::Dist {
                origin: t,
                expr: Box::new(build.expr(expr)?),
            }
        }
        RankBy::Decay { expr, params } => {
            let (midpoint, exponent) = bounded_params(params)?;
            let inner = build.expr(expr)?;
            // Bonuses and row-wise terms make rows that match no text differ from each other.
            if !build.bonuses.is_empty() || !build.docs.is_empty() {
                return None;
            }
            decreasing = true;
            Expr::Decay {
                midpoint,
                exponent,
                expr: Box::new(inner),
            }
        }
        _ => build.expr(rank)?,
    };
    (build.texts > 0).then_some(Shape {
        expr,
        bonuses: build.bonuses,
        docs: build.docs,
        texts: build.texts,
        decreasing,
        dist,
    })
}

/// A rank ready to run: its text clauses, predicate bonuses, row-wise terms, and expression.
pub(crate) struct SumPlan<'a> {
    pub clauses: Vec<Clause<'a>>,
    pub bonuses: Vec<Bonus<'a>>,
    pub docs: Vec<DocTerm<'a>>,
    pub expr: Expr,
    /// See `Shape::decreasing`.
    pub decreasing: bool,
    /// See `Shape::dist`.
    pub dist: Option<f64>,
    /// `(a, b, j)` when `expr` adds text clauses `a` and `b` and row-wise term `j` (as
    /// `Expr::pair_with_doc` finds), which `total` then adds directly.
    pub pair_doc: Option<(usize, usize, usize)>,
}

impl Expr {
    /// `(a, b, j)` when this adds text clauses `a` and `b` and row-wise term `j`, in the order
    /// `(a + b) + j` that the general evaluation uses.
    pub(crate) fn pair_with_doc(&self) -> Option<(usize, usize, usize)> {
        let Self::Sum(nodes) = self else {
            return None;
        };
        match nodes.as_slice() {
            [Self::Sum(inner), Self::Doc(j)] | [Self::Doc(j), Self::Sum(inner)] => {
                match inner.as_slice() {
                    [Self::Text(a), Self::Text(b)] => Some((*a, *b, *j)),
                    _ => None,
                }
            }
            [Self::Text(a), Self::Text(b), Self::Doc(j)] => Some((*a, *b, *j)),
            _ => None,
        }
    }
}

impl SumPlan<'_> {
    /// The total of one row: `text(i)` is clause `i`'s raw score, `bonus[j]` the transformed value
    /// of bonus `j` for the row's class, and `doc(j)` row-wise term `j`.
    pub(crate) fn total(
        &self,
        text: &impl Fn(usize) -> f64,
        bonus: &[f64],
        doc: &impl Fn(usize) -> f64,
    ) -> f64 {
        fn go(e: &Expr, t: &impl Fn(usize) -> f64, b: &[f64], d: &impl Fn(usize) -> f64) -> f64 {
            match e {
                Expr::Text(i) => t(*i),
                Expr::Bonus(j) => b[*j],
                Expr::Doc(j) => d(*j),
                Expr::Const(c) => *c,
                Expr::Sum(xs) => xs.iter().map(|x| go(x, t, b, d)).sum(),
                Expr::Max(xs) => xs.iter().map(|x| go(x, t, b, d)).fold(0.0, f64::max),
                Expr::Mul(w, x) => w * go(x, t, b, d),
                Expr::Dist { origin, expr } => (go(expr, t, b, d) - origin).abs(),
                Expr::Saturate {
                    midpoint,
                    exponent,
                    expr,
                } => {
                    let x = go(expr, t, b, d).max(0.0);
                    let ratio = 1.0 / (1.0 + (x / midpoint).powf(*exponent));
                    1.0 - ratio
                }
                Expr::Decay {
                    midpoint,
                    exponent,
                    expr,
                } => {
                    let x = go(expr, t, b, d).max(0.0);
                    1.0 / (1.0 + (x / midpoint).powf(*exponent))
                }
            }
        }
        // The usual shape (two clauses and one row-wise term, added) skips the recursion. It adds
        // in the same order as `go`, so the total is the same bit for bit.
        if let Some((a, b, j)) = self.pair_doc {
            return (text(a) + text(b)) + doc(j);
        }
        go(&self.expr, text, bonus, doc)
    }
    /// True when a round can share one floor per clause across segments (`SharedRound`): plain
    /// text clauses combined by the expression, with no bonus classes, `Dist`, or `Decay`, and no
    /// value for a row that matches nothing. Row-wise terms are allowed when each is a
    /// non-decreasing function of one attribute (a stream), so its value is bounded by the
    /// attribute's largest value (a segment must also hold the attribute's dictionary: `can_stage`).
    pub(crate) fn shares(&self) -> bool {
        self.bonuses.is_empty()
            && self.docs.iter().all(|d| d.stream.is_some())
            && !self.decreasing
            && self.dist.is_none()
            && self.clauses.len() == 2
            && self.total(&|_| 0.0, &[], &|_| 0.0) <= 0.0
    }
    /// True when the strict bound is usually loose: a `Saturate` over text compresses scores, and a
    /// row-wise term adds its whole upper bound to every row outside the lists.
    pub(crate) fn loose(&self) -> bool {
        fn saturates(e: &Expr) -> bool {
            match e {
                Expr::Saturate { .. } => true,
                Expr::Sum(xs) | Expr::Max(xs) => xs.iter().any(saturates),
                Expr::Mul(_, x) | Expr::Decay { expr: x, .. } | Expr::Dist { expr: x, .. } => {
                    saturates(x)
                }
                _ => false,
            }
        }
        !self.docs.is_empty() || saturates(&self.expr)
    }
    /// The largest total of a row that matches no text, in the best bonus class.
    pub(crate) fn unmatched_bound(&self) -> f64 {
        let bonus: Vec<f64> = self
            .bonuses
            .iter()
            .map(|b| scaled(&b.weights, 1.0))
            .collect();
        let docs: Vec<f64> = self
            .docs
            .iter()
            .map(|d| d.upper.unwrap_or(f64::INFINITY))
            .collect();
        self.bound(&vec![0.0; self.clauses.len()], &bonus, &docs)
    }
    /// The largest total a row can reach when no text clause scores above `cutoffs`.
    pub(crate) fn bound(&self, cutoffs: &[f32], bonus: &[f64], docs: &[f64]) -> f64 {
        self.total(&|i| f64::from(cutoffs[i]), bonus, &|j| docs[j])
    }
}

/// Rows that share one match pattern over the bonus predicates, so one bonus value each.
pub(crate) struct Class {
    pub rows: RoaringBitmap,
    /// Transformed value of each bonus for these rows.
    pub bonus: Vec<f64>,
}

/// A segment ready to answer list searches: its allowed rows split into classes by which bonus
/// predicates they match (one class when there are none), and one text index per clause.
pub(crate) struct SegmentSum {
    store: Storage,
    /// Position in the state's segment list (the segment itself is borrowed from the state when a
    /// rare path needs it, since cloning one copies its schema and file table).
    index: usize,
    pub classes: Vec<Class>,
    pub readers: Vec<Arc<bf_text::SegmentReader>>,
    /// Row order is ID order (proven by a validated ID list), needed to pick the lowest-ID rows
    /// among boosted rows that match no text.
    pub id_ordered: bool,
    /// For each row-wise term with a stream attribute, the attribute's sorted value dictionary here.
    streams: Vec<Option<Arc<segment::TopValues>>>,
    /// For each row-wise term whose dictionary is short (at most `FILL_VALUES` entries, all of
    /// them in `streams`): each row's entry in it, so a few rows' values cost one read each. A
    /// code at or past the entry count means no entry holds the row. This is the table
    /// `segment::entry_codes` keeps in the decoded cache, which counts its bytes.
    codes: Vec<Option<Arc<segment::GroupCodes>>>,
    /// The key of the filters file that `codes` were inverted from: they never change under it.
    codes_source: String,
    /// For each row-wise term with `codes`, the bits of its value for each entry of the stream's
    /// dictionary, filled as rows need them (`EMPTY_SCORE` until then): a query asks for a few of
    /// the entries, again and again. A value is a pure function of its entry, so a racing fill
    /// stores the same bits. Empty for a term without `codes`.
    entry_scores: Vec<Vec<AtomicU64>>,
}

/// The bits of a quiet NaN no score is stored as: marks an `entry_scores` slot as not yet filled.
const EMPTY_SCORE: u64 = 0x7ff8_dead_beef_0000;

/// Each row-wise term's value for a set of rows, in the rows' order.
#[derive(Default)]
pub(crate) struct RowTerms {
    rows: Vec<u32>,
    terms: usize,
    values: Vec<f64>,
}
impl RowTerms {
    /// Term `j` of `row`, which must be one of the rows this was built for.
    fn get(&self, row: u32, j: usize) -> f64 {
        let at = self.rows.binary_search(&row).expect("row has terms");
        self.values[at * self.terms + j]
    }
    /// Every term of the `at`th row (empty when the plan has no row-wise terms).
    fn of(&self, at: usize) -> &[f64] {
        self.values
            .get(at * self.terms..(at + 1) * self.terms)
            .unwrap_or(&[])
    }
}

/// Open a segment for `Sum` list searches. `None` when a clause has no usable text index in this
/// segment, in which case the caller scores everything the old way.
pub(crate) async fn open(
    store: &Storage,
    state: &NamespaceState,
    q: &QueryRequest,
    index: usize,
    seg: &bf_wal::Segment,
    plan: &SumPlan<'_>,
) -> Result<Option<SegmentSum>, ApiError> {
    for clause in &plan.clauses {
        if !segment::seg_text_matches(seg, &state.schema, clause.attribute) {
            return Ok(None);
        }
    }
    let readers = futures::future::try_join_all(plan.clauses.iter().map(|clause| async move {
        match seg.files.get(&format!("fts:{}", clause.attribute)) {
            Some(file) => segment::text_index(store, file).await.map(Some),
            None => Ok(None),
        }
    }));
    let matches = futures::future::try_join_all(
        plan.bonuses
            .iter()
            .map(|b| segment::filter_live(store, seg, b.filter, &state.schema)),
    );
    let ordered = async {
        if plan.bonuses.is_empty() && !plan.decreasing && plan.dist.is_none() {
            Ok(false)
        } else {
            segment::ids(store, seg).await.map(|_| true)
        }
    };
    let streams = futures::future::try_join_all(plan.docs.iter().map(|d| async move {
        match &d.stream {
            // Only numeric attributes: their dictionary is nulls, then numbers in ascending order.
            Some(attribute)
                if matches!(
                    state
                        .schema
                        .get(attribute)
                        .and_then(|a| a.data_type.as_ref()),
                    Some(AttributeType::Scalar(
                        ScalarType::Int | ScalarType::Uint | ScalarType::Float
                    ))
                ) =>
            {
                segment::filter_top(store, seg, attribute).await
            }
            _ => Ok(None),
        }
    }));
    let (allowed, readers, matches, id_ordered, streams) = tokio::try_join!(
        snapshot::allowed(store, state, seg, q.filters.as_ref()),
        readers,
        matches,
        ordered,
        streams
    )?;
    // A term with no static bound is only usable with its stream.
    if plan
        .docs
        .iter()
        .zip(&streams)
        .any(|(d, s)| d.upper.is_none() && s.is_none())
    {
        return Ok(None);
    }
    let Some(readers) = readers.into_iter().collect::<Option<Vec<_>>>() else {
        return Ok(None);
    };
    let mut classes = vec![Class {
        rows: allowed,
        bonus: vec![],
    }];
    for (bonus, matching) in plan.bonuses.iter().zip(&matches) {
        let (yes, no) = (scaled(&bonus.weights, 1.0), scaled(&bonus.weights, 0.0));
        classes = classes
            .into_iter()
            .flat_map(|class| {
                let hit = &class.rows & &**matching;
                let miss = &class.rows - &**matching;
                let with = |rows: RoaringBitmap, v: f64| {
                    let mut bonus = class.bonus.clone();
                    bonus.push(v);
                    (!rows.is_empty()).then_some(Class { rows, bonus })
                };
                [with(hit, yes), with(miss, no)]
            })
            .flatten()
            .collect();
    }
    // A short dictionary gives each row's entry in one read. A long or cut one keeps the column
    // path, and then neither the table nor the score cache is ever read, so neither is built.
    let codes =
        futures::future::try_join_all(streams.iter().zip(&plan.docs).map(|(s, d)| async move {
            match (s, &d.stream) {
                (Some(s), Some(attribute)) if !s.truncated && s.values.len() <= FILL_VALUES => {
                    segment::entry_codes(
                        store,
                        seg,
                        &state.schema,
                        attribute,
                        seg.row_count as usize,
                    )
                    .await
                }
                _ => Ok(None),
            }
        }))
        .await?;
    let entry_scores = streams
        .iter()
        .zip(&codes)
        .map(|(s, c)| {
            let entries = match (s, c) {
                (Some(s), Some(_)) => s.values.len(),
                _ => 0,
            };
            (0..entries).map(|_| AtomicU64::new(EMPTY_SCORE)).collect()
        })
        .collect();
    Ok(Some(SegmentSum {
        store: store.clone(),
        index,
        classes,
        readers,
        id_ordered,
        streams,
        codes,
        codes_source: seg
            .files
            .get("filters")
            .map(|file| file.key.clone())
            .unwrap_or_default(),
        entry_scores,
    }))
}

/// A clause's exact scores by row: a list sorted by row for a short list, a dense array for a long
/// one (the last round holds every matching row, and sorting each one would cost more than
/// scoring it).
pub(crate) enum Scores {
    Sorted(Vec<(u32, f32)>),
    Dense(Vec<f32>),
}
/// Lists longer than this use a dense array.
const DENSE_AT: usize = 2048;
impl Scores {
    pub(crate) fn new(hits: Vec<bf_text::SearchHit>, rows: u32) -> Self {
        if hits.len() <= DENSE_AT {
            let mut sorted: Vec<(u32, f32)> = hits.into_iter().map(|h| (h.row, h.score)).collect();
            sorted.sort_unstable_by_key(|&(row, _)| row);
            return Scores::Sorted(sorted);
        }
        let mut dense = vec![0.0; rows as usize];
        for h in hits {
            dense[h.row as usize] = h.score;
        }
        Scores::Dense(dense)
    }
    /// The row's score, 0 when it is not in the list.
    pub(crate) fn get(&self, row: u32) -> f32 {
        match self {
            Scores::Sorted(s) => s
                .binary_search_by_key(&row, |&(r, _)| r)
                .map_or(0.0, |at| s[at].1),
            Scores::Dense(d) => d.get(row as usize).copied().unwrap_or(0.0),
        }
    }
}

/// One segment's union rows with exact totals, and the bound for rows outside every list.
pub(crate) struct Candidates {
    /// `(row, total)` for each row in some clause's list (and fill rows, see `candidates`).
    pub rows: Vec<(u32, f64)>,
    /// The largest total a row outside `rows` can reach.
    pub bound: f64,
    /// Every row with a positive score is in `rows`, or loses to `k` rows in it.
    pub exhaustive: bool,
    /// A row outside `rows` totals strictly less than this, so the `k`th total must reach it
    /// (`Dist` of text: rows that match a little total just under the zero-score rows).
    pub at_least: f64,
    /// For a plan with several streams: the bound for a row outside the lists if every stream
    /// listed `DEPTHS[i]` rows (`-inf` when that lists every row), for the caller to compare with the
    /// `k`th total. `None` when the plan has fewer streams or the segment cannot tell.
    pub depth_bounds: Option<[f64; DEPTHS.len()]>,
}

/// Stream depths (rows per stream and segment) at which a plan with several streams checks whether
/// any depth the ladder can reach would prove the answer. The last is twice `STREAM_LIST`.
pub(crate) const DEPTHS: [usize; 3] = [4096, STREAM_LIST, 2 * STREAM_LIST];

/// Most dictionary values a stream looks at while it lists rows.
const MAX_SCAN: usize = 1 << 16;

/// The rows a stream listed, and the term's value bounding every allowed row it did not list
/// (`None` when it listed them all).
struct Drawn {
    /// Each listed row with the term's value for it (read from the dictionary, not the column).
    rows: Vec<(u32, f64)>,
    cut: Option<f64>,
}
/// How a draw ended.
enum Draw {
    Done(Drawn),
    /// It looked at `MAX_SCAN` values without finding enough rows.
    TooLong,
    /// It ran past the kept top values, and the full dictionary is needed.
    NeedFull,
}

/// A stream term's value for a row whose attribute holds `value`: the full scorer's arithmetic on a
/// document of that one attribute (the term reads no other).
fn value_score(
    state: &NamespaceState,
    term: &DocTerm<'_>,
    value: &serde_json::Value,
) -> Result<f64, ApiError> {
    let attribute = term.stream.as_deref().expect("stream attribute");
    let doc = Document::from_iter([(attribute.to_string(), value.clone())]);
    crate::query::score(state, &doc, term.rank)
}

/// Dictionaries up to this many values are scanned to read the rows' term values without the column.
const FILL_VALUES: usize = 4096;

/// Lists up to `n` allowed rows from the largest attribute value down, a whole value at a time (the
/// last one may be split, lowest rows first, and then bounds the rest). `None` when it looked at
/// `MAX_SCAN` values without finding `n` rows (a selective filter over a large dictionary).
fn draw(
    state: &NamespaceState,
    term: &DocTerm<'_>,
    values: &[(serde_json::Value, RoaringBitmap)],
    truncated: bool,
    allowed: &RoaringBitmap,
    n: usize,
) -> Result<Draw, ApiError> {
    let at = |v: &serde_json::Value| value_score(state, term, v);
    // Nulls sort first and read as 0; numbers follow in ascending order.
    let lo = usize::from(values.first().is_some_and(|(v, _)| v.is_null()));
    let mut top = values.len();
    let mut null_pending = lo == 1;
    let mut rows: Vec<(u32, f64)> = vec![];
    let mut scanned = 0;
    loop {
        let next_number = (top > lo).then(|| values[top - 1].0.as_f64().unwrap_or(0.0));
        let entry = if null_pending && next_number.is_none_or(|x| x < 0.0) {
            null_pending = false;
            &values[0]
        } else if top > lo {
            top -= 1;
            &values[top]
        } else if truncated {
            return Ok(Draw::NeedFull);
        } else {
            return Ok(Draw::Done(Drawn { rows, cut: None }));
        };
        scanned += 1;
        if scanned > MAX_SCAN {
            return Ok(Draw::TooLong);
        }
        let (value, bitmap) = entry;
        let hits: Vec<u32> = if bitmap.len() <= 256 {
            bitmap.iter().filter(|r| allowed.contains(*r)).collect()
        } else {
            (bitmap & allowed).iter().collect()
        };
        if hits.is_empty() {
            continue;
        }
        let score = at(value)?;
        if rows.len() >= n {
            return Ok(Draw::Done(Drawn {
                rows,
                cut: Some(score),
            }));
        }
        let room = n - rows.len();
        if hits.len() > room {
            rows.extend(hits[..room].iter().map(|r| (*r, score)));
            return Ok(Draw::Done(Drawn {
                rows,
                cut: Some(score),
            }));
        }
        rows.extend(hits.into_iter().map(|r| (r, score)));
    }
}

/// A clause's exact scores for exactly `rows` (nothing for an empty set).
async fn masked_scores(
    clause: &Clause<'_>,
    reader: &Arc<bf_text::SegmentReader>,
    rows: &RoaringBitmap,
) -> Result<Vec<bf_text::SearchHit>, ApiError> {
    if rows.is_empty() {
        return Ok(vec![]);
    }
    reader
        .search_prefetched(
            &clause.query,
            clause.stats,
            &clause.cfg,
            rows.len() as usize,
            Some(rows),
        )
        .await
        .map_err(segment::index_error)
}

/// The state of one staged round of a two-clause `Sum` over several segments. The cheaper clause
/// (the one over the shorter fields) is listed first, against a floor every segment shares (the
/// `list`th best score of the namespace). The expensive clause is scored for those rows, which gives
/// exact totals for real rows, so their `k`th is a lower bound `L` for the `k`th total of the
/// whole query. A row that no list holds scores below the cheap clause's floor under that clause,
/// so the expensive clause need only list rows scoring at least the largest floor `c` with
/// `bound(cheap floor, c) < L`: any row below it, and outside the cheap list, totals under `L`.
/// The expensive clause is then searched with that floor in force from the start. What no list
/// holds is bounded as in any round, so the answer is accepted by the same test. A round that
/// fails to prove it takes the next step of the ladder, which starts higher than the unstaged one:
/// the first list is 1,024 rows (the ladder's 64 and 256 are skipped), so a failed round goes to
/// `MAX_LIST`, then to every matching row. A plan with a row-wise term hands a failed round to the
/// ladder from its start instead (see `sum_finish`). Past 64 rows wanted (`MAX_LIST / MIN_LIST`)
/// no round is staged.
pub(crate) struct SharedRound {
    cheap: usize,
    dear: usize,
    k: usize,
    /// One threshold per clause, indexed by clause.
    floors: Vec<bf_text::SearchThreshold>,
    /// Totals of rows with exact scores under both clauses: the tail's, then each segment's cheap
    /// list's.
    totals: std::sync::Mutex<Vec<f64>>,
    /// The expensive clause's starting floor, set once the totals are in.
    started: std::sync::Once,
    /// The lower bound `L` for the `k`th total that the floor was derived from, set with the floor.
    lower: std::sync::OnceLock<f64>,
    /// For each row-wise term, the largest value any segment's rows reach (each segment adds its own
    /// before the first barrier that follows the totals).
    doc_uppers: std::sync::Mutex<Vec<f64>>,
    /// One barrier per stage that precedes another: the segments that finished the stage.
    stages: [Rendezvous; 3],
    /// Each segment's results from the stage it last finished (see `StageState`).
    slots: Vec<std::sync::Mutex<StageState>>,
    /// The next unclaimed segment of each stage.
    queue: [std::sync::atomic::AtomicUsize; 4],
    /// Every share of the round's segments has started (the shares run on blocking threads, and a
    /// share queued behind a full pool would leave the started ones waiting at a barrier).
    starts: Rendezvous,
    /// The first error any segment of the round hit. Once set, every barrier opens with it, so no
    /// segment waits for one that is gone (it failed, panicked, or was cancelled).
    failure: std::sync::Mutex<Option<ApiError>>,
}

/// How long a staged round waits for all of its threads to start. A blocking thread starts within
/// microseconds unless the pool is full, and a pool stays full only while queries hold it, so a
/// round that has waited this long is shed (503) rather than held.
const START_GRACE: std::time::Duration = std::time::Duration::from_secs(10);

/// A hook for tests: while set, the first segment of every staged round to pass its first barrier
/// panics (the engine retries a failed search once, so a single panic would not fail a query).
#[cfg(feature = "test-hooks")]
pub static PANIC_IN_STAGED_ROUND: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A barrier for `parties` arrivals that a failing round can open early: the plain
/// `tokio::sync::Barrier` waits forever for a party that panicked or never started.
pub(crate) struct Rendezvous {
    parties: usize,
    arrived: std::sync::atomic::AtomicUsize,
    notify: tokio::sync::Notify,
}

impl Rendezvous {
    pub(crate) fn new(parties: usize) -> Self {
        Self {
            parties,
            arrived: std::sync::atomic::AtomicUsize::new(0),
            notify: tokio::sync::Notify::new(),
        }
    }

    /// Count one arrival and wake the waiters when it is the last.
    pub(crate) fn arrive(&self) -> usize {
        use std::sync::atomic::Ordering::AcqRel;
        let before = self.arrived.fetch_add(1, AcqRel);
        if before + 1 >= self.parties {
            self.notify.notify_waiters();
        }
        before
    }

    /// Wake every waiter (to look at the failure again).
    fn wake(&self) {
        self.notify.notify_waiters();
    }

    /// Wait until every party has arrived, or until `failed` returns an error.
    pub(crate) async fn wait_full(
        &self,
        failed: impl Fn() -> Option<ApiError>,
    ) -> Result<(), ApiError> {
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            // Registered before the checks, so a wake between them and the await is not lost.
            notified.as_mut().enable();
            if let Some(e) = failed() {
                return Err(e);
            }
            if self.arrived.load(std::sync::atomic::Ordering::Acquire) >= self.parties {
                return Ok(());
            }
            notified.await;
        }
    }
}

/// What the cheap clause's search left a segment with at the end of stage 1.
struct StageOne {
    uppers: Vec<f64>,
    bounds_a: Option<Vec<f64>>,
    listed: Vec<bf_text::SearchHit>,
}

/// A segment after stage 2: the cheap list's rows with their exact totals.
struct StageTwo {
    uppers: Vec<f64>,
    bounds_a: Option<Vec<f64>>,
    cut_a: f32,
    rows_a: RoaringBitmap,
    totals_a: Vec<(u32, f64)>,
}

/// A segment after stage 3: the expensive clause's list, before the final floor cuts it.
struct StageThree {
    uppers: Vec<f64>,
    cut_a: f32,
    rows_a: RoaringBitmap,
    totals_a: Vec<(u32, f64)>,
    /// Stage 3 gated the expensive clause's windows (so the lists were cut).
    caps_set: bool,
    listed: Vec<bf_text::SearchHit>,
}

/// A segment's place in a staged round: what it carries from one stage to the next.
enum StageState {
    Empty,
    One(StageOne),
    Two(StageTwo),
    Three(StageThree),
    Done(Candidates),
}

/// Fails its round when dropped before `finish`: a segment's future that panics or is cancelled
/// unwinds through this, which opens every barrier the other segments wait at.
struct RoundGuard<'a> {
    round: &'a SharedRound,
    finished: bool,
}

impl Drop for RoundGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.round
                .fail(ApiError::new(500, "a staged text round was interrupted"));
        }
    }
}

impl SharedRound {
    /// A round over `segments` segments driven by `shares` threads with lists of `list` rows, for a query that needs `k`
    /// rows; `tail` holds the totals of rows scored outside the segments.
    pub(crate) fn new(
        plan: &SumPlan<'_>,
        segments: usize,
        shares: usize,
        list: usize,
        k: usize,
        tail: Vec<f64>,
    ) -> Self {
        debug_assert_eq!(plan.clauses.len(), 2);
        let cheap = usize::from(
            plan.clauses[1].stats.average_doc_length < plan.clauses[0].stats.average_doc_length,
        );
        Self {
            cheap,
            dear: 1 - cheap,
            k,
            // The expensive clause's list is as long as lists get: its floor is set by the lower
            // bound, and a list shorter than the rows above that floor would raise the floor past it.
            floors: (0..2)
                .map(|i| bf_text::SearchThreshold::merged(if i == cheap { list } else { MAX_LIST }))
                .collect(),
            totals: std::sync::Mutex::new(tail),
            started: std::sync::Once::new(),
            lower: std::sync::OnceLock::new(),
            doc_uppers: std::sync::Mutex::new(vec![f64::NEG_INFINITY; plan.docs.len()]),
            stages: std::array::from_fn(|_| Rendezvous::new(segments)),
            slots: (0..segments)
                .map(|_| std::sync::Mutex::new(StageState::Empty))
                .collect(),
            queue: std::array::from_fn(|_| std::sync::atomic::AtomicUsize::new(0)),
            starts: Rendezvous::new(shares),
            failure: std::sync::Mutex::new(None),
        }
    }

    /// Fail the round with `error` (the first one stays) and open every barrier.
    pub(crate) fn fail(&self, error: ApiError) {
        self.failure
            .lock()
            .expect("failure lock")
            .get_or_insert(error);
        for stage in &self.stages {
            stage.wake();
        }
    }

    /// The error that failed the round, if one did.
    pub(crate) fn failed(&self) -> Option<ApiError> {
        self.failure.lock().expect("failure lock").clone()
    }

    /// A share of the round's segments has started.
    pub(crate) fn share_started(&self) {
        self.starts.arrive();
    }

    /// Wait for every share to start, and fail the round when one has not within `START_GRACE`
    /// (a share is queued behind a full blocking pool, and waiting would hold the others and the
    /// query's permit for as long as the pool stays full).
    pub(crate) async fn watch_starts(&self) {
        let started = self.starts.wait_full(|| self.failed());
        if tokio::time::timeout(START_GRACE, started).await.is_err() {
            let mut e = ApiError::new(
                503,
                "server is busy: no thread free for a staged text round",
            );
            e.retry_after_ms = Some(START_GRACE.as_millis() as u64);
            self.fail(e);
        }
    }

    /// The next unclaimed segment of `stage`, in segment order.
    fn claim(&self, stage: usize) -> Option<usize> {
        let at = self.queue[stage].fetch_add(1, Ordering::Relaxed);
        (at < self.slots.len()).then_some(at)
    }

    /// Run this worker's part of the round: for each stage, claim segments from the queue until
    /// none is left, then wait until every segment has finished the stage (the barrier). Several
    /// workers call this with the same round and plan, and no segment is run twice. A worker
    /// keeps at most `window` segments of a stage in flight, which only matters when a stage
    /// waits on I/O (a cold store costs one round trip per stage, not one per segment); a warm
    /// stage finishes on its first poll, so the worker claims segments one at a time and a worker
    /// that starts late still finds work. A worker that fails, panics, or is cancelled fails the
    /// round, which opens every barrier, so the others return an error instead of waiting.
    pub(crate) async fn work(
        &self,
        segments: &[SegmentSum],
        state: &NamespaceState,
        plan: &SumPlan<'_>,
        window: usize,
    ) -> Result<(), ApiError> {
        let mut guard = RoundGuard {
            round: self,
            finished: false,
        };
        let result = self.work_stages(segments, state, plan, window.max(1)).await;
        if let Err(e) = &result {
            self.fail(e.clone());
        }
        guard.finished = true;
        result
    }

    async fn work_stages(
        &self,
        segments: &[SegmentSum],
        state: &NamespaceState,
        plan: &SumPlan<'_>,
        window: usize,
    ) -> Result<(), ApiError> {
        use futures::StreamExt;
        for stage in 0..4 {
            let mut running = futures::stream::FuturesUnordered::new();
            loop {
                if let Some(e) = self.failed() {
                    return Err(e);
                }
                if running.len() < window
                    && let Some(at) = self.claim(stage)
                {
                    running.push(async move {
                        segments[at]
                            .shared_stage(stage, at, state, plan, self)
                            .await?;
                        if let Some(barrier) = self.stages.get(stage) {
                            barrier.arrive();
                        }
                        Ok::<(), ApiError>(())
                    });
                    // A stage with nothing to wait for is done after one poll: look before claiming
                    // the next segment, so the segments left stay with the workers still starting.
                    if let std::task::Poll::Ready(Some(done)) = futures::poll!(running.next()) {
                        done?;
                    }
                    continue;
                }
                match running.next().await {
                    Some(done) => done?,
                    None => break,
                }
            }
            if let Some(barrier) = self.stages.get(stage) {
                barrier.wait_full(|| self.failed()).await?;
            }
        }
        Ok(())
    }

    /// Each segment's candidates, once every worker has returned `Ok`.
    pub(crate) fn results(&self) -> Result<Vec<Candidates>, ApiError> {
        self.slots
            .iter()
            .map(|slot| {
                match std::mem::replace(&mut *slot.lock().expect("slot lock"), StageState::Empty) {
                    StageState::Done(candidates) => Ok(candidates),
                    _ => Err(self.failed().unwrap_or_else(|| {
                        ApiError::new(500, "a staged text round did not finish")
                    })),
                }
            })
            .collect()
    }

    /// Start the expensive clause's floor, once, from the totals of every cheap list.
    fn dear_floor(&self, plan: &SumPlan<'_>, cheap_cut: f32) {
        self.started.call_once(|| {
            let mut totals = self.totals.lock().expect("totals lock").clone();
            let Some(lower) = kth_total(&mut totals, self.k) else {
                return;
            };
            let uppers = self.doc_uppers.lock().expect("uppers lock").clone();
            let bound = |c: f32| {
                let mut cutoffs = [0f32; 2];
                (cutoffs[self.cheap], cutoffs[self.dear]) = (cheap_cut, c);
                plan.bound(&cutoffs, &[], &uppers)
            };
            if bound(0.0) >= lower {
                return;
            }
            // The largest f32 floor whose bound stays below the lower bound (the bound never falls
            // as the floor rises).
            let (mut ok, mut over) = (0f32, 1f32);
            // No floor needs to pass the top of `MIDPOINT_RANGE`: BM25 scores sit far below it.
            while bound(over) < lower && f64::from(over) < *MIDPOINT_RANGE.end() {
                (ok, over) = (over, over * 2.0);
            }
            // Halving `[ok, 2 ok]` reaches adjacent `f32`s in `MANTISSA_DIGITS` steps (the loop ends
            // sooner when it does); `[0, 1]` is then pinned to 2^-24, below any floor that prunes.
            // `ok` always has a bound under `lower`, so stopping anywhere stays exact.
            for _ in 0..f32::MANTISSA_DIGITS {
                let mid = ok + (over - ok) / 2.0;
                if mid <= ok || mid >= over {
                    break;
                }
                if bound(mid) < lower {
                    ok = mid;
                } else {
                    over = mid;
                }
            }
            let _ = self.lower.set(lower);
            self.floors[self.dear].raise(ok);
        });
    }
}

impl SegmentSum {
    /// Each clause's best `n` rows per class (and, when `streams` is set, each streamed term's best
    /// `n` rows), then the union scored exactly under every clause.
    /// A class whose bonus is positive also gets `k` fill rows when every list ended short: rows
    /// that match no text still total the bonus, and the lowest IDs among them are the ones that
    /// can win. `None` when that needs an ID order this segment cannot prove.
    pub(crate) async fn candidates(
        &self,
        state: &NamespaceState,
        plan: &SumPlan<'_>,
        n: usize,
        k: usize,
        streams: bool,
    ) -> Result<Option<Candidates>, ApiError> {
        let mut out = Candidates {
            rows: vec![],
            bound: 0.0,
            exhaustive: true,
            at_least: 0.0,
            depth_bounds: Some([f64::NEG_INFINITY; DEPTHS.len()]),
        };
        for class in &self.classes {
            let c = if plan.decreasing {
                self.least_matching(plan, class, k).await?
            } else if plan.dist.is_some() {
                self.dist_candidates(plan, class, n, k).await?
            } else {
                self.class_candidates(state, plan, class, n, k, streams)
                    .await?
            };
            let Some(c) = c else {
                return Ok(None);
            };
            out.rows.extend(c.rows);
            out.bound = out.bound.max(c.bound);
            out.exhaustive &= c.exhaustive;
            out.at_least = out.at_least.max(c.at_least);
            out.depth_bounds = match (out.depth_bounds, c.depth_bounds) {
                (Some(a), Some(b)) => Some(std::array::from_fn(|i| a[i].max(b[i]))),
                _ => None,
            };
        }
        Ok(Some(out))
    }

    async fn class_candidates(
        &self,
        state: &NamespaceState,
        plan: &SumPlan<'_>,
        class: &Class,
        n: usize,
        k: usize,
        streams: bool,
    ) -> Result<Option<Candidates>, ApiError> {
        let clauses = &plan.clauses;
        let all_matches = n == ALL_MATCHES;
        // Streams may run deeper than the text lists (see `STREAM_LIST`).
        let stream_n = n;
        // One more than the rows there are, so no list is ever full and none needs a bound.
        let n = if n == ALL_MATCHES {
            class.rows.len() as usize + 1
        } else {
            n.min(MAX_LIST)
        };
        let mut union = RoaringBitmap::new();
        let mut cutoffs = Vec::with_capacity(clauses.len());
        let mut lists = Vec::with_capacity(clauses.len());
        for (clause, reader) in clauses.iter().zip(&self.readers) {
            let hits = reader
                .search_prefetched(
                    &clause.query,
                    clause.stats,
                    &clause.cfg,
                    n,
                    Some(&class.rows),
                )
                .await
                .map_err(segment::index_error)?;
            let full = hits.len() >= n;
            cutoffs.push(if full { hits[n - 1].score } else { 0.0 });
            if hits.len() > DENSE_AT {
                let mut rows: Vec<u32> = hits.iter().map(|h| h.row).collect();
                rows.sort_unstable();
                union |= RoaringBitmap::from_sorted_iter(rows).expect("sorted rows");
            } else {
                for hit in &hits {
                    union.insert(hit.row);
                }
            }
            lists.push((full, hits));
        }
        // Row-wise terms with a stream list their own best `n` rows, and bound the rest by the
        // term at the last value listed.
        let mut doc_bounds: Vec<f64> = plan
            .docs
            .iter()
            .map(|d| d.upper.unwrap_or(f64::INFINITY))
            .collect();
        let mut covered = false;
        let mut known: Vec<HashMap<u32, f64>> = vec![HashMap::new(); plan.docs.len()];
        for (j, doc) in plan.docs.iter().enumerate() {
            let Some(values) = &self.streams[j] else {
                continue;
            };
            // A term with a static bound streams only after a round without it failed to decide:
            // most queries are decided by the lists alone, and the stream rows add work.
            if !streams && doc.upper.is_some() {
                continue;
            }
            let drawn = if all_matches {
                None
            } else {
                match draw(
                    state,
                    doc,
                    &values.values,
                    values.truncated,
                    &class.rows,
                    stream_n,
                )? {
                    Draw::Done(d) => Some(d),
                    Draw::TooLong => None,
                    // The allowed rows hold none of the largest values (a selective filter):
                    // a stream would have to decode the whole dictionary, which costs more
                    // than the rows it could save.
                    Draw::NeedFull => None,
                }
            };
            let Some(drawn) = drawn else {
                // No usable stream: the static bound must do, and a bare attribute has none.
                if doc.upper.is_none() {
                    return Ok(None);
                }
                continue;
            };
            match drawn.cut {
                Some(cut) => doc_bounds[j] = doc_bounds[j].min(cut),
                None => covered = true,
            }
            union.extend(drawn.rows.iter().map(|(row, _)| *row));
            known[j].extend(drawn.rows);
        }
        // A short dictionary also gives the value of every other row in the union (the rows another
        // term listed), so those rows need no column read either.
        for (j, (codes, known)) in self.codes.iter().zip(known.iter_mut()).enumerate() {
            let Some(codes) = codes else {
                continue;
            };
            if known.len() == union.len() as usize {
                continue;
            }
            for row in &union {
                if known.contains_key(&row) {
                    continue;
                }
                if let Some(&code) = codes.codes.get(row as usize)
                    && let Some(score) = self.entry_score(state, plan, j, usize::from(code))?
                {
                    known.insert(row, score);
                }
            }
        }
        // A stream that listed every allowed row leaves nothing outside the union.
        let bound = if covered {
            f64::NEG_INFINITY
        } else {
            plan.bound(&cutoffs, &class.bonus, &doc_bounds)
        };
        // Row-wise terms give rows that match no text a total of their own (not one shared value),
        // so only the bound can prove that nothing outside the lists wins.
        let exhaustive = plan.docs.is_empty() && lists.iter().all(|(full, _)| !full);
        let mut exact: Vec<Scores> = Vec::with_capacity(clauses.len());
        for ((clause, reader), (full, hits)) in clauses.iter().zip(&self.readers).zip(lists) {
            if !full {
                exact.push(Scores::new(hits, reader.num_docs()));
                continue;
            }
            let all = reader
                .search_prefetched(
                    &clause.query,
                    clause.stats,
                    &clause.cfg,
                    union.len() as usize,
                    Some(&union),
                )
                .await
                .map_err(segment::index_error)?;
            exact.push(Scores::new(all, reader.num_docs()));
        }
        let docs = self
            .row_terms(state, plan, &union, &mut |j, row| {
                Ok(known[j].get(&row).copied())
            })
            .await?;
        let mut rows: Vec<(u32, f64)> = union
            .iter()
            .map(|row| {
                let t = plan.total(&|i| f64::from(exact[i].get(row)), &class.bonus, &|j| {
                    docs.get(row, j)
                });
                (row, t)
            })
            .collect();
        if exhaustive {
            // Rows outside the union match no text at all and total the bare bonus.
            let bare = plan.total(&|_| 0.0, &class.bonus, &|_| 0.0);
            if bare > 0.0 {
                if !self.id_ordered {
                    return Ok(None);
                }
                rows.extend(
                    class
                        .rows
                        .iter()
                        .filter(|row| !union.contains(*row))
                        .take(k)
                        .map(|row| (row, bare)),
                );
            }
        }
        let depth_bounds = (!all_matches)
            .then(|| self.depth_bounds(state, plan, class, &cutoffs, &doc_bounds))
            .flatten();
        Ok(Some(Candidates {
            rows,
            bound,
            exhaustive,
            at_least: 0.0,
            depth_bounds,
        }))
    }

    /// The bound for a row outside the lists at each of `DEPTHS`, assuming every stream lists that
    /// many of the class's rows (an estimate: the dictionary counts every row, so a filter scales
    /// the depth by the share of rows it leaves). `None` for a plan with fewer than two streams.
    fn depth_bounds(
        &self,
        state: &NamespaceState,
        plan: &SumPlan<'_>,
        class: &Class,
        cutoffs: &[f32],
        doc_bounds: &[f64],
    ) -> Option<[f64; DEPTHS.len()]> {
        if plan.docs.iter().filter(|d| d.stream.is_some()).count() < 2 {
            return None;
        }
        let total = self.readers.first()?.num_docs() as f64;
        let share = (class.rows.len() as f64 / total.max(1.0)).max(1e-9);
        let mut cuts = vec![doc_bounds.to_vec(); DEPTHS.len()];
        for (j, doc) in plan.docs.iter().enumerate() {
            let Some(values) = &self.streams[j] else {
                continue;
            };
            let mut next = 0;
            let mut seen = 0f64;
            for (value, bitmap) in values.values.iter().rev() {
                seen += bitmap.len() as f64 * share;
                while next < DEPTHS.len() && seen >= DEPTHS[next] as f64 {
                    cuts[next][j] = cuts[next][j].min(value_score(state, doc, value).ok()?);
                    next += 1;
                }
                if next == DEPTHS.len() {
                    break;
                }
            }
            // Past the dictionary's end: every row is listed, unless smaller values were dropped.
            for cut in &mut cuts[next..] {
                cut[j] = if values.truncated {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                };
            }
        }
        Some(std::array::from_fn(|i| {
            plan.bound(cutoffs, &class.bonus, &cuts[i])
        }))
    }

    /// `Dist(BM25, t)`: a row's total is `|score - t|`, which is largest at the best scores or at
    /// no score at all. Takes the best `n` rows, and (when `t` is not 0) the `k` lowest-ID rows that
    /// match no text, which all total `|t|`. A row outside both has a score in `(0, c]`, where `c` is
    /// the list's last score, so it totals at most `|c - t|`, and strictly less than `|t|` when that
    /// is the larger; the caller accepts when the `k`th total beats the first and reaches the second.
    async fn dist_candidates(
        &self,
        plan: &SumPlan<'_>,
        class: &Class,
        n: usize,
        k: usize,
    ) -> Result<Option<Candidates>, ApiError> {
        let t = plan.dist.expect("dist plan");
        let (clause, reader) = (&plan.clauses[0], &self.readers[0]);
        let n = if n == ALL_MATCHES {
            class.rows.len() as usize + 1
        } else {
            n
        };
        let hits = reader
            .search_prefetched(
                &clause.query,
                clause.stats,
                &clause.cfg,
                n,
                Some(&class.rows),
            )
            .await
            .map_err(segment::index_error)?;
        let full = hits.len() >= n;
        let cutoff = if full { hits[n - 1].score } else { 0.0 };
        let mut rows: Vec<(u32, f64)> = hits
            .iter()
            .map(|h| (h.row, (f64::from(h.score) - t).abs()))
            .collect();
        if t != 0.0 {
            if !self.id_ordered {
                return Ok(None);
            }
            // The `k` lowest-ID allowed rows that score 0: score a window of the lowest rows and
            // grow it until `k` of them match nothing (or it holds every allowed row).
            let mut w = (k * 4).max(MIN_LIST);
            loop {
                let window: RoaringBitmap = class.rows.iter().take(w).collect();
                let scored = reader
                    .search_prefetched(
                        &clause.query,
                        clause.stats,
                        &clause.cfg,
                        window.len() as usize,
                        Some(&window),
                    )
                    .await
                    .map_err(segment::index_error)?;
                let matched: RoaringBitmap = scored.iter().map(|h| h.row).collect();
                let zeros: Vec<u32> = (&window - &matched).iter().take(k).collect();
                if zeros.len() >= k || window.len() == class.rows.len() {
                    rows.extend(zeros.into_iter().map(|row| (row, t.abs())));
                    break;
                }
                w *= 4;
                if w > MAX_WINDOW {
                    return Ok(None);
                }
            }
        }
        Ok(Some(Candidates {
            rows,
            bound: (f64::from(cutoff) - t).abs(),
            exhaustive: !full,
            at_least: if full { t.abs() } else { 0.0 },
            depth_bounds: None,
        }))
    }

    /// A `Decay` of text: every row that matches no text totals the same maximum, so the answer is
    /// the first `k` rows (in ID order) among those, plus any matching row that ties or beats
    /// them. Scores the first `w` allowed rows exactly, growing `w` until `k` of them match no
    /// text (or they are all the allowed rows), and keeps the best `k`. Rows past the window
    /// total no more than the unmatched ones in it, which have lower IDs. `None` when row order
    /// is not ID order here, or the window would grow past `MAX_WINDOW`.
    async fn least_matching(
        &self,
        plan: &SumPlan<'_>,
        class: &Class,
        k: usize,
    ) -> Result<Option<Candidates>, ApiError> {
        if !self.id_ordered {
            return Ok(None);
        }
        let allowed = &class.rows;
        let mut w = (k * 4).max(MIN_LIST);
        loop {
            let window: RoaringBitmap = allowed.iter().take(w).collect();
            let all = window.len() == allowed.len();
            let mut exact: Vec<HashMap<u32, f32>> = Vec::with_capacity(plan.clauses.len());
            for (clause, reader) in plan.clauses.iter().zip(&self.readers) {
                let hits = reader
                    .search_prefetched(
                        &clause.query,
                        clause.stats,
                        &clause.cfg,
                        window.len() as usize,
                        Some(&window),
                    )
                    .await
                    .map_err(segment::index_error)?;
                exact.push(hits.into_iter().map(|h| (h.row, h.score)).collect());
            }
            let mut rows: Vec<(u32, f64)> = window
                .iter()
                .map(|row| {
                    let t = plan.total(
                        &|i| f64::from(exact[i].get(&row).copied().unwrap_or(0.0)),
                        &class.bonus,
                        &|_| 0.0,
                    );
                    (row, t)
                })
                .collect();
            let unmatched = window
                .iter()
                .filter(|row| exact.iter().all(|e| !e.contains_key(row)))
                .count();
            if all || unmatched >= k {
                rows.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                rows.truncate(k);
                return Ok(Some(Candidates {
                    rows,
                    bound: 0.0,
                    exhaustive: true,
                    at_least: 0.0,
                    depth_bounds: None,
                }));
            }
            w *= 4;
            if w > MAX_WINDOW {
                return Ok(None);
            }
        }
    }

    /// Each row's row-wise terms, evaluated exactly as the full scorer would on the row's document.
    /// `known(j, row)` is the value of term `j` for a row whose attribute a dictionary holds (a term
    /// reads one attribute), so a row whose every term is known needs no column read.
    async fn row_terms(
        &self,
        state: &NamespaceState,
        plan: &SumPlan<'_>,
        rows: &RoaringBitmap,
        known: &mut (dyn FnMut(usize, u32) -> Result<Option<f64>, ApiError> + Send),
    ) -> Result<RowTerms, ApiError> {
        let terms = plan.docs.len();
        if terms == 0 || rows.is_empty() {
            return Ok(RowTerms::default());
        }
        let mut out = RowTerms {
            rows: Vec::with_capacity(rows.len() as usize),
            terms,
            values: Vec::with_capacity(rows.len() as usize * terms),
        };
        // Only the terms some row still lacks need their columns, and only for the rows that lack one.
        let mut unknown = vec![false; terms];
        // Which values `known` did not give, in the layout of `out.values`.
        let mut lacking = vec![false; rows.len() as usize * terms];
        let mut unread = RoaringBitmap::new();
        for row in rows {
            out.rows.push(row);
            for (j, lacks) in unknown.iter_mut().enumerate() {
                let value = known(j, row)?;
                if value.is_none() {
                    *lacks = true;
                    unread.insert(row);
                    lacking[out.values.len()] = true;
                }
                out.values.push(value.unwrap_or(0.0));
            }
        }
        if unread.is_empty() {
            return Ok(out);
        }
        let columns: std::collections::BTreeSet<String> = plan
            .docs
            .iter()
            .zip(&unknown)
            .filter(|(_, u)| **u)
            .flat_map(|(d, _)| d.columns.iter().cloned())
            .collect();
        let docs = segment::projected_rows(
            &self.store,
            &state.segments[self.index],
            &unread,
            Some(&columns),
        )
        .await?;
        for (at, row) in out.rows.iter().enumerate() {
            if !unread.contains(*row) {
                continue;
            }
            for (j, d) in plan.docs.iter().enumerate() {
                if lacking[at * terms + j] {
                    let doc = docs.get(row).ok_or_else(segment::corrupt)?;
                    out.values[at * terms + j] = crate::query::score(state, doc, d.rank)?;
                }
            }
        }
        Ok(out)
    }

    /// One stage of this segment's part of a staged round (see `SharedRound`). A worker claims
    /// the segments of a stage from a queue, so the stage's cost spreads over whichever threads
    /// are running, and the segment's results wait in its slot (`at`) for whichever worker claims
    /// its next stage. A segment that fails, panics, or is cancelled fails the round, which opens
    /// every barrier, so the others return an error instead of waiting.
    async fn shared_stage(
        &self,
        stage: usize,
        at: usize,
        state: &NamespaceState,
        plan: &SumPlan<'_>,
        round: &SharedRound,
    ) -> Result<(), ApiError> {
        #[cfg(feature = "test-hooks")]
        if stage == 1 && at == 0 && PANIC_IN_STAGED_ROUND.load(std::sync::atomic::Ordering::SeqCst)
        {
            panic!("test hook: a segment panicked in a staged round");
        }
        let held = std::mem::replace(
            &mut *round.slots[at].lock().expect("slot lock"),
            StageState::Empty,
        );
        let next = match (stage, held) {
            (0, StageState::Empty) => StageState::One(self.stage_one(state, plan, round).await?),
            (1, StageState::One(s)) => {
                StageState::Two(self.stage_two(state, plan, round, s).await?)
            }
            (2, StageState::Two(s)) => {
                StageState::Three(self.stage_three(state, plan, round, s).await?)
            }
            (3, StageState::Three(s)) => {
                StageState::Done(self.stage_four(state, plan, round, s).await?)
            }
            _ => unreachable!("a staged round runs each segment's stages in order"),
        };
        *round.slots[at].lock().expect("slot lock") = next;
        Ok(())
    }

    /// Stage 1: the cheap clause's rows above its namespace-wide floor.
    async fn stage_one(
        &self,
        state: &NamespaceState,
        plan: &SumPlan<'_>,
        round: &SharedRound,
    ) -> Result<StageOne, ApiError> {
        // Every row of this segment has each row-wise term at most this (see `doc_uppers`).
        let uppers = self.doc_uppers(state, plan)?;
        let a = round.cheap;
        let clause_a = &plan.clauses[a];
        let (listed, bounds_a) = self.readers[a]
            .search_prefetched_shared_bounds(
                &clause_a.query,
                clause_a.stats,
                &clause_a.cfg,
                Some(&self.classes[0].rows),
                &round.floors[a],
            )
            .await
            .map_err(segment::index_error)?;
        Ok(StageOne {
            uppers,
            bounds_a,
            listed,
        })
    }

    /// Stage 2: the expensive clause's exact score for the cheap list's rows, so their totals are
    /// known (each is a real row, so the `k`th of them is a lower bound for the `k`th total).
    async fn stage_two(
        &self,
        state: &NamespaceState,
        plan: &SumPlan<'_>,
        round: &SharedRound,
        one: StageOne,
    ) -> Result<StageTwo, ApiError> {
        let (a, b) = (round.cheap, round.dear);
        let (reader_a, reader_b) = (&self.readers[a], &self.readers[b]);
        let StageOne {
            uppers,
            bounds_a,
            listed,
        } = one;
        let mut hits_a = listed;
        let cut_a = round.floors[a].floor();
        hits_a.retain(|h| h.score >= cut_a);
        let rows_a: RoaringBitmap = hits_a.iter().map(|h| h.row).collect();
        let scored = masked_scores(&plan.clauses[b], reader_b, &rows_a).await?;
        let (sa, sb_a) = (
            Scores::new(hits_a, reader_a.num_docs()),
            Scores::new(scored, reader_b.num_docs()),
        );
        let docs_a = self.doc_values(state, plan, &rows_a).await?;
        let totals_a: Vec<(u32, f64)> = rows_a
            .iter()
            .enumerate()
            .map(|(at, row)| {
                let terms = docs_a.of(at);
                let total = plan.total(
                    &|i| f64::from(if i == a { sa.get(row) } else { sb_a.get(row) }),
                    &[],
                    &|j| terms[j],
                );
                (row, total)
            })
            .collect();
        round
            .totals
            .lock()
            .expect("totals lock")
            .extend(totals_a.iter().map(|(_, t)| *t));
        {
            let mut all = round.doc_uppers.lock().expect("uppers lock");
            for (all, own) in all.iter_mut().zip(&uppers) {
                *all = all.max(*own);
            }
        }
        Ok(StageTwo {
            uppers,
            bounds_a,
            cut_a,
            rows_a,
            totals_a,
        })
    }

    /// Stage 3: the expensive clause above the floor the lower bound allows.
    async fn stage_three(
        &self,
        state: &NamespaceState,
        plan: &SumPlan<'_>,
        round: &SharedRound,
        two: StageTwo,
    ) -> Result<StageThree, ApiError> {
        let (a, b) = (round.cheap, round.dear);
        let (clause_b, reader_b) = (&plan.clauses[b], &self.readers[b]);
        let class = &self.classes[0];
        let StageTwo {
            uppers,
            bounds_a,
            cut_a,
            rows_a,
            totals_a,
        } = two;
        round.dear_floor(plan, cut_a);
        // A row the cheap list does not hold scores at most `cut_a` there, and at most its
        // window's bound; a window of the expensive clause in which even those caps cannot total
        // the lower bound `L` holds no row that can reach the top `k`, so it is skipped.
        let caps: Option<Vec<f64>> = round.lower.get().and_then(|_| {
            bounds_a.map(|bounds| {
                bounds
                    .into_iter()
                    .map(|bound| bound.min(f64::from(cut_a)))
                    .collect()
            })
        });
        let lower = round.lower.get().copied().unwrap_or(0.0);
        let boost = match (&caps, plan.docs.as_slice(), self.codes.as_slice()) {
            (Some(_), [doc], [Some(codes)]) => {
                let dictionary = &self.streams[0].as_ref().expect("coded dictionary").values;
                let layout = reader_b.boost_layout(
                    &self.codes_source,
                    doc.stream.as_deref().expect("staged boost attribute"),
                    &codes.codes,
                    || {
                        dictionary
                            .iter()
                            .map(|(value, _)| value.as_f64().unwrap_or(0.0))
                            .chain(std::iter::once(0.0))
                            .collect()
                    },
                );
                if let Some(layout) = layout {
                    let mut scores = vec![0.0; dictionary.len() + 1];
                    for &code in layout.ceiling_codes() {
                        let i = usize::from(code);
                        scores[i] = match self.entry_score(state, plan, 0, i)? {
                            Some(score) => score,
                            None => value_score(state, doc, &Value::Null)?,
                        };
                    }
                    Some((layout, scores))
                } else {
                    None
                }
            }
            _ => None,
        };
        let listed = match (&caps, &boost) {
            (Some(caps), Some((layout, scores))) => {
                let keeps = |cap, bound, code| {
                    let upper = scores[usize::from(code)];
                    plan.total(&|i| if i == a { cap } else { bound }, &[], &|_| upper) >= lower
                };
                reader_b
                    .search_prefetched_boost_gated(
                        &clause_b.query,
                        clause_b.stats,
                        &clause_b.cfg,
                        Some(&class.rows),
                        &round.floors[b],
                        &bf_text::BoostWindowGate {
                            caps,
                            layout,
                            keeps: &keeps,
                        },
                    )
                    .await
            }
            (Some(caps), None) => {
                let keeps = |cap, bound| {
                    plan.total(&|i| if i == a { cap } else { bound }, &[], &|j| uppers[j]) >= lower
                };
                reader_b
                    .search_prefetched_gated(
                        &clause_b.query,
                        clause_b.stats,
                        &clause_b.cfg,
                        Some(&class.rows),
                        &round.floors[b],
                        &bf_text::WindowGate {
                            caps,
                            keeps: &keeps,
                        },
                    )
                    .await
            }
            (None, _) => {
                reader_b
                    .search_prefetched_shared(
                        &clause_b.query,
                        clause_b.stats,
                        &clause_b.cfg,
                        Some(&class.rows),
                        &round.floors[b],
                    )
                    .await
            }
        }
        .map_err(segment::index_error)?;

        Ok(StageThree {
            uppers,
            cut_a,
            rows_a,
            totals_a,
            caps_set: caps.is_some(),
            listed,
        })
    }

    /// Stage 4: the cheap clause's exact score for the expensive clause's other rows.
    async fn stage_four(
        &self,
        state: &NamespaceState,
        plan: &SumPlan<'_>,
        round: &SharedRound,
        three: StageThree,
    ) -> Result<Candidates, ApiError> {
        let (a, b) = (round.cheap, round.dear);
        let (clause_a, reader_a, reader_b) = (&plan.clauses[a], &self.readers[a], &self.readers[b]);
        let StageThree {
            uppers,
            cut_a,
            rows_a,
            totals_a,
            caps_set,
            listed,
        } = three;
        let total = |sa: &Scores, sb: &Scores, terms: &[f64], row: u32| {
            plan.total(
                &|i| f64::from(if i == a { sa.get(row) } else { sb.get(row) }),
                &[],
                &|j| terms[j],
            )
        };
        let mut hits_b = listed;
        let cut_b = round.floors[b].floor();
        hits_b.retain(|h| h.score >= cut_b);
        // Stage 4: the cheap clause's exact score for the expensive clause's other rows.
        let rows_b: RoaringBitmap = hits_b.iter().map(|h| h.row).collect();
        let mut only_b = &rows_b - &rows_a;
        let sb = Scores::new(hits_b, reader_b.num_docs());
        // A row with row-wise terms needs its other scores only if it can still reach the lower bound
        // with each at its largest; a row that cannot totals under `L`, so under the `k`th total,
        // and only raises the bound for rows outside `rows`. A row outside the cheap list scores at
        // most `cut_a` there, so most such rows are ruled out before the cheap clause scores them.
        let mut dropped = f64::NEG_INFINITY;
        if let (false, Some(&lower)) = (plan.docs.is_empty(), round.lower.get()) {
            let cap = f64::from(cut_a);
            let before = only_b.len();
            only_b.retain(|row| {
                let best = plan.total(
                    &|i| if i == a { cap } else { f64::from(sb.get(row)) },
                    &[],
                    &|j| uppers[j],
                );
                if best < lower {
                    dropped = dropped.max(best);
                }
                best >= lower
            });
            CAP_DROPPED.fetch_add(before - only_b.len(), Ordering::Relaxed);
        }
        let extra = masked_scores(clause_a, reader_a, &only_b).await?;
        let sa_b = Scores::new(extra, reader_a.num_docs());
        let mut wanted = RoaringBitmap::new();
        if plan.docs.is_empty() {
            wanted = only_b.clone();
        } else {
            for row in &only_b {
                let best = plan.total(
                    &|i| f64::from(if i == a { sa_b.get(row) } else { sb.get(row) }),
                    &[],
                    &|j| uppers[j],
                );
                match round.lower.get() {
                    Some(&lower) if best < lower => dropped = dropped.max(best),
                    _ => {
                        wanted.insert(row);
                    }
                }
            }
        }
        let docs_b = self.doc_values(state, plan, &wanted).await?;
        let rows: Vec<(u32, f64)> = totals_a
            .into_iter()
            .chain(
                wanted
                    .iter()
                    .enumerate()
                    .map(|(at, row)| (row, total(&sa_b, &sb, docs_b.of(at), row))),
            )
            .collect();
        let mut cutoffs = [0f32; 2];
        (cutoffs[a], cutoffs[b]) = (cut_a, cut_b);
        Ok(Candidates {
            rows,
            bound: plan.bound(&cutoffs, &[], &uppers).max(dropped),
            // No floor rose, so no list was cut: every matching row is in `rows` (a row-wise term
            // gives rows that match no text a total of their own, so only the bound proves those).
            exhaustive: plan.docs.is_empty() && cut_a == 0.0 && cut_b == 0.0 && !caps_set,
            at_least: 0.0,
            depth_bounds: None,
        })
    }

    /// Whether this segment can answer a staged round of `plan`: each row-wise term needs its
    /// attribute's dictionary here, which bounds the term and gives most rows' values.
    pub(crate) fn can_stage(&self, plan: &SumPlan<'_>) -> bool {
        (0..plan.docs.len()).all(|j| {
            self.streams
                .get(j)
                .and_then(Option::as_ref)
                .is_some_and(|values| !values.values.is_empty())
        })
    }

    /// The largest value each row-wise term takes on any row here: the term at the dictionary's
    /// largest number, or at its null entry (read as 0) when that is larger, and no more than the
    /// term's static bound.
    fn doc_uppers(&self, state: &NamespaceState, plan: &SumPlan<'_>) -> Result<Vec<f64>, ApiError> {
        plan.docs
            .iter()
            .enumerate()
            .map(|(j, doc)| {
                let mut upper = doc.upper.unwrap_or(f64::INFINITY);
                if let Some(values) = self.streams.get(j).and_then(Option::as_ref) {
                    let ends = values
                        .values
                        .first()
                        .into_iter()
                        .chain(values.values.last());
                    let mut top = f64::NEG_INFINITY;
                    for (value, _) in ends {
                        top = top.max(value_score(state, doc, value)?);
                    }
                    upper = upper.min(top);
                }
                Ok(upper)
            })
            .collect()
    }

    /// Each row-wise term's value for `rows`, as the full scorer computes it: from the attribute's
    /// dictionary where it holds the row, from the column otherwise.
    async fn doc_values(
        &self,
        state: &NamespaceState,
        plan: &SumPlan<'_>,
        rows: &RoaringBitmap,
    ) -> Result<RowTerms, ApiError> {
        if plan.docs.is_empty() || rows.is_empty() {
            return Ok(RowTerms::default());
        }
        self.row_terms(state, plan, rows, &mut |j, row| {
            let Some(codes) = &self.codes[j] else {
                return Ok(None);
            };
            match codes.codes.get(row as usize) {
                Some(&at) => self.entry_score(state, plan, j, usize::from(at)),
                None => Ok(None),
            }
        })
        .await
    }

    /// Term `j`'s value for entry `at` of its stream's dictionary, or `None` when no entry holds
    /// the row (`at` is past the entries).
    fn entry_score(
        &self,
        state: &NamespaceState,
        plan: &SumPlan<'_>,
        j: usize,
        at: usize,
    ) -> Result<Option<f64>, ApiError> {
        let Some(slot) = self.entry_scores[j].get(at) else {
            return Ok(None);
        };
        let bits = slot.load(Ordering::Relaxed);
        if bits != EMPTY_SCORE {
            return Ok(Some(f64::from_bits(bits)));
        }
        let values = self.streams[j].as_ref().expect("stream values");
        let score = value_score(state, &plan.docs[j], &values.values[at].0)?;
        // A NaN score would read as empty and be computed again, which is correct, only slower.
        slot.store(score.to_bits(), Ordering::Relaxed);
        Ok(Some(score))
    }

    /// Proves that row order is ID order in this segment (loads and validates its ID list, cached).
    /// Among rows that tie, the lowest rows are then the lowest IDs.
    pub(crate) async fn ensure_id_order(&self, state: &NamespaceState) -> Result<(), ApiError> {
        segment::ids(&self.store, &state.segments[self.index])
            .await
            .map(|_| ())
    }

    /// Per-clause hits for exactly `rows`, for hydration of the winners.
    pub(crate) async fn winners(
        &self,
        plan: &SumPlan<'_>,
        rows: &RoaringBitmap,
    ) -> Result<Vec<(Vec<u8>, Vec<bf_text::SearchHit>)>, ApiError> {
        let mut out = Vec::with_capacity(plan.clauses.len());
        for (clause, reader) in plan.clauses.iter().zip(&self.readers) {
            let hits = if rows.is_empty() {
                vec![]
            } else {
                reader
                    .search_prefetched(
                        &clause.query,
                        clause.stats,
                        &clause.cfg,
                        rows.len() as usize,
                        Some(rows),
                    )
                    .await
                    .map_err(segment::index_error)?
            };
            out.push((clause.key.clone(), hits));
        }
        Ok(out)
    }
}

/// Decide a round: the winners' score floor, or `None` when the lists were too short to prove it.
/// `totals` holds every candidate total (segment unions and tail documents), `bound` the largest
/// per-segment outside bound, `at_least` the total every outside row stays strictly below, and
/// `exhaustive` whether every list ended short.
pub(crate) fn accept(
    totals: &mut [f64],
    k: usize,
    bound: f64,
    at_least: f64,
    exhaustive: bool,
) -> Option<f64> {
    let positive = |t: &f64| *t > 0.0;
    let count = totals.iter().filter(|t| positive(t)).count();
    if count < k {
        // Fewer than k positive rows in the union: all of them win only when nothing is outside.
        return exhaustive.then_some(0.0);
    }
    let kth = *totals
        .select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a))
        .1;
    (exhaustive || (kth > bound && kth >= at_least)).then_some(kth)
}

/// The `k`th largest positive total, or `None` when fewer than `k` totals are positive.
pub(crate) fn kth_total(totals: &mut [f64], k: usize) -> Option<f64> {
    let count = totals.iter().filter(|t| **t > 0.0).count();
    (count >= k && k > 0).then(|| {
        *totals
            .select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a))
            .1
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scores_look_up_by_row_in_a_short_list_and_a_long_one() {
        let hit = |row, score| bf_text::SearchHit { row, score };
        // Best score first, as a search returns them, so the rows are out of order.
        let short = Scores::new(vec![hit(90, 3.0), hit(4, 2.5), hit(17, 1.0)], 100);
        assert!(matches!(short, Scores::Sorted(_)));
        let long: Vec<_> = (0..=DENSE_AT as u32)
            .rev()
            .map(|row| hit(row, row as f32 + 0.5))
            .collect();
        let long = Scores::new(long, 5_000);
        assert!(matches!(long, Scores::Dense(_)));
        for (scores, rows) in [
            (
                &short,
                [(90, 3.0), (4, 2.5), (17, 1.0), (5, 0.0), (91, 0.0)],
            ),
            (
                &long,
                [(0, 0.5), (2048, 2048.5), (7, 7.5), (2049, 0.0), (4999, 0.0)],
            ),
        ] {
            for (row, want) in rows {
                assert_eq!(scores.get(row), want, "row {row}");
            }
        }
    }

    #[test]
    fn accepts_only_a_kth_total_strictly_above_the_bound() {
        // Strictly above: accepted, and the floor is the kth total.
        assert_eq!(accept(&mut [9.0, 7.0, 5.0], 2, 6.5, 0.0, false), Some(7.0));
        // A tie with the bound could hide an outside row that wins on ID: not proven.
        assert_eq!(accept(&mut [9.0, 7.0, 5.0], 2, 7.0, 0.0, false), None);
        // Fewer than k positive rows: only complete lists prove nothing is missing.
        assert_eq!(accept(&mut [9.0, 0.0], 2, 3.0, 0.0, false), None);
        assert_eq!(accept(&mut [9.0, 0.0], 2, 0.0, 0.0, true), Some(0.0));
        // Complete lists need no bound at all.
        assert_eq!(accept(&mut [2.0, 1.0], 1, 0.0, 0.0, true), Some(2.0));
    }
    #[test]
    fn weights_nest_innermost_first_and_zero_or_extreme_weights_are_refused() {
        let rank = |v: serde_json::Value| -> RankBy { serde_json::from_value(v).unwrap() };
        let bm = || serde_json::json!(["t", "BM25", "x"]);
        assert_eq!(weights_of(&rank(bm())), Some(vec![]));
        assert_eq!(
            weights_of(&rank(serde_json::json!(["Product", 2.0, bm()]))),
            Some(vec![Step::Mul(2.0)])
        );
        assert_eq!(
            weights_of(&rank(serde_json::json!([
                "Product",
                ["Product", bm(), 3.0],
                2.0
            ]))),
            Some(vec![Step::Mul(3.0), Step::Mul(2.0)])
        );
        for w in [0.0, 1e-12, 1e12] {
            assert_eq!(
                weights_of(&rank(serde_json::json!(["Product", w, bm()]))),
                None
            );
        }
        // 2 * (3 * s) and (2 * 3) * s can differ in the last bit; the nest keeps the first.
        let s = 0.7f32;
        assert_eq!(
            scaled(&[Step::Mul(3.0), Step::Mul(2.0)], s),
            2.0 * (3.0 * f64::from(s))
        );
    }
    #[test]
    fn shapes_are_accepted_only_when_every_node_is_monotone_and_bounded() {
        let shape = |v: serde_json::Value| {
            let rank: RankBy = serde_json::from_value(v).unwrap();
            shape_of(Some(&rank)).map(|s| (s.texts, s.bonuses.len(), s.docs.len(), s.decreasing))
        };
        let bm = || serde_json::json!(["t", "BM25", "x"]);
        let recency = serde_json::json!(["Product", 2.0,
            ["Decay", ["Dist", ["Attribute", "ts"], "2026-01-01T00:00:00Z"], {"midpoint": "30d"}]]);
        // Constants and nesting.
        assert_eq!(
            shape(serde_json::json!(["Sum", [bm(), 0.1]])),
            Some((1, 0, 0, false))
        );
        assert_eq!(
            shape(serde_json::json!(["Max", [bm(), 0.1]])),
            Some((1, 0, 0, false))
        );
        assert_eq!(
            shape(serde_json::json!(["Product", 2.0, ["Sum", [bm(), bm()]]])),
            Some((2, 0, 0, false))
        );
        // A bounded row-wise term is one doc term; a negative constant has no bound.
        assert_eq!(
            shape(serde_json::json!(["Sum", [bm(), recency]])),
            Some((1, 0, 1, false))
        );
        assert_eq!(shape(serde_json::json!(["Sum", [bm(), -1.0]])), None);
        // An attribute on its own has no static bound but streams (it is monotone in one attribute).
        assert_eq!(
            shape(serde_json::json!([
                "Sum",
                [bm(), ["Max", [["Attribute", "n"], 0]]]
            ])),
            Some((1, 0, 1, false))
        );
        // Two attributes combined by a monotone node split into one term (and stream) each, however
        // the nodes nest; a `Dist` is not monotone, so it keeps the old path.
        for combined in [
            serde_json::json!(["Sum", [["Attribute", "n"], ["Attribute", "m"]]]),
            serde_json::json!(["Max", [["Attribute", "n"], ["Attribute", "m"]]]),
            serde_json::json!([
                "Product",
                3,
                ["Sum", [["Attribute", "n"], ["Attribute", "m"]]]
            ]),
            serde_json::json!(["Saturate", ["Sum", [["Attribute", "n"], ["Attribute", "m"]]], {"midpoint": 9}]),
            serde_json::json!([
                "Sum",
                [
                    ["Saturate", ["Attribute", "n"], {}],
                    ["Saturate", ["Attribute", "m"], {}]
                ]
            ]),
        ] {
            assert_eq!(
                shape(serde_json::json!(["Sum", [bm(), combined.clone()]])),
                Some((1, 0, 2, false)),
                "{combined}"
            );
        }
        assert_eq!(
            shape(serde_json::json!([
                "Sum",
                [bm(), ["Attribute", "n"], ["Attribute", "m"]]
            ])),
            Some((1, 0, 2, false))
        );
        assert_eq!(
            shape(serde_json::json!([
                "Sum",
                [["Sum", [bm(), ["Attribute", "n"]]], ["Attribute", "m"]]
            ])),
            Some((1, 0, 2, false))
        );
        assert_eq!(
            shape(serde_json::json!([
                "Sum",
                [
                    bm(),
                    ["Sum", [["Attribute", "n"], ["Dist", ["Attribute", "m"], 3]]]
                ]
            ])),
            None
        );
        assert_eq!(
            shape(serde_json::json!([
                "Sum",
                [bm(), ["Dist", ["Attribute", "n"], 3]]
            ])),
            None
        );
        // Predicates: two are classes, a third is a row-wise term.
        let pred = |n: i64| serde_json::json!(["Product", 2.0, ["n", "Eq", n]]);
        assert_eq!(
            shape(serde_json::json!([
                "Sum",
                [bm(), pred(1), pred(2), pred(3)]
            ])),
            Some((1, 2, 1, false))
        );
        // Only the root may decay, and only text alone.
        assert_eq!(
            shape(serde_json::json!(["Decay", bm(), {"midpoint": 10}])),
            Some((1, 0, 0, true))
        );
        assert_eq!(
            shape(serde_json::json!(["Sum", [["Decay", bm(), {}], bm()]])),
            None
        );
        assert_eq!(
            shape(serde_json::json!(["Decay", ["Sum", [bm(), pred(1)]], {}])),
            None
        );
        // `Dist` of a plain clause only, at the root.
        assert_eq!(
            shape(serde_json::json!(["Dist", bm(), 5.0])),
            Some((1, 0, 0, false))
        );
        assert_eq!(
            shape(serde_json::json!(["Dist", ["Sum", [bm(), bm()]], 5.0])),
            None
        );
        assert_eq!(
            shape(serde_json::json!(["Sum", [["Dist", bm(), 5.0], bm()]])),
            None
        );
        // No text at all is not a text rank.
        assert_eq!(shape(serde_json::json!(["Sum", [1.0, 2.0]])), None);
    }
    #[test]
    fn saturate_never_reverses_the_order_of_adjacent_scores() {
        // The list paths rely on the transform being non-decreasing; sweep neighbors of f32 scores.
        for (midpoint, exponent) in [
            (3.0, 1.0),
            (1e-6, 20.0),
            (2.5, 0.3),
            (1e12, 0.05),
            (7.0, 2.0),
        ] {
            let chain = [Step::Saturate { midpoint, exponent }];
            let mut x = 1e-3f32;
            while x < 500.0 {
                let mut prev = scaled(&chain, x);
                let mut v = x;
                for _ in 0..200 {
                    v = f32::from_bits(v.to_bits() + 1);
                    let next = scaled(&chain, v);
                    assert!(next >= prev, "{midpoint} {exponent} {v}");
                    prev = next;
                }
                x *= 1.37;
            }
        }
    }
    #[test]
    fn list_lengths_grow_to_a_cap() {
        assert_eq!(first_list(0, false), None);
        assert_eq!(first_list(10, false), Some(64));
        assert_eq!(first_list(10, true), Some(256));
        assert_eq!(first_list(100, false), Some(100));
        assert_eq!(first_list(1000, true), Some(1000));
        assert_eq!(first_list(4097, false), None);
        assert_eq!(next_list(64, false), Some(256));
        assert_eq!(next_list(1024, false), Some(4096));
        assert_eq!(next_list(4096, true), Some(STREAM_LIST));
        assert_eq!(next_list(STREAM_LIST, true), Some(ALL_MATCHES));
        assert_eq!(next_list(4096, false), Some(ALL_MATCHES));
        assert_eq!(next_list(ALL_MATCHES, false), None);
    }

    #[test]
    fn staged_rounds_start_at_a_quarter_of_the_longest_list() {
        assert_eq!(first_shared_list(0), None);
        assert_eq!(first_shared_list(10), Some(1024));
        assert_eq!(first_shared_list(16), Some(1024));
        assert_eq!(first_shared_list(17), Some(1024));
        assert_eq!(first_shared_list(50), Some(1024));
        assert_eq!(first_shared_list(MAX_LIST / MIN_LIST), Some(1024));
        // Past that no list is deep enough: the unstaged ladder runs.
        assert_eq!(first_shared_list(MAX_LIST / MIN_LIST + 1), None);
        assert_eq!(first_shared_list(1000), None);
    }
}
