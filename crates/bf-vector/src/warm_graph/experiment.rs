//! Round G35 measurement hook (hidden): a shallow walk finished from its best exact hits.
use super::*;

/// Parameters of the shallow-walk experiment.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct ShallowOpts {
    /// Beam width of the walk.
    pub ef: usize,
    /// SQ8 shortlist exactly reranked after the walk.
    pub shortlist: usize,
    /// Best exact hits whose neighbors seed each extra hop (0 for the plain walk).
    pub seeds: usize,
    /// Extra hops.
    pub hops: usize,
    /// SQ8-best new neighbors exactly reranked per hop.
    pub extra: usize,
    /// Skip neighbors the walk visited (even those its screen rejected); otherwise only
    /// neighbors already exactly scored are skipped.
    pub unvisited: bool,
}

/// Work counted by one query.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ShallowStats {
    /// SQ8 scores, walk plus hops.
    pub sq8: usize,
    /// Exact scores.
    pub exact: usize,
}

impl HotGraph {
    /// Walk, rerank the shortlist exactly with `exact(row)`, then run the extra hops. Returns the
    /// exact best `k` as `(distance, tier row)`.
    #[doc(hidden)]
    pub fn exp_shallow(
        &self,
        query: &[f32],
        o: ShallowOpts,
        k: usize,
        scratch: &mut HotScratch,
        mut exact: impl FnMut(u32) -> f32,
    ) -> Result<(Vec<(f32, u32)>, ShallowStats)> {
        let q = vectors::normalized(query);
        let rotated = rabitq::RaBitQ::new(q.len(), 42)?.rotate(&q);
        let (code, scale) = quant::encode(&rotated);
        let signs = self.bits.query(&rotated);
        let screen = navigation::Screen::new(&self.bits, &signs);
        let entry = self
            .entries
            .iter()
            .map(|&id| (id, self.codes.score(&code, scale, id)))
            .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
            .unwrap()
            .0;
        let (hits, evals) = scratch.0.search_prefetched(
            &self.links,
            &self.degrees,
            entry,
            o.ef.min(self.len()),
            |id| self.codes.score(&code, scale, id),
            |id| self.codes.prefetch(id),
            Some(screen),
        );
        let mut stats = ShallowStats {
            sq8: evals + self.entries.len(),
            exact: 0,
        };
        // (distance, node), exactly scored.
        let mut pool: Vec<(f32, u32)> = hits
            .iter()
            .take(o.shortlist)
            .map(|h| (exact(self.rows[h.id as usize]), h.id))
            .collect();
        stats.exact += pool.len();
        let sort = |p: &mut Vec<(f32, u32)>| {
            p.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
        };
        sort(&mut pool);
        let beam: Vec<u32> = hits.iter().map(|h| h.id).collect();
        let mut expanded: Vec<u32> = Vec::new();
        for _ in 0..o.hops {
            let seeds: Vec<u32> = pool
                .iter()
                .map(|p| p.1)
                .filter(|n| !expanded.contains(n))
                .take(o.seeds)
                .collect();
            if seeds.is_empty() {
                break;
            }
            let mut fresh: Vec<(f32, u32)> = Vec::new();
            for &s in &seeds {
                expanded.push(s);
                let d = self.degrees[s as usize] as usize;
                for &nb in &self.links[s as usize][..d] {
                    let new = if o.unvisited {
                        scratch.0.visit(nb)
                    } else {
                        !pool.iter().any(|p| p.1 == nb)
                            && !beam.contains(&nb)
                            && !fresh.iter().any(|f| f.1 == nb)
                    };
                    if new {
                        self.codes.prefetch(nb);
                        fresh.push((0., nb));
                    }
                }
            }
            for f in fresh.iter_mut() {
                f.0 = self.codes.score(&code, scale, f.1);
            }
            stats.sq8 += fresh.len();
            sort(&mut fresh);
            fresh.truncate(o.extra);
            for (_, node) in fresh {
                pool.push((exact(self.rows[node as usize]), node));
                stats.exact += 1;
            }
            sort(&mut pool);
        }
        pool.truncate(k);
        Ok((
            pool.into_iter()
                .map(|(d, n)| (d, self.rows[n as usize]))
                .collect(),
            stats,
        ))
    }
}
