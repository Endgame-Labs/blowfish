//! Round GR1 and GR2 measurement hooks (hidden): the adjacency, and a walk that reports what it touched.
use super::*;

/// What one walk did, as node ids.
#[doc(hidden)]
#[derive(Clone, Debug, Default)]
pub struct DiagWalk {
    /// The final beam, best first, with its SQ8 distances.
    pub beam: Vec<(u32, f32)>,
    /// Every node the walk scored (the entry, and each neighbor the one-bit screen let through).
    pub scored: Vec<u32>,
    /// Every neighbor of every expanded node, scored or not (duplicates possible).
    pub seen: Vec<u32>,
    /// The expanded nodes, in order.
    pub expanded: Vec<u32>,
}

impl HotGraph {
    /// The flat adjacency: each node's link row and its used length (ring links included).
    #[doc(hidden)]
    pub fn diag_links(&self) -> (&[[u32; LINKS]], &[u8]) {
        (&self.links, &self.degrees)
    }
    /// Append each `(from, to)` edge to `from`'s link row when `to` is not already listed and the
    /// row has a spare slot (Round GR2: query-aware edges in the free slots, so memory is unchanged).
    /// Returns how many edges were added.
    #[doc(hidden)]
    pub fn diag_add_links(&mut self, edges: &[(u32, u32)]) -> usize {
        let mut added = 0;
        for &(from, to) in edges {
            let (f, d) = (from as usize, self.degrees[from as usize] as usize);
            if from == to || d >= LINKS || self.links[f][..d].contains(&to) {
                continue;
            }
            self.links[f][d] = to;
            self.degrees[f] += 1;
            added += 1;
        }
        added
    }
    /// The tier row of each node.
    #[doc(hidden)]
    pub fn diag_rows(&self) -> &[u32] {
        &self.rows
    }
    /// Walk exactly as [`HotGraph::candidates`] does, and report the beam and what it touched.
    #[doc(hidden)]
    pub fn diag_walk(
        &self,
        query: &[f32],
        ef: usize,
        scratch: &mut HotScratch,
    ) -> Result<DiagWalk> {
        self.diag_walk_scored(query, ef, scratch, None)
    }
    /// [`HotGraph::diag_walk`], steering by `exact(node)` instead of the SQ8 score when given. The
    /// one-bit screen still reads the query's signs.
    #[doc(hidden)]
    pub fn diag_walk_scored(
        &self,
        query: &[f32],
        ef: usize,
        scratch: &mut HotScratch,
        mut exact: Option<&mut dyn FnMut(u32) -> f32>,
    ) -> Result<DiagWalk> {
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
        let mut out = DiagWalk::default();
        let (scored, seen, expanded) = (&mut out.scored, &mut out.seen, &mut out.expanded);
        scratch.0.search_with(
            |id, buf: &mut [u32; navigation::MAX_LINKS]| {
                let b = id as usize;
                let d = self.degrees[b] as usize;
                buf[..d].copy_from_slice(&self.links[b][..d]);
                seen.extend_from_slice(&buf[..d]);
                d
            },
            entry,
            ef.min(self.len()),
            |id| {
                scored.push(id);
                match exact.as_mut() {
                    Some(f) => f(id),
                    None => self.codes.score(&code, scale, id),
                }
            },
            |id| self.codes.prefetch(id),
            |h| {
                expanded.push(h.id);
                false
            },
            Some(screen),
        );
        out.beam = scratch.0.hits().map(|h| (h.id, h.distance)).collect();
        Ok(out)
    }
}
