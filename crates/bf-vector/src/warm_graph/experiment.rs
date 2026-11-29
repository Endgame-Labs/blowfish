//! Round G34 measurement hooks (hidden): raw adjacency access and a traced walk.
use super::*;

impl HotGraph {
    /// Adjacency lists and their degrees.
    #[doc(hidden)]
    pub fn exp_links(&self) -> (&[[u32; 34]], &[u8]) {
        (&self.links, &self.degrees)
    }
    /// Mutable adjacency lists and degrees.
    #[doc(hidden)]
    pub fn exp_links_mut(&mut self) -> (&mut Vec<[u32; 34]>, &mut Vec<u8>) {
        (&mut self.links, &mut self.degrees)
    }
    /// Graph node of a tier row.
    #[doc(hidden)]
    pub fn exp_node(&self, row: u32) -> u32 {
        self.nodes[row as usize]
    }
    /// Tier row of a node.
    #[doc(hidden)]
    pub fn exp_row(&self, node: u32) -> u32 {
        self.rows[node as usize]
    }
    /// The production walk with callbacks: `expanded(node)` as each node is expanded and
    /// `scored(node)` as each neighbor is scored. Returns the final beam's nodes, best first.
    #[doc(hidden)]
    pub fn exp_trace(
        &self,
        query: &[f32],
        ef: usize,
        scratch: &mut HotScratch,
        mut expanded: impl FnMut(u32),
        mut scored: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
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
        let (links, degrees) = (&self.links, &self.degrees);
        scratch.0.search_with(
            |id, out| {
                let degree = degrees[id as usize] as usize;
                out[..degree].copy_from_slice(&links[id as usize][..degree]);
                degree
            },
            entry,
            ef.min(self.len()),
            |id| {
                scored(id);
                self.codes.score(&code, scale, id)
            },
            |id| self.codes.prefetch(id),
            |hit| expanded(hit.id),
            Some(screen),
        );
        Ok(scratch.0.beam_ids())
    }
}
