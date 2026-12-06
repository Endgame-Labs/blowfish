use crate::WINDOW;
use std::sync::Arc;

/// The immutable numeric order and boost ceilings of a segment's physical and virtual windows.
/// A virtual group spans as many physical windows as it has popularity bands.
pub struct BoostLayout {
    pub(crate) attribute: Arc<str>,
    pub(crate) physical: Box<[u16]>,
    pub(crate) ceilings: Box<[u16]>,
    ceiling_codes: Box<[u16]>,
    group_shift: u32,
    rows: Box<[u8]>,
}

impl BoostLayout {
    pub(crate) const EMPTY: u16 = u16::MAX;

    pub(crate) fn new(attribute: &str, codes: &[u16], values: &[f64]) -> Self {
        let mut counts = vec![0; values.len()];
        for &code in codes {
            counts[usize::from(code)] += 1;
        }
        let mut occupied: Vec<_> = (0..values.len()).filter(|&i| counts[i] > 0).collect();
        occupied.sort_unstable_by(|&a, &b| values[a].total_cmp(&values[b]));
        // One byte can carry the surviving bands of a group. Use no more bands than
        // occupied values, and keep a tied dictionary value together.
        let group_shift = occupied.len().clamp(1, u8::BITS as usize).ilog2();
        let bands = 1usize << group_shift;
        let mut ranks = vec![0; values.len()];
        let mut band_for = vec![0; values.len()];
        let mut before = 0;
        for (rank, code) in occupied.into_iter().enumerate() {
            ranks[code] = rank;
            let midpoint = before + counts[code] / 2;
            band_for[code] = (midpoint as u64 * bands as u64 / codes.len() as u64) as u8;
            before += counts[code];
        }
        let physical: Box<[u16]> = codes
            .chunks(WINDOW)
            .map(|chunk| {
                chunk
                    .iter()
                    .copied()
                    .max_by_key(|&code| ranks[usize::from(code)])
                    .expect("a physical window is nonempty")
            })
            .collect();
        let mut rows = Vec::new();
        let mut ceilings = Vec::new();
        if bands > 1 {
            rows.reserve_exact(codes.len());
            ceilings.resize(codes.len().div_ceil(bands * WINDOW) * bands, Self::EMPTY);
            for (row, &code) in codes.iter().enumerate() {
                let band = band_for[usize::from(code)];
                rows.push(band);
                let ceiling = &mut ceilings[row / (bands * WINDOW) * bands + usize::from(band)];
                if *ceiling == Self::EMPTY
                    || ranks[usize::from(code)] > ranks[usize::from(*ceiling)]
                {
                    *ceiling = code;
                }
            }
        }
        let mut used = vec![false; values.len()];
        for &code in physical.iter().chain(&ceilings) {
            if code != Self::EMPTY {
                used[usize::from(code)] = true;
            }
        }
        let ceiling_codes = used
            .into_iter()
            .enumerate()
            .filter_map(|(code, used)| used.then_some(code as u16))
            .collect();
        Self {
            attribute: attribute.into(),
            physical,
            ceilings: ceilings.into(),
            ceiling_codes,
            group_shift,
            rows: rows.into(),
        }
    }

    /// The most bytes of layouts one reader keeps. The shared bound budget holds four kinds of
    /// entry (frame maxima, compact maxima, term summaries, and boost term maxima), so a quarter is
    /// one kind's even share. Layouts live on the reader, outside that budget, so no layout can
    /// evict the maxima a query needs.
    pub(crate) const MAX_BYTES: usize = crate::scoring::Saturation::MAX_BOUND_BYTES / 4;

    /// Whether a layout over `rows` rows, `windows` physical windows, and a dictionary of `codes`
    /// values stays under [`Self::MAX_BYTES`] beside the `held` bytes of layouts already kept
    /// (an upper bound on [`Self::bytes`]).
    pub(crate) fn fits(held: usize, rows: usize, windows: usize, codes: usize) -> bool {
        // A partially filled group can add at most seven extra virtual ceilings.
        held + size_of::<Self>()
            + rows
            + (2 * windows + (u8::BITS as usize - 1) + codes) * size_of::<u16>()
            <= Self::MAX_BYTES
    }

    pub(crate) fn bytes(&self) -> usize {
        size_of::<Self>()
            + self.rows.len()
            + size_of_val(self.physical.as_ref())
            + size_of_val(self.ceilings.as_ref())
            + size_of_val(self.ceiling_codes.as_ref())
    }

    /// The dictionary codes that are maxima of at least one window.
    pub fn ceiling_codes(&self) -> &[u16] {
        &self.ceiling_codes
    }

    pub(crate) fn band(&self, row: usize) -> usize {
        usize::from(self.rows[row])
    }

    pub(crate) fn bucket(&self, row: usize) -> usize {
        ((row / WINDOW) & !(self.bands() - 1)) + self.band(row)
    }

    pub(crate) fn window_group(&self, window: usize) -> usize {
        window >> self.group_shift
    }

    pub(crate) fn bands(&self) -> usize {
        1 << self.group_shift
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_row_is_bounded_in_both_layouts() {
        let values = [0.0, -20.0, -1.0, 1.0, 4.0, 19.0, 20.0, 0.0];
        let rows = 29 * WINDOW + 7;
        let codes: Vec<_> = (0..rows)
            .map(|row| (((row * 31) ^ (row / 13)) % values.len()) as u16)
            .collect();
        let layout = BoostLayout::new("popularity", &codes, &values);
        for (row, &code) in codes.iter().enumerate() {
            let value = values[usize::from(code)];
            assert!(value <= values[usize::from(layout.physical[row / WINDOW])]);
            assert!(value <= values[usize::from(layout.ceilings[layout.bucket(row)])]);
        }
        assert!(layout.ceilings.len() < layout.physical.len() + layout.bands());
    }
}
