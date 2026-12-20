use super::{EPSILON, Execution, groups};
use crate::{
    nn::functional::{add, rms_norm, rotate},
    storage::{
        Store,
        session::{PAGE_ROWS, Session},
    },
};
use anyhow::Result;

const BLOCK_ROWS: usize = 4;
const SELECTED_BLOCKS: usize = 512;
pub(super) const WINDOW: usize = BLOCK_ROWS * (SELECTED_BLOCKS + 1) - 1;

impl Execution<'_> {
    pub(super) fn index(&mut self, prefix: &str, input: &[f32], layer: usize) -> Result<usize> {
        let length = self.session.position() + 1;
        let key = self.project(&format!("{prefix}.indexer.k_proj"), input)?;
        let sum = self
            .session
            .state(self.store, &format!("{prefix}/index"), 128)?;
        add(sum, &key);
        if length.is_multiple_of(BLOCK_ROWS) {
            let mean: Vec<_> = sum.iter().map(|value| value / BLOCK_ROWS as f32).collect();
            sum.fill(0.0);
            let mut key = rms_norm(
                &mean,
                &self.values(&format!("{prefix}.indexer.k_norm.weight"))?,
                EPSILON,
            );
            rotate(&mut key, 128, 64, length - BLOCK_ROWS, 1e7);
            self.session
                .write_index(self.store, layer, length / BLOCK_ROWS - 1, &key)?;
        }
        if length / BLOCK_ROWS <= SELECTED_BLOCKS {
            return Ok(length);
        }
        let mut query = groups(
            &self.project(&format!("{prefix}.indexer.q_proj"), input)?,
            &self.values(&format!("{prefix}.indexer.q_norm.weight"))?,
            128,
        );
        rotate(&mut query, 128, 64, length - 1, 1e7);
        select(self.session, self.store, layer, &query)
    }
}

fn select(session: &mut Session, store: &mut Store, layer: usize, query: &[f32]) -> Result<usize> {
    let length = session.position() + 1;
    let blocks = length / BLOCK_ROWS;
    let mut scores = Vec::with_capacity(blocks);
    for start in (0..blocks).step_by(PAGE_ROWS) {
        let page = session.index_page(store, layer, start / PAGE_ROWS)?;
        for key in page.as_chunks::<128>().0.iter().take(blocks - start) {
            let score = query
                .as_chunks::<128>()
                .0
                .iter()
                .map(|head| {
                    head.iter()
                        .zip(key)
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        .max(0.0)
                })
                .sum::<f32>();
            scores.push((scores.len(), score));
        }
    }
    scores.select_nth_unstable_by(SELECTED_BLOCKS, |(left, a), (right, b)| {
        b.total_cmp(a).then(left.cmp(right))
    });
    scores.truncate(SELECTED_BLOCKS);
    scores.sort_unstable_by_key(|entry| entry.0);

    let selected = scores
        .into_iter()
        .map(|entry| entry.0)
        .chain((!length.is_multiple_of(BLOCK_ROWS)).then_some(blocks));
    session.gather(store, layer, selected, BLOCK_ROWS)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        nn::Workspace,
        storage::session::{Layout, Restoration},
    };
    const LAYOUT: Layout = Layout {
        layers: 1,
        stride: 128,
        element: crate::storage::session::CacheElement::Float32E8M23,
        restoration: Restoration::Checkpoint {
            paired_width: 0,
            resident_rows: WINDOW,
        },
    };

    #[test]
    fn sparse_selection_and_checkpoint() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        let mut session = Session::start(&mut store, "one", &[42], 2060, LAYOUT, true)?;
        session.state(&mut store, "delta", 1)?[0] = 37.0;
        let mut row = [0.0; 128];
        for position in 0..2053 {
            row[64..].fill(if position < 4 {
                10000.0
            } else if position == 2052 {
                2050.0
            } else {
                1.0
            });
            session.append(&mut store, 0, &row)?;
            if position % 4 == 3 {
                session.write_index(&mut store, 0, position / 4, &[position as f32; 128])?;
            }
            if position != 2052 {
                session.advance(42);
            }
        }
        let length = select(&mut session, &mut store, 0, &[1.0; 512])?;
        assert_eq!(length, 2049);
        let result = crate::nn::MultiheadAttention::new(64)?.forward(
            &mut Workspace::new(64)?,
            &[0.0; 64],
            &session.history,
            0,
            length,
            1,
        )?;
        assert!((result[0] - 2.0).abs() < 1e-5);
        session.advance(42);
        session.commit(&mut store)?;
        crate::storage::session::fork(&mut store, "one", "branch")?;
        crate::storage::session::release(&mut store, "one")?;
        let mut restored = Session::start(&mut store, "branch", &[42; 2054], 2060, LAYOUT, true)?;
        assert_eq!(restored.position(), 2053);
        assert_eq!(restored.state(&mut store, "delta", 1)?[0], 37.0);
        assert_eq!(restored.index_page(&mut store, 0, 0)?[0], 3.0);
        drop(restored);
        assert!(crate::storage::session::fork(&mut store, "branch", "other").is_err());
        let mut interrupted =
            Session::start(&mut store, "branch", &[42; 2054], 2060, LAYOUT, true)?;
        assert_eq!(interrupted.position(), 0);
        assert_eq!(interrupted.state(&mut store, "delta", 1)?[0], 0.0);
        Ok(())
    }
}
