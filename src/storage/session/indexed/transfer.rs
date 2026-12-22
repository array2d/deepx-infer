use super::{super::Session, *};

impl Session {
    fn indexed_regions(
        &self,
        position: usize,
        mut visit: impl FnMut(i32, *mut u8, usize) -> Result<()>,
    ) -> Result<()> {
        let indexed = self
            .indexed
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("indexed history required"))?;
        ensure!(position <= indexed.mapped_end, "history is not mapped");
        for (_, start, count) in window(position, self.history.pages.len()) {
            let page = &self.history.pages[start / PAGE_ROWS];
            for layer in 0..LAYERS {
                let offset = (layer * PAGE_ROWS + start % PAGE_ROWS) * COMPRESSED_ROW_BYTES;
                visit(
                    page.device(),
                    page.address().cast::<u8>().wrapping_add(offset),
                    count * COMPRESSED_ROW_BYTES,
                )?;
            }
        }
        for (source, segments) in indexed.sources.iter().enumerate() {
            let length = position / ratio(source);
            for (number, segment) in segments[..length.div_ceil(SEGMENT_ROWS)].iter().enumerate() {
                let rows = (length - number * SEGMENT_ROWS).min(SEGMENT_ROWS);
                for (mapping, stride) in [
                    (&segment.compressed, COMPRESSED_ROW_BYTES),
                    (&segment.index, KEY_BYTES),
                ] {
                    visit(mapping.device(), mapping.address().cast(), rows * stride)?;
                }
            }
        }
        if position % 2 == 1 {
            visit(
                indexed.devices.ranks()[0],
                self.pair_address(position - 1) as *mut u8,
                PAIRED_WIDTH * size_of::<f32>(),
            )?;
        }
        Ok(())
    }

    pub fn send_indexed(
        &self,
        mut send: impl FnMut(i32, *const u8, usize) -> Result<()>,
    ) -> Result<()> {
        ensure!(self.speculative_start == usize::MAX, "unverified session");
        ensure!(self.position() > 0, "empty source session");
        self.indexed_regions(self.position(), |device, address, bytes| {
            send(device, address, bytes)
        })
    }

    pub(crate) fn receive_indexed(
        mut self,
        tokens: &[u32],
        receive: impl FnMut(i32, *mut u8, usize) -> Result<()>,
    ) -> Result<Self> {
        ensure!(!tokens.is_empty(), "empty transfer");
        ensure!(self.position() == 0, "destination session is not empty");
        let indexed = self
            .indexed
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("indexed history required"))?;
        let devices = indexed.devices;
        indexed.prepare(&mut self.history, tokens.len(), &devices.ranks()[1..])?;
        self.indexed_regions(tokens.len(), receive)?;
        self.advance_device(tokens);
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::cuda_memory::{Readback, copy_device};

    #[test]
    fn indexed_transfer_covers_live_rows_and_rolls_back_on_error() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        for position in [1, PAGE_ROWS, 2 * PAGE_ROWS + 1, SEGMENT_ROWS + 1] {
            let tokens: Vec<u32> = (0..position as u32).collect();
            let start = |store: &mut Store, name, rows| {
                Session::start(
                    store,
                    name,
                    &tokens,
                    position + 16,
                    Layout::DEEPSEEK_INDEXED.with_prefill(rows)?,
                    false,
                )
            };
            let mut source = start(&mut store, "prefill", 512)?;
            for chunk in tokens.chunks(512) {
                source.attention_table(source.position() + chunk.len(), &[])?;
                source.advance_device(chunk);
            }
            let mut regions = Vec::new();
            source.indexed_regions(position, |device, address, bytes| {
                let value = 1 + regions.len() as u8;
                unsafe { cuda_memory::upload(address, &vec![value; bytes])? };
                regions.push((device, address.cast_const(), bytes));
                Ok(())
            })?;
            let expected = position.min(PAGE_ROWS) * LAYERS * COMPRESSED_ROW_BYTES
                + (position + 3 * (position / 2)) * (COMPRESSED_ROW_BYTES + KEY_BYTES)
                + (position % 2) * PAIRED_WIDTH * size_of::<f32>();
            assert_eq!(regions.iter().map(|r| r.2).sum::<usize>(), expected);
            let destination = {
                let _scope = Readback::RejectInference.enter();
                let mut emitted = Vec::new();
                source.send_indexed(|device, address, bytes| {
                    emitted.push((device, address, bytes));
                    Ok(())
                })?;
                assert_eq!(emitted, regions);
                let mut partial = emitted.iter();
                let failed = start(&mut store, "decode", PAGE_ROWS)?.receive_indexed(
                    &tokens,
                    |_, address, bytes| {
                        ensure!(partial.len() > 1, "cancelled");
                        let original = partial.next().unwrap().1;
                        unsafe { copy_device(address, original, bytes) }
                    },
                );
                assert_eq!(partial.len(), 1);
                assert!(failed.is_err());
                let mut incoming = emitted.into_iter();
                let destination = start(&mut store, "decode", PAGE_ROWS)?.receive_indexed(
                    &tokens,
                    |device, address, bytes| {
                        let (owner, original, count) = incoming.next().unwrap();
                        assert_eq!((owner, count), (device, bytes));
                        assert_ne!(original, address.cast_const());
                        unsafe { copy_device(address, original, bytes) }
                    },
                )?;
                assert!(incoming.next().is_none());
                cuda_memory::synchronize()?;
                destination
            };
            assert_eq!(destination.position(), position);
            assert_eq!(destination.previous(1, 0), tokens[position - 1]);
            let mut number = 0;
            destination.send_indexed(|_, address, bytes| {
                number += 1;
                let mut actual = vec![0; bytes];
                unsafe { cuda_memory::read_device(address, bytes, &mut actual, 1, bytes, bytes)? };
                assert!(actual.iter().all(|value| *value == number));
                Ok(())
            })?;
            assert_eq!(number as usize, regions.len());
        }
        Ok(())
    }
}
