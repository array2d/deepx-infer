use super::super::{TokenBlock, Workspace};
#[cfg(test)]
use super::text::{normalize, round};
use super::{
    experts::{LAYERS, WIDTH},
    index, indexer,
    parallel::{Inputs, ParallelAttention},
    projection::{Projections, SOURCES, quantize},
    text::vector,
};
use crate::storage::{
    Store,
    cuda_memory::{DeviceBuffer, check},
};
use anyhow::Result;

pub(super) const CONTEXT: usize = 512;
pub(crate) const HEAD: usize = 512;
pub(crate) const PAIRED_WIDTH: usize = (SOURCES.len() - 1) * 2 * HEAD;
pub(super) const LATENT: usize = 1280;
const HISTORY: usize = 1 + 128 + super::index::SELECTED_ROWS;

unsafe extern "C" {
    fn project_pair(
        inputs: *const f32,
        weights: *const f32,
        gates: *const f32,
        pairs: *const u64,
        records: *const u64,
        batch: i32,
        source: i32,
    ) -> i32;
    fn pool_projection(
        pairs: *const u64,
        records: *const u64,
        result: *mut f32,
        batch: i32,
        source: i32,
    ) -> i32;
    pub(crate) fn cache_shared(
        records: *const u64,
        keys: *const f32,
        compressed: *const f32,
        history: *mut u64,
        selected: *const i32,
        batch: i32,
        layer: i32,
        ratio: i32,
        source: i32,
        write_compressed: i32,
    ) -> i32;
    pub(super) fn normalize_projection(
        values: *mut f32,
        gain: *const f32,
        batch: i32,
        width: i32,
    ) -> i32;
    pub(super) fn rotate_heads(
        values: *mut f32,
        rotations: *const f32,
        records: *const u64,
        batch: i32,
        heads: i32,
        direction: f32,
        offset: i32,
    ) -> i32;
}

pub(super) fn rotations(position: usize, compressed: bool) -> [f32; 64] {
    let base: f32 = if compressed { 160000.0 } else { 10000.0 };
    let correction =
        |rotations: f32| 32.0 * (65536.0 / (rotations * std::f32::consts::TAU)).ln() / base.ln();
    let low = correction(32.0).floor();
    let high = correction(1.0).ceil();
    let mut pairs = [0.; 64];
    for index in 0..32 {
        let mut frequency = base.powf(-(index as f32) / 32.0);
        if compressed {
            let ramp = ((index as f32 - low) / (high - low)).clamp(0.0, 1.0);
            frequency = frequency / 16.0 * ramp + frequency * (1.0 - ramp);
        }
        let (sine, cosine) = (position as f32 * frequency).sin_cos();
        pairs[index * 2] = sine;
        pairs[index * 2 + 1] = cosine;
    }
    pairs
}

#[cfg(test)]
pub(super) fn rotate(row: &mut [f32], pairs: &[f32; 64]) {
    let start = row.len() - 64;
    for (values, &[sine, cosine]) in row[start..]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(pairs.as_chunks::<2>().0)
    {
        let [left, right] = *values;
        *values = [
            round(left * cosine - right * sine),
            round(left * sine + right * cosine),
        ];
    }
}

pub(super) struct Attention {
    pub(super) indexer: Option<indexer::Indexer>,
    pub(super) context: usize,
    pub(super) extent: usize,
    prepared_positions: usize,
    parallel: ParallelAttention,
    sink: DeviceBuffer,
    records: DeviceBuffer<u64>,
    query_gain: DeviceBuffer,
    key_gain: DeviceBuffer,
    keys: DeviceBuffer,
    compressed: DeviceBuffer,
    pairs: DeviceBuffer<u64>,
    compressor_gain: DeviceBuffer,
    pub(super) rotations: DeviceBuffer,
    addresses: DeviceBuffer<u64>,
}

impl Attention {
    pub(super) fn new(store: &mut Store, devices: Vec<i32>, context: usize) -> Result<Self> {
        let mut sink = DeviceBuffer::new(LAYERS * 64)?;
        let mut query_gain = DeviceBuffer::new(LAYERS * LATENT)?;
        let mut key_gain = DeviceBuffer::new(LAYERS * HEAD)?;
        for layer in 0..LAYERS {
            let data = store.weight_page(&format!("deepseek/layers/{layer}/attn/attn_sink"), 0)?;
            anyhow::ensure!(data.len() == 64 * 4, "attention sink length");
            sink.upload(layer * 64, bytemuck::cast_slice(data))?;
            let root = format!("layers/{layer}/attn");
            query_gain.upload(
                layer * LATENT,
                &vector(store, &format!("{root}/q_norm/weight"), LATENT)?,
            )?;
            key_gain.upload(
                layer * HEAD,
                &vector(store, &format!("{root}/kv_norm/weight"), HEAD)?,
            )?;
        }
        let mut compressor_gain = DeviceBuffer::new(SOURCES.len() * HEAD)?;
        for (index, layer) in SOURCES.iter().enumerate() {
            let path = format!("layers/{layer}/attn/compressor/norm/weight");
            compressor_gain.upload(index * HEAD, &vector(store, &path, HEAD)?)?;
        }
        let rotations = DeviceBuffer::new(context * 128)?;
        Ok(Self {
            context,
            extent: 0,
            prepared_positions: 0,
            indexer: (context > CONTEXT)
                .then(|| indexer::Indexer::new(1))
                .transpose()?,
            parallel: ParallelAttention::load(store, devices, LAYERS)?,
            sink,
            records: DeviceBuffer::mapped(2)?,
            query_gain,
            key_gain,
            keys: DeviceBuffer::new(HEAD)?,
            compressed: DeviceBuffer::new(HEAD)?,
            pairs: DeviceBuffer::mapped(1)?,
            compressor_gain,
            rotations,
            addresses: DeviceBuffer::new(HISTORY)?,
        })
    }

    pub(super) fn prepare(&mut self, blocks: &mut [TokenBlock<'_>]) -> Result<()> {
        let batch = blocks.iter().map(|block| block.tokens.len()).sum::<usize>();
        self.parallel.reserve(batch)?;
        if batch * HISTORY > self.addresses.size {
            self.addresses = DeviceBuffer::new(batch * HISTORY)?;
            if let Some(indexer) = &mut self.indexer {
                *indexer = indexer::Indexer::new(batch)?;
            }
            self.records = DeviceBuffer::mapped(batch * 2)?;
            self.keys = DeviceBuffer::new(batch * HEAD)?;
            self.compressed = DeviceBuffer::new(batch * HEAD)?;
            self.pairs = DeviceBuffer::mapped(batch)?;
        }
        let end = blocks
            .iter()
            .map(|block| block.positions().end)
            .max()
            .unwrap();
        anyhow::ensure!(
            end <= self.context,
            "attention position outside rotation table"
        );
        self.extent = end.next_power_of_two().max(CONTEXT).min(self.context);
        while self.prepared_positions < end {
            let stop = (self.prepared_positions + 4096).min(self.context);
            for compressed in [false, true] {
                let angles: Vec<_> = (self.prepared_positions..stop)
                    .map(|position| rotations(position, compressed))
                    .collect();
                self.rotations.upload(
                    (usize::from(compressed) * self.context + self.prepared_positions) * 64,
                    angles.as_flattened(),
                )?;
            }
            self.prepared_positions = stop;
        }
        measure!(
            "remote_history_read",
            self.parallel.remote_history_bytes(batch, blocks)
        );
        measure!("position_records", batch * 3 * size_of::<u64>());
        let mut pairs = self.pairs.host_mut(batch)?.iter_mut();
        let records = self.records.host_mut(batch * 2)?;
        let mut rows = records.as_chunks_mut::<2>().0.iter_mut();
        for block in blocks {
            let end = block.positions().end;
            let table = block
                .session
                .attention_table(end, &self.parallel.devices[1..])?;
            for position in block.positions() {
                *rows.next().unwrap() = [table, position as u64];
                *pairs.next().unwrap() = block.session.pair_address(position);
            }
        }
        Ok(())
    }

    pub(super) fn forward(
        &mut self,
        recording: &crate::storage::cuda_graph::Recording,
        work: &mut Workspace,
        projections: &Projections,
        layer: usize,
        batch: usize,
    ) -> Result<&DeviceBuffer> {
        measure!("attention");
        let root = format!("layers/{layer}/attn");
        let elements = batch * WIDTH;
        let count = batch.try_into()?;
        let rotations = self
            .rotations
            .address
            .wrapping_add(usize::from(layer >= 2) * self.context * 64);
        let sources = SOURCES.partition_point(|&first| first <= layer);
        let source = if sources == 0 {
            0
        } else {
            LAYERS + sources - 1
        };
        let write_compressed = SOURCES.contains(&layer);
        let ratio = if layer < 20 { 2 } else { 1 };
        let inputs = indexer::Inputs {
            projections,
            layer,
            batch,
            rotations,
            records: self.records.address,
            extent: self.extent,
            ratio,
            source: sources as i32 - 1,
        };
        if write_compressed {
            let path = format!("{root}/compressor");
            let index = sources - 1;
            if ratio == 2 {
                check(unsafe {
                    project_pair(
                        work.input.address,
                        projections.compressor_weight(&format!("{path}/wkv")),
                        projections.compressor_weight(&format!("{path}/wgate")),
                        self.pairs.address,
                        self.records.address,
                        count,
                        index as i32,
                    )
                })?;
            } else {
                projections.project(
                    &format!("{path}/wkv"),
                    &work.input,
                    &mut self.compressed,
                    elements,
                )?;
            }
            check(unsafe {
                pool_projection(
                    self.pairs.address,
                    self.records.address,
                    self.compressed.address,
                    count,
                    index as i32,
                )
            })?;
            check(unsafe {
                normalize_projection(
                    self.compressed.address,
                    self.compressor_gain.address.add(index * HEAD),
                    count,
                    HEAD as i32,
                )
            })?;
            if let Some(indexer) = &mut self.indexer {
                indexer.key(&inputs, &self.compressed)?;
            }
            check(unsafe {
                rotate_heads(
                    self.compressed.address,
                    rotations,
                    self.records.address,
                    count,
                    1,
                    1.0,
                    ratio - 1,
                )
            })?;
        }
        quantize(work, elements)?;
        projections.project(
            &format!("{root}/wkv"),
            &work.input,
            &mut self.keys,
            elements,
        )?;
        projections.project(
            &format!("{root}/wq_a"),
            &work.input,
            &mut self.parallel.latent,
            elements,
        )?;
        check(unsafe {
            normalize_projection(
                self.keys.address,
                self.key_gain.address.add(layer * HEAD),
                count,
                HEAD as i32,
            )
        })?;
        check(unsafe {
            rotate_heads(
                self.keys.address,
                rotations,
                self.records.address,
                count,
                1,
                1.0,
                0,
            )
        })?;
        check(unsafe {
            normalize_projection(
                self.parallel.latent.address,
                self.query_gain.address.add(layer * LATENT),
                count,
                LATENT as i32,
            )
        })?;
        if let Some(indexer) = &mut self.indexer
            && self.extent / ratio as usize > index::SELECTED_ROWS
            && index::LAYERS.contains(&layer)
        {
            indexer.query(&inputs, &work.output, &self.parallel.latent)?;
        }
        {
            measure!("cache_batch");
            check(unsafe {
                cache_shared(
                    self.records.address,
                    self.keys.address,
                    self.compressed.address,
                    self.addresses.address,
                    self.indexer
                        .as_ref()
                        .map_or(std::ptr::null(), |indexer| indexer.selected.address),
                    count,
                    layer as i32,
                    ratio,
                    source as i32,
                    write_compressed.into(),
                )
            })?;
        }
        self.parallel.forward(
            recording,
            Inputs {
                projections,
                layer,
                batch: count,
                rotations,
                records: self.records.address,
                history: self.addresses.address,
                sink: self.sink.address.wrapping_add(layer * 64),
            },
        )?;
        Ok(&self.parallel.output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rotation_matches_position_511() {
        for (compressed, expected) in [
            (
                false,
                [
                    [0.86328125, 0.5078125],
                    [-0.96484375, 0.265625],
                    [0.3515625, 0.9375],
                ],
            ),
            (
                true,
                [
                    [-0.28320313, 0.9609375],
                    [0.90625, 0.41992188],
                    [0.99609375, 0.0859375],
                ],
            ),
        ] {
            let mut row = [0.; HEAD];
            for index in (0..HEAD).step_by(2) {
                row[index] = 1.;
            }
            rotate(&mut row, &rotations(511, compressed));
            assert_eq!(row[446], 1.);
            for (index, pair) in [15, 18, 21].into_iter().zip(expected) {
                assert_eq!(row[448 + 2 * index..450 + 2 * index], pair);
            }
        }
    }

    #[test]
    fn device_projection_preparation_matches_host() -> Result<()> {
        let positions = [0, 1, 127, 128, 511, 65536, 1048575];
        let batch = positions.len();
        let mut values = DeviceBuffer::new(batch * 64 * HEAD)?;
        let mut gain = DeviceBuffer::new(LATENT)?;
        let mut angles = DeviceBuffer::new(CONTEXT * 64)?;
        let mut records = DeviceBuffer::mapped(batch * 2)?;
        for (sample, row) in records
            .host_mut(batch * 2)?
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .enumerate()
        {
            row[1] = sample as u64;
        }
        let samples = |count| {
            (0..count)
                .map(|index| round((index as f32 * 0.017).sin()))
                .collect::<Vec<_>>()
        };
        for width in [HEAD, LATENT] {
            let mut input = samples(batch * width);
            input[..width].fill(0.);
            let weight = samples(width);
            values.upload(0, &input)?;
            gain.upload(0, &weight)?;
            check(unsafe {
                normalize_projection(values.address, gain.address, batch as i32, width as i32)
            })?;
            for row in input.chunks_exact_mut(width) {
                normalize(row, &weight);
            }
            assert_eq!(values.download(input.len())?, input);
        }
        for (heads, direction) in [(1, 1.), (64, 1.), (64, -1.)] {
            let mut input = samples(batch * heads * HEAD);
            let mut pairs = positions.map(|position| rotations(position, heads == 64));
            values.upload(0, &input)?;
            angles.upload(0, pairs.as_flattened())?;
            check(unsafe {
                rotate_heads(
                    values.address,
                    angles.address,
                    records.address,
                    batch as i32,
                    heads as i32,
                    direction,
                    0,
                )
            })?;
            for (sample, rotations) in input.chunks_exact_mut(heads * HEAD).zip(&mut pairs) {
                for sine in rotations.iter_mut().step_by(2) {
                    *sine *= direction;
                }
                for row in sample.as_chunks_mut::<HEAD>().0 {
                    rotate(row, rotations);
                }
            }
            assert_eq!(values.download(input.len())?, input);
        }
        Ok(())
    }

    #[test]
    fn unfinished_pair_survives_session_reopen() -> Result<()> {
        use crate::storage::session::{Layout, Restoration, Session};
        let directory = tempfile::tempdir()?;
        let layout = Layout {
            layers: 1,
            stride: HEAD,
            restoration: Restoration::Checkpoint {
                resident_rows: CONTEXT,
                paired_width: PAIRED_WIDTH,
            },
        };
        let mut store = Store::open(directory.path())?;
        let mut session = Session::start(&mut store, "pair", &[12], 4, layout, true)?;
        let mut records = DeviceBuffer::<u64>::mapped(6)?;
        let mut pairs = DeviceBuffer::<u64>::mapped(3)?;
        let mut inputs = DeviceBuffer::new(3 * WIDTH)?;
        let mut weights = DeviceBuffer::new(HEAD * WIDTH)?;
        let mut gates = DeviceBuffer::new(HEAD * WIDTH)?;
        let mut matrix = vec![0.; HEAD * WIDTH];
        for row in matrix.as_chunks_mut::<WIDTH>().0 {
            row[0] = 1.;
        }
        weights.upload(0, &matrix)?;
        for row in matrix.as_chunks_mut::<WIDTH>().0 {
            row.swap(0, 1);
        }
        gates.upload(0, &matrix)?;
        let mut sample = vec![0.; 3 * WIDTH];
        sample[0] = 2.;
        sample[1] = 3f32.ln();
        sample[WIDTH] = 6.;
        sample[2 * WIDTH] = 11.;
        inputs.upload(0, &sample)?;
        for index in 0..3 {
            records.host_mut(6)?[index * 2 + 1] = index as u64;
            pairs.host_mut(3)?[index] = session.pair_address(index);
        }
        check(unsafe {
            project_pair(
                inputs.address,
                weights.address,
                gates.address,
                pairs.address,
                records.address,
                3,
                0,
            )
        })?;
        let output = DeviceBuffer::new(HEAD * 3)?;
        check(unsafe { pool_projection(pairs.address, records.address, output.address, 3, 0) })?;
        let result = output.download(HEAD * 3)?;
        assert_eq!(result[..HEAD], [0.; HEAD]);
        assert_eq!(result[HEAD..2 * HEAD], [3.; HEAD]);
        session.history.upload(0, 0, &[0.; HEAD])?;
        session.begin_verification();
        session.advance_device(&[12, 13, 14]);
        session.accept(1);
        session.commit(&mut store)?;
        let next = Session::start(&mut store, "pair", &[12, 13], 4, layout, true)?;
        assert_eq!(next.position(), 1);
        pairs.host_mut(1)?[0] = next.pair_address(1);
        records.host_mut(2)?[1] = 1;
        inputs.upload(0, &sample[WIDTH..2 * WIDTH])?;
        check(unsafe {
            project_pair(
                inputs.address,
                weights.address,
                gates.address,
                pairs.address,
                records.address,
                1,
                0,
            )
        })?;
        check(unsafe { pool_projection(pairs.address, records.address, output.address, 1, 0) })?;
        assert_eq!(output.download(HEAD)?, [3.; HEAD]);
        Ok(())
    }
}
