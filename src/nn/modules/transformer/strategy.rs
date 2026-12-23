use super::deepseek;
use crate::nn::linear::float8::GRAPH as PROJECTIONS;
use crate::storage::{Store, cluster, cuda_memory};
use anyhow::{Result, ensure};
use std::fs::File;

pub(super) struct Strategy {
    _guard: File,
    node: String,
    family: &'static str,
    pub(super) devices: Vec<i32>,
    context: usize,
    pub(super) projection_minimum: i32,
}

impl Strategy {
    pub(super) fn select(
        store: &mut Store,
        family: &'static str,
        devices: Vec<i32>,
        context: usize,
    ) -> Result<Self> {
        let mut private = store.private_plan()?;
        let plan = private.as_mut().unwrap_or(store);
        let guard = plan.lock("strategy")?;
        let node = cluster::probe(plan)?;
        let root = format!("/cluster/nodes/{node}");
        let projection_minimum = Self::placement(plan, &root, &devices)?;
        cuda_memory::select(devices[0])?;
        Ok(Self {
            _guard: guard,
            node,
            family,
            devices,
            context,
            projection_minimum,
        })
    }

    fn placement(store: &mut Store, root: &str, devices: &[i32]) -> Result<i32> {
        let count = store.scalar::<i32>(&format!("{root}/device_count"))?;
        ensure!(
            !devices.is_empty() && devices.iter().all(|ordinal| (0..count).contains(ordinal)),
            "model placement outside {root}"
        );
        let mut eight_sm80 = devices.len() == 8;
        for &device in devices {
            let path = format!("{root}/devices/{device}");
            eight_sm80 &= store.scalar::<i32>(&format!("{path}/compute/capability"))? == 80;
            for peer in devices.iter().filter(|&&peer| peer != device) {
                ensure!(
                    store.scalar::<bool>(&format!(
                        "{root}/topology/{device}/{peer}/direct_access"
                    ))?,
                    "model shards require direct access from GPU {device} to GPU {peer} on {root}"
                );
            }
        }
        Ok(if eight_sm80 { 64 } else { 0 })
    }

    pub(super) fn publish(self, store: &mut Store) -> Result<()> {
        let mut private = store.private_plan()?;
        let plan = private.as_mut().unwrap_or(store);
        let _guard = plan.lock("inference")?;
        let node = self.node;
        let family = self.family;
        let root = format!("/strategy/nodes/{node}/{family}");
        let ranks = &self.devices;
        let communication = if ranks.len() == 1 {
            "local"
        } else {
            "direct_all_to_all"
        };
        let mut kernels = Vec::new();
        for &device in ranks {
            let path = format!("/cluster/nodes/{node}/devices/{device}");
            let identity = plan.text(&format!("{path}/pci/address"))?;
            let source = format!("/device/cuda/{identity}/kernels/plan");
            ensure!(
                plan.text(&format!("{source}/family"))? == family,
                "kernel family mismatch"
            );
            let image = plan.text(&format!("{source}/image"))?.to_owned();
            let execution = plan.text(&format!("{source}/execution"))?.to_owned();
            plan.put_text(&format!("{root}/kernels/{device}/image"), &image)?;
            plan.put_text(&format!("{root}/kernels/{device}/execution"), &execution)?;
            kernels.push(format!("{image}/{execution}"));
        }
        let mut details = format!(
            "node={node} family={family} context={} devices={ranks:?} communication={communication} kernels={kernels:?}",
            self.context
        );
        plan.put(&format!("{root}/context"), self.context)?;
        plan.put_slice(&format!("{root}/devices"), ranks)?;
        plan.put_text(&format!("{root}/communication"), communication)?;

        if family == "deepseek_v41" {
            let projections = plan
                .array::<u8>(&format!("{PROJECTIONS}/multiply/float16/e8m7"))?
                .to_vec();
            plan.put_slice(
                &format!("{root}/projections/float8/e4m3/float16/e8m7/tiles"),
                &projections,
            )?;
            details.push_str(&format!(" projection_tiles_float16_e8m7={projections:?}"));
            let experts = deepseek::experts::COUNT / ranks.len();
            plan.put(&format!("{root}/experts/per_device"), experts)?;
            details.push_str(&format!(" experts_per_device={experts}"));
            for key in [
                &format!("{PROJECTIONS}/tensor_core/minimum_batch"),
                &format!("{PROJECTIONS}/shapes/count"),
                deepseek::experts::ROUTED_PLAN,
                deepseek::experts::ROUTED_WIDE_PLAN,
                deepseek::INDEX_MATRIX_PLAN,
                deepseek::HISTORY_MATRIX_PLAN,
                deepseek::PRIMARY_HISTORY_PLAN,
                deepseek::OWNER_HISTORY_PLAN,
                deepseek::REPLICATED_HISTORY_PLAN,
                deepseek::REQUEST_HISTORY_PLAN,
                deepseek::INDEX_PARALLEL_PLAN,
                deepseek::REPLAY_ROWS,
                deepseek::SINGLE_SCORE_ROWS,
            ] {
                let name = key.strip_prefix("/execution/graphs/").unwrap();
                let value = plan.scalar::<u32>(key)?;
                plan.put(&format!("{root}/{name}"), value)?;
                details.push_str(&format!(" {name}={value}"));
            }
        }
        plan.put(&format!("{root}/ready"), true)?;
        eprintln!("strategy {details}");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placement_requires_every_directed_link() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        let root = "/cluster/nodes/first";
        store.put(&format!("{root}/device_count"), 8i32)?;
        let ranks = [7, 1, 5, 3, 6, 0, 4, 2];
        for device in ranks {
            store.put(
                &format!("{root}/devices/{device}/compute/capability"),
                80i32,
            )?;
            for peer in ranks.into_iter().filter(|&peer| peer != device) {
                store.put(
                    &format!("{root}/topology/{device}/{peer}/direct_access"),
                    true,
                )?;
            }
        }
        assert_eq!(Strategy::placement(&mut store, root, &ranks)?, 64);
        store.put(&format!("{root}/devices/2/compute/capability"), 75i32)?;
        assert_eq!(Strategy::placement(&mut store, root, &ranks)?, 0);
        store.put(&format!("{root}/topology/6/1/direct_access"), false)?;
        assert!(
            Strategy::placement(&mut store, root, &ranks)
                .unwrap_err()
                .to_string()
                .contains("6 to GPU 1")
        );
        assert_eq!(Strategy::placement(&mut store, root, &[1])?, 0);
        assert!(Strategy::placement(&mut store, root, &[8]).is_err());
        Ok(())
    }
}
