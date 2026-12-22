use super::{Store, cuda_memory};
use anyhow::{Result, ensure};
use std::ffi::{CStr, c_char};

unsafe extern "C" {
    fn cuInit(flags: u32) -> i32;
    fn cuDeviceGet(device: *mut i32, ordinal: i32) -> i32;
    fn cuDeviceGetName(name: *mut c_char, length: i32, device: i32) -> i32;
    fn cuDeviceGetUuid_v2(identity: *mut [u8; 16], device: i32) -> i32;
    fn cuDeviceTotalMem_v2(bytes: *mut usize, device: i32) -> i32;
    fn cudaDeviceGetP2PAttribute(value: *mut i32, attribute: i32, source: i32, target: i32) -> i32;
}

fn driver(status: i32) -> Result<()> {
    ensure!(status == 0, "CUDA inventory returned {status}");
    Ok(())
}

fn hostname() -> Result<String> {
    let mut name = [0; 256];
    ensure!(
        unsafe { libc::gethostname(name.as_mut_ptr(), name.len()) } == 0,
        "gethostname failed"
    );
    let name = unsafe { CStr::from_ptr(name.as_ptr()) }.to_str()?;
    ensure!(
        !name.is_empty()
            && name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte)),
        "invalid node name"
    );
    Ok(name.into())
}

fn device(store: &mut Store, root: &str, ordinal: i32, count: i32) -> Result<()> {
    let mut device = 0;
    let mut name = [0; 256];
    let mut identity = [0; 16];
    let mut bytes = 0;
    unsafe {
        driver(cuDeviceGet(&mut device, ordinal))?;
        driver(cuDeviceGetName(
            name.as_mut_ptr(),
            name.len() as i32,
            device,
        ))?;
        driver(cuDeviceGetUuid_v2(&mut identity, device))?;
        driver(cuDeviceTotalMem_v2(&mut bytes, device))?;
    }
    let path = format!("{root}/devices/{ordinal}");
    store.put_text(
        &format!("{path}/name"),
        unsafe { CStr::from_ptr(name.as_ptr()) }.to_str()?,
    )?;
    store.put_slice(&format!("{path}/uuid"), &identity)?;
    store.put(&format!("{path}/memory/bytes"), bytes)?;
    let bus = cuda_memory::identity(ordinal)?;
    store.put_text(&format!("{path}/pci/address"), &bus)?;
    let directory = std::path::Path::new("/sys/bus/pci/devices").join(bus);
    if directory.is_dir() {
        store.put_text(
            &format!("{path}/pci/path"),
            directory.canonicalize()?.to_str().unwrap(),
        )?;
        for field in [
            "numa_node",
            "local_cpulist",
            "max_link_width",
            "max_link_speed",
        ] {
            let file = directory.join(field);
            if file.is_file() {
                let key = format!("{path}/pci/{field}");
                let value = std::fs::read_to_string(file)?;
                match field {
                    "numa_node" | "max_link_width" => {
                        store.put(&key, value.trim().parse::<i32>()?)?
                    }
                    _ => store.put_text(&key, value.trim())?,
                }
            }
        }
    }
    store.put(
        &format!("{path}/compute/capability"),
        cuda_memory::compute_capability(ordinal)?,
    )?;
    for (key, attribute) in [
        ("compute/multiprocessors", 16),
        ("compute/clock_kilohertz", 13),
        ("memory/clock_kilohertz", 36),
        ("memory/bus_bits", 37),
        ("memory/level_two_cache_bytes", 38),
        ("memory/shared_bytes_per_multiprocessor", 81),
    ] {
        store.put(
            &format!("{path}/{key}"),
            cuda_memory::attribute(ordinal, attribute)?,
        )?;
    }
    for peer in (0..count).filter(|&peer| peer != ordinal) {
        let link = format!("{root}/topology/{ordinal}/{peer}");
        let direct = cuda_memory::direct_access(ordinal, peer)?;
        store.put(&format!("{link}/direct_access"), direct)?;
        if direct {
            let mut rank = 0;
            let mut atomic = 0;
            unsafe {
                cuda_memory::check(cudaDeviceGetP2PAttribute(&mut rank, 1, ordinal, peer))?;
                cuda_memory::check(cudaDeviceGetP2PAttribute(&mut atomic, 3, ordinal, peer))?;
            }
            store.put(&format!("{link}/performance_rank"), rank)?;
            store.put(&format!("{link}/native_atomics"), atomic != 0)?;
        }
    }
    Ok(())
}

pub fn record(store: &mut Store) -> Result<String> {
    let _guard = store.lock("strategy")?;
    probe(store)
}

pub(crate) fn probe(store: &mut Store) -> Result<String> {
    let node = hostname()?;
    let root = format!("/cluster/nodes/{node}");
    driver(unsafe { cuInit(0) })?;
    let count = i32::try_from(cuda_memory::device_count()?)?;
    ensure!(count > 0, "no visible CUDA devices");
    reset_node(store, &node)?;
    for ordinal in 0..count {
        device(store, &root, ordinal, count)?;
    }
    store.put(&format!("{root}/device_count"), count)?;
    Ok(node)
}

fn reset_node(store: &mut Store, node: &str) -> Result<()> {
    for plane in ["strategy", "cluster"] {
        let path = format!("/{plane}/nodes/{node}/");
        if store.has_children(&path)? {
            store.erase_tree(&path)?;
        }
    }
    Ok(())
}

pub fn merge(store: &mut Store, source: &mut Store) -> Result<()> {
    let _guard = store.lock("strategy")?;
    let _source = source.try_lock("strategy")?;
    let nodes = source.children("/cluster/nodes/")?;
    ensure!(!nodes.is_empty(), "empty cluster inventory");
    for root in nodes {
        let count = format!("{root}device_count");
        let devices = source.scalar::<i32>(&count)?;
        let node = root
            .strip_prefix("/cluster/nodes/")
            .unwrap()
            .trim_end_matches('/');
        reset_node(store, node)?;
        let mut directories = vec![root];
        while let Some(directory) = directories.pop() {
            for path in source.children(&directory)? {
                if path.ends_with('/') {
                    directories.push(path);
                } else if path != count {
                    let kind = source.langtype(&path)?.to_owned();
                    store.write_typed(&path, source.read(&path)?, &kind)?;
                }
            }
        }
        store.put(&count, devices)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merging_inventory_preserves_nodes_and_types() -> Result<()> {
        let local = tempfile::tempdir()?;
        let remote = tempfile::tempdir()?;
        let mut target = Store::open(local.path())?;
        let mut source = Store::open(remote.path())?;
        let peers = "/cluster/nodes/other/topology/0/1/direct_access";
        let devices = "/cluster/nodes/other/device_count";
        target.put("/cluster/nodes/local/device_count", 1i32)?;
        source.put(devices, 2i32)?;
        source.put(peers, true)?;
        source.put_text("/model/name", "separate")?;
        merge(&mut target, &mut source)?;
        assert!(target.scalar::<bool>(peers)?);
        assert!(!target.contains("/model/name")?);
        reset_node(&mut source, "other")?;
        source.put(devices, 1i32)?;
        let previous = "/strategy/nodes/other/deepseek_v41/ready";
        target.put(previous, true)?;
        merge(&mut target, &mut source)?;
        assert!(!target.contains(previous)?);
        assert!(!target.contains(peers)?);
        assert_eq!(target.children("/cluster/nodes/")?.len(), 2);
        assert_eq!(target.scalar::<i32>(devices)?, 1);
        Ok(())
    }
}
