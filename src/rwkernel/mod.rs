mod bindings;

use crate::storage::{Store, cuda_memory};
use anyhow::{Result, bail, ensure};
pub(crate) use bindings::*;
use std::{
    cell::Cell,
    ffi::{CStr, CString, c_char, c_void},
    path::{Path, PathBuf},
    sync::OnceLock,
};

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(file: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
    fn dlclose(library: *mut c_void) -> i32;
}

struct Library(usize);

impl Library {
    fn open(path: &Path) -> Result<Self> {
        use crate::nn::modules::transformer::deepseek::index::INDEXED_LAYOUT;
        const RESOLVE_NOW: i32 = 2;
        let name = CString::new(path.as_os_str().as_encoded_bytes())?;
        let handle = unsafe { dlopen(name.as_ptr(), RESOLVE_NOW) };
        ensure!(
            !handle.is_null(),
            "{}",
            unsafe { CStr::from_ptr(dlerror()) }.to_string_lossy()
        );
        let library = Self(handle as usize);
        library.symbol(INDEXED_LAYOUT)?;
        Ok(library)
    }

    fn symbol(&self, name: &'static str) -> Result<*mut c_void> {
        let address = unsafe { dlsym(self.0 as *mut c_void, name.as_ptr().cast()) };
        ensure!(!address.is_null(), "missing kernel {name}");
        Ok(address)
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        unsafe {
            dlclose(self.0 as *mut c_void);
        }
    }
}

struct DeviceKernels {
    #[cfg(feature = "inference-profile")]
    direct_attention_alignment: usize,
    _library: Library,
    bindings: Bindings,
    target: i32,
}

fn resolve<T>(
    directory: &Path,
    capability: i32,
    mut load: impl FnMut(i32, &Path) -> Result<T>,
) -> Result<T> {
    let mut targets = Vec::new();
    for entry in directory.read_dir()? {
        let path = entry?.path();
        let library = path.join("libinference.so");
        if let Some(target) = path
            .file_name()
            .and_then(|name| name.to_str())
            .and_then(|name| name.strip_prefix("sm"))
            .and_then(|number| number.parse::<i32>().ok())
            && target <= capability
            && library.is_file()
        {
            targets.push((target, library));
        }
    }
    targets.sort_unstable();
    let mut errors = Vec::new();
    for (target, path) in targets.into_iter().rev() {
        match load(target, &path) {
            Ok(plan) => return Ok(plan),
            Err(error) => errors.push(format!("sm{target} {error:#}")),
        }
    }
    bail!(
        "no compatible kernel image for sm{capability} in {} {errors:?}",
        directory.display()
    )
}

impl DeviceKernels {
    fn supports_bfloat16(&self) -> bool {
        self.target >= 80
    }

    fn open(device: i32) -> Result<Self> {
        let capability = cuda_memory::compute_capability(device)?;
        let directory = std::env::var_os("DEEPX_INFER_KERNEL_DIRECTORY")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("target/rwkernel"));
        resolve(&directory, capability, |target, path| {
            let library = Library::open(path)?;
            cuda_memory::initialize()?;
            Ok(Self {
                bindings: Bindings::load(&library)?,
                #[cfg(feature = "inference-profile")]
                direct_attention_alignment: unsafe {
                    *library
                        .symbol("direct_attention_alignment\0")?
                        .cast::<i32>() as usize
                },
                _library: library,
                target,
            })
        })
    }
}

thread_local! {
    static SELECTED: Cell<Option<i32>> = const { Cell::new(None) };
}

pub(crate) fn select(device: i32) {
    SELECTED.set(Some(device));
}

type Loaded<T> = OnceLock<Result<T, String>>;

fn initialize<T>(slot: &Loaded<T>, load: impl FnOnce() -> Result<T>) -> Result<&T> {
    slot.get_or_init(|| load().map_err(|error| format!("{error:#}")))
        .as_ref()
        .map_err(|error| anyhow::anyhow!("{error}"))
}

fn device_kernels() -> Result<&'static DeviceKernels> {
    static TABLES: Loaded<Vec<Loaded<DeviceKernels>>> = OnceLock::new();
    let device = match SELECTED.get() {
        Some(device) => device,
        None => {
            let device = cuda_memory::current_device()?;
            select(device);
            device
        }
    };
    let tables = initialize(&TABLES, || {
        Ok((0..cuda_memory::device_count()?)
            .map(|_| OnceLock::new())
            .collect())
    })?;
    initialize(&tables[device as usize], || DeviceKernels::open(device))
}

fn active() -> &'static DeviceKernels {
    device_kernels().expect("kernel bindings")
}

#[cfg(feature = "inference-profile")]
pub(crate) fn direct_attention_alignment() -> usize {
    active().direct_attention_alignment
}

pub(crate) fn attention_supports_bfloat16(devices: &[i32]) -> Result<bool> {
    let image = device_kernels()?;
    for &device in devices {
        if !cuda_memory::on_device(device, || Ok(device_kernels()?.target == image.target))? {
            return Ok(false);
        }
    }
    Ok(image.supports_bfloat16())
}

pub(crate) fn prepare_attention_kernels(devices: &[i32], index: bool, history: bool) -> Result<()> {
    let image = device_kernels()?;
    ensure!(
        !(index || history) || image.supports_bfloat16(),
        "float16/e8m7 attention matrices require sm80 or later"
    );
    for &device in devices {
        cuda_memory::on_device(device, || {
            let kernels = device_kernels()?;
            ensure!(
                kernels.target == image.target,
                "parallel attention requires the same kernel image on every device"
            );
            if history {
                cuda_memory::check(unsafe { prepare_history_matrix() })?;
            }
            Ok(())
        })?;
    }
    Ok(())
}

pub(crate) struct KernelPlan {
    pub identity: String,
    pub capability: i32,
    family: &'static str,
    execution: &'static str,
    kernels: &'static DeviceKernels,
}

impl KernelPlan {
    pub(crate) fn bind(family: &'static str, device: i32) -> Result<Self> {
        cuda_memory::select(device)?;
        let kernels = device_kernels()?;
        let capability = cuda_memory::compute_capability(device)?;
        let enabled = |name: &str| std::env::var(name).is_ok_and(|value| value == "1");
        let execution = match kernels.target {
            _ if enabled("CUDA_FORCE_PTX_JIT") || enabled("CUDA_FORCE_JIT") => "ptx",
            target if target == capability => "native",
            target if target / 10 == capability / 10 => "compatible",
            _ => "ptx",
        };
        ensure!(
            execution != "ptx" || !(enabled("CUDA_DISABLE_PTX_JIT") || enabled("CUDA_DISABLE_JIT")),
            "PTX compilation disabled for sm{capability}"
        );
        Ok(Self {
            identity: cuda_memory::identity(device)?,
            capability,
            family,
            execution,
            kernels,
        })
    }

    pub(crate) fn supports_bfloat16(&self) -> bool {
        self.kernels.supports_bfloat16()
    }

    pub(crate) fn publish(&self, store: &mut Store) -> Result<()> {
        let prefix = format!("/device/cuda/{}/kernels/plan", self.identity);
        for (key, value) in [
            ("family", self.family.to_owned()),
            ("architecture", format!("sm{}", self.capability)),
            ("image", format!("sm{}", self.kernels.target)),
            ("execution", self.execution.to_owned()),
        ] {
            store.put_text(&format!("{prefix}/{key}"), &value)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_order() -> Result<()> {
        let directory = tempfile::tempdir()?;
        for target in [75, 80, 90, 100] {
            let path = directory.path().join(format!("sm{target}"));
            std::fs::create_dir(&path)?;
            std::fs::write(path.join("libinference.so"), [])?;
        }
        for (device, image) in [
            (75, 75),
            (80, 80),
            (86, 80),
            (89, 80),
            (90, 90),
            (100, 100),
            (120, 100),
        ] {
            assert_eq!(
                resolve(directory.path(), device, |target, _| Ok(target))?,
                image
            );
        }
        assert!(resolve(directory.path(), 70, |target, _| Ok(target)).is_err());
        let mut attempted = vec![];
        let selected = resolve(directory.path(), 90, |target, _| {
            attempted.push(target);
            ensure!(target != 90, "missing kernel");
            Ok(target)
        })?;
        assert_eq!(selected, 80);
        assert_eq!(attempted, [90, 80]);
        Ok(())
    }
}
