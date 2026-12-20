#[cfg(feature = "inference-profile")]
mod inference_profile;

macro_rules! measure {
    ($name:literal) => {
        measure!($name, 0);
    };
    ($name:literal, $bytes:expr) => {
        #[cfg(feature = "inference-profile")]
        let _measurement = crate::inference_profile::Measurement::start($name, $bytes);
    };
}

pub mod catalog;
pub mod inference;
mod modelloader;
pub mod nn;
mod rwkernel;
pub mod service;
pub mod storage;
mod weight;
