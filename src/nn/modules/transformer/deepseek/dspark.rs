mod loader;
pub use loader::publish;

use super::{
    experts::{INTERMEDIATE, WIDTH},
    projection::VOCABULARY,
};
const LAYERS: usize = 3;
const RANK: usize = 256;
const EXPERTS: usize = 128;
