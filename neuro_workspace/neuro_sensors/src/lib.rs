pub mod vision;
pub mod proprioception;
pub mod audio;

pub use image; // Re-export for version consistency

// Re-export main types
pub use audio::{AudioCortex, AudioConfig};
pub use proprioception::Proprioception;

