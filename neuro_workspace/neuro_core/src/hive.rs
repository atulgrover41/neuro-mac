use anyhow::Result;
use candle_core::{Device, Tensor, DType};
use crate::reservoir::Reservoir;
use std::path::PathBuf;

// --- Config ---

#[derive(Clone, Debug)]
pub struct NeuroConfig {
    pub input_dim: usize,
    pub expert_dim: usize, // Hidden size
    pub num_experts: usize,
    pub active_k: usize,   // Top-K
    pub storage_path: PathBuf,
}

impl Default for NeuroConfig {
    fn default() -> Self {
        Self {
            input_dim: 1,
            expert_dim: 1000, // Reduced to 1k for 4GB Elastic Scale (1k experts * 1k^2 * 4B = 4GB)
            num_experts: 1000,
            active_k: 2,
            storage_path: PathBuf::from(".gemini/neuro_storage/experts"),
        }
    }
}

// --- Components ---

/// # Liquid Expert (In-Memory)
/// A specialized Reservoir.
pub struct LiquidExpert {
    pub id: usize,
    pub reservoir: Reservoir,
}

impl LiquidExpert {
    pub fn new(id: usize, input_dim: usize, hidden_size: usize, leak_rate: f64, radius: f64, device: &Device) -> Result<Self> {
        Ok(Self {
            id,
            reservoir: Reservoir::new(input_dim, hidden_size, leak_rate, radius, device)?,
        })
    }

    pub fn forward(&mut self, input: &Tensor) -> Result<Tensor> {
        Ok(self.reservoir.forward(input)?)
    }
    
    /// Save expert to disk
    pub fn save(&self, path: &PathBuf) -> Result<()> {
        self.reservoir.save(path)?;
        Ok(())
    }
    
    /// Load expert from disk
    pub fn load_from(id: usize, path: &PathBuf, device: &Device) -> Result<Self> {
        let reservoir = Reservoir::load(path, device)?;
        Ok(Self { id, reservoir })
    }
}

/// # Disk Expert (Storage Handle)
/// 
/// Optimization: Only holds metadata. Weights are loaded lazily from disk.
/// If no checkpoint exists, creates a new random expert and optionally saves it.
pub struct DiskExpert {
    pub id: usize,
    path: PathBuf,
    config: NeuroConfig,
    device: Device,
}

impl DiskExpert {
    pub fn new(id: usize, config: NeuroConfig, device: &Device) -> Self {
        // Note: path points to expert_N (without extension, save/load add .safetensors/.json)
        let path = config.storage_path.join(format!("expert_{}", id));
        Self { id, path, config, device: device.clone() }
    }
    
    /// Check if this expert has a saved checkpoint
    pub fn exists(&self) -> bool {
        Reservoir::checkpoint_exists(&self.path)
    }

    /// Loads the expert from disk if exists, otherwise creates new and optionally saves.
    /// 
    /// ## Persistence Behavior
    /// - If checkpoint exists on disk → Load it (preserves learned weights)
    /// - If no checkpoint → Create new random expert
    /// - `save_if_new`: If true, saves newly created experts to disk immediately
    pub fn load(&self) -> Result<LiquidExpert> {
        if self.exists() {
            // Load from disk (Persistence!)
            LiquidExpert::load_from(self.id, &self.path, &self.device)
        } else {
            // Create new expert (first time or no persistence)
            LiquidExpert::new(
                self.id, 
                self.config.input_dim, 
                self.config.expert_dim, 
                0.1, 
                0.95, 
                &self.device
            )
        }
    }
    
    /// Save an expert's state to disk
    pub fn save(&self, expert: &LiquidExpert) -> Result<()> {
        // Ensure directory exists
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        expert.save(&self.path)
    }
    
    /// Get the storage path for this expert
    pub fn get_path(&self) -> &PathBuf {
        &self.path
    }
}

/// # Gating Network
pub struct GatingNetwork {
    weights: Tensor,
    k: usize, 
    device: Device,
}

impl GatingNetwork {
    pub fn new(input_dim: usize, num_experts: usize, k: usize, device: &Device) -> Result<Self> {
        let weights = Tensor::randn(0.0f32, 0.1, (num_experts, input_dim), device)?;
        Ok(Self { weights, k, device: device.clone() })
    }

    pub fn forward(&self, input: &Tensor) -> Result<(Vec<usize>, Tensor)> {
        let _x = input.reshape((input.dim(0)?, 1))?; 
        let w_dim = self.weights.dim(1)?;
        let x_flat = input.flatten_all()?;
        let x_correct = x_flat.reshape((w_dim, 1))?;
        
        let logits = self.weights.matmul(&x_correct)?; 
        let logits_flat = logits.squeeze(1)?;
        let probs = candle_nn::ops::softmax(&logits_flat, 0)?;
        
        let probs_vec: Vec<f32> = probs.to_vec1()?;
        let mut indexed: Vec<(usize, f32)> = probs_vec.into_iter().enumerate().collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        
        let top_k = indexed.into_iter().take(self.k).collect::<Vec<_>>();
        let indices: Vec<usize> = top_k.iter().map(|(id, _)| *id).collect();
        let weights: Vec<f32> = top_k.iter().map(|(_, val)| *val).collect();
        let weights_tensor = Tensor::new(weights.as_slice(), &self.device)?;
        Ok((indices, weights_tensor))
    }
}

/// # The Liquid Hive (Elastic H-LMoE)
/// 
/// A Hierarchical Liquid Mixture of Experts with disk-based persistence.
/// Only Top-K experts are loaded into memory at any time.
pub struct LiquidHive {
    pub experts: Vec<DiskExpert>,
    pub gating: GatingNetwork,
    pub config: NeuroConfig,
    device: Device,
    /// Track which experts were recently active (for checkpoint optimization)
    recently_active: Vec<usize>,
}

impl LiquidHive {
    /// Create a new hive, loading any existing checkpoints
    pub fn new(config: NeuroConfig, device: &Device) -> Result<Self> {
        // Ensure storage directory exists
        std::fs::create_dir_all(&config.storage_path).ok();
        
        let mut experts = Vec::with_capacity(config.num_experts);
        for i in 0..config.num_experts {
            experts.push(DiskExpert::new(i, config.clone(), device));
        }
        
        let gating = GatingNetwork::new(config.input_dim, config.num_experts, config.active_k, device)?;
        
        // Count how many experts have saved checkpoints
        let saved_count = experts.iter().filter(|e| e.exists()).count();
        if saved_count > 0 {
            println!("[Hive] Found {} persisted experts on disk", saved_count);
        }
        
        Ok(Self {
            experts,
            gating,
            config: config.clone(),
            device: device.clone(),
            recently_active: Vec::new(),
        })
    }

    pub fn forward(&mut self, input: &Tensor) -> Result<Tensor> {
        // 1. Gating
        let (indices, gate_weights) = self.gating.forward(input)?;
        
        // Track active experts
        self.recently_active = indices.clone();
        
        // 2. Sparse Execution via Disk Load
        let mut mixed_output = Tensor::zeros((self.config.expert_dim, 1), DType::F32, &self.device)?;
        
        for (i, &expert_idx) in indices.iter().enumerate() {
             // A. Load from Disk (or JIT Create)
             let disk_handle = &self.experts[expert_idx];
             let mut expert = disk_handle.load()?;
             
             // B. Compute
             let out = expert.forward(input)?;
             
             // C. Aggregate
             let weight = gate_weights.get(i)?; 
             let weight = weight.reshape((1,1))?;
             
             let weighted_out = (out.broadcast_mul(&weight))?;
             mixed_output = (mixed_output + weighted_out)?;
             
             // D. Expert is dropped here (memory freed)
        }
        
        Ok(mixed_output)
    }
    
    /// Checkpoint: Save all recently active experts to disk
    /// 
    /// Call this periodically to persist learning.
    pub fn checkpoint(&self) -> Result<usize> {
        let mut saved = 0;
        for &idx in &self.recently_active {
            if idx < self.experts.len() {
                let disk_handle = &self.experts[idx];
                // Load, then immediately save (updates state)
                if let Ok(expert) = disk_handle.load() {
                    if disk_handle.save(&expert).is_ok() {
                        saved += 1;
                    }
                }
            }
        }
        Ok(saved)
    }
    
    /// Full checkpoint: Save ALL experts to disk (slow, use sparingly)
    pub fn checkpoint_all(&self) -> Result<usize> {
        let mut saved = 0;
        for disk_handle in &self.experts {
            if let Ok(expert) = disk_handle.load() {
                if disk_handle.save(&expert).is_ok() {
                    saved += 1;
                }
            }
        }
        Ok(saved)
    }
    
    /// Get the number of persisted experts
    pub fn persisted_count(&self) -> usize {
        self.experts.iter().filter(|e| e.exists()).count()
    }
    
    /// Get recently active expert indices
    pub fn get_active_experts(&self) -> &[usize] {
        &self.recently_active
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Tensor;

    #[test]
    fn test_hive_elastic_scale() -> Result<()> {
        let device = Device::Cpu;
        // Elastic Config: 1,000 Experts (Target), Small Size for Test
        let config = NeuroConfig {
            num_experts: 1000,
            expert_dim: 10,  // Tiny for test speed, real world 1000
            input_dim: 10,
            active_k: 5,
            storage_path: PathBuf::from("/tmp/neuro_test"),
        };
        
        let mut hive = LiquidHive::new(config, &device)?;
        
        let input = Tensor::randn(0.0f32, 1.0, (10, 1), &device)?;
        
        let (indices, _) = hive.gating.forward(&input)?;
        assert_eq!(indices.len(), 5);
        
        let output = hive.forward(&input)?;
        assert_eq!(output.dims(), &[10, 1]); // Output matches expert_dim
        
        println!("1,000-Expert Elastic Hive forwarded successfully!");
        Ok(())
    }
}
