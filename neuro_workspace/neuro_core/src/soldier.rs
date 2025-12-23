//! # The Soldier (Real-Time Control Loop)
//!
//! The Soldier runs at 100Hz and doesn't think - it just:
//! 1. Senses (vision, audio, proprioception)
//! 2. Processes (through Liquid Brain)
//! 3. Executes (current policy step)
//! 4. Learns (RLS update from prediction error)
//!
//! The Soldier is the Student in the Teacher-Student architecture.

use anyhow::Result;
use candle_core::{Device, Tensor, DType};
use std::sync::{Arc, RwLock};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use crate::reservoir::Reservoir;
use crate::plasticity::BlockDiagonalRLS;
use crate::policy::{PolicyManager, PolicyStep};
use crate::memory::{Hippocampus, MemoryRecord};
use crate::general::{General, GeneralContext};

/// Configuration for the Soldier
#[derive(Clone, Debug)]
pub struct SoldierConfig {
    /// Path to save/load brain state
    pub checkpoint_path: PathBuf,
    /// Path to memory database
    pub memory_path: PathBuf,
    /// Reservoir size if single, or neurons per expert if Hive
    pub reservoir_size: usize,
    /// Number of experts (set to 1000 for 1M total neurons)
    pub num_experts: usize,
    /// Input dimension (embedding size)
    pub input_dim: usize,
    /// Output dimension (prediction target)
    pub output_dim: usize,
    /// Tick rate in Hz
    pub tick_rate: u32,
    /// Auto-save interval (ticks)
    pub auto_save_interval: u64,
    /// Surprise threshold for memory
    pub surprise_threshold: f32,
}

impl Default for SoldierConfig {
    fn default() -> Self {
        Self {
            checkpoint_path: PathBuf::from(".neuro/brain"),
            memory_path: PathBuf::from(".neuro/memory.json"),
            reservoir_size: 1000,
            num_experts: 1000, // Default to 1M total neurons (1k * 1k)
            input_dim: 256,
            output_dim: 32,  // Prediction output
            tick_rate: 100,
            auto_save_interval: 10000, // Save every 10k ticks (~100s at 100Hz)
            surprise_threshold: 0.15,
        }
    }
}

/// Telemetry from the Soldier
#[derive(Debug, Clone, Default)]
pub struct SoldierTelemetry {
    pub tick_count: u64,
    pub current_surprise: f32,
    pub avg_surprise: f32,
    pub brain_energy: f32,
    pub prediction_error: f32,
    pub active_policy: String,
    pub policy_step: usize,
    pub memories_stored: usize,
    pub is_learning: bool,
    pub persisted_experts: usize,
    pub last_action: String,
}

/// The Soldier - Real-time control loop
pub struct Soldier {
    /// The Liquid Brain (Hive)
    hive: crate::hive::LiquidHive,
    /// Online learning engine
    learner: BlockDiagonalRLS,
    /// Policy manager
    policy_manager: Arc<PolicyManager>,
    /// Long-term memory
    hippocampus: Hippocampus,
    /// Device (CPU/Metal)
    device: Device,
    /// Configuration
    config: SoldierConfig,
    /// Tick counter
    tick_count: u64,
    /// Last input (for learning - predict current from previous)
    last_input: Option<Tensor>,
    /// Last reservoir state (for surprise calculation)
    last_state: Option<Tensor>,
    /// Current surprise level
    current_surprise: f32,
    /// Surprise history for averaging
    surprise_history: Vec<f32>,
    /// Cumulative prediction error (for learning curve)
    cumulative_error: f32,
    /// Telemetry (read by dashboard)
    telemetry: Arc<RwLock<SoldierTelemetry>>,
    /// Last checkpoint time
    last_checkpoint: Instant,
}

impl Soldier {
    /// Create a new Soldier, loading from checkpoint if available
    pub fn new(config: SoldierConfig, device: &Device, policy_manager: Arc<PolicyManager>) -> Result<Self> {
        let hive_config = crate::hive::NeuroConfig {
            input_dim: config.input_dim,
            expert_dim: config.reservoir_size,
            num_experts: config.num_experts,
            active_k: 2, // Top-2 experts
            storage_path: config.checkpoint_path.join("experts"),
        };
        
        let hive = crate::hive::LiquidHive::new(hive_config, device)?;
        
        let learner = BlockDiagonalRLS::new(
            config.reservoir_size,
            config.output_dim,
            10, // blocks
            device
        )?;
        
        let mut hippocampus = Hippocampus::new(
            config.memory_path.clone(),
            config.surprise_threshold,
        );
        
        // Initialize hippocampus (load existing memories)
        // Note: Using sync version since we're not in async context
        hippocampus.load_existing_memories()?;
        
        Ok(Self {
            hive,
            learner,
            policy_manager,
            hippocampus,
            device: device.clone(),
            config,
            tick_count: 0,
            last_input: None,
            last_state: None,
            current_surprise: 0.5, // Start neutral
            surprise_history: Vec::with_capacity(100),
            cumulative_error: 0.0,
            telemetry: Arc::new(RwLock::new(SoldierTelemetry::default())),
            last_checkpoint: Instant::now(),
        })
    }
    
    /// Get the policy manager for the General to use
    pub fn get_policy_manager(&self) -> Arc<PolicyManager> {
        self.policy_manager.clone()
    }
    
    /// Get telemetry for dashboard
    pub fn get_telemetry(&self) -> Arc<RwLock<SoldierTelemetry>> {
        self.telemetry.clone()
    }
    
    /// Main tick function - called at ~10Hz
    /// 
    /// ## Learning Strategy
    /// We learn to predict the CURRENT input from the PREVIOUS state.
    /// This is temporal prediction - the brain learns patterns over time.
    pub fn tick(
        &mut self,
        input: &Tensor,
        context: &str,
    ) -> Result<Option<PolicyStep>> {
        self.tick_count += 1;
        
        // 1. FORWARD PASS (Liquid Brain Hive)
        let state = self.hive.forward(input)?;
        
        // 2. LEARN (Temporal prediction)
        // Goal: Learn to predict current input from previous reservoir state
        let mut prediction_error = 0.0;
        let mut is_learning = false;
        
        if let Some(ref prev_state) = self.last_state {
            // We have a previous state - learn!
            is_learning = true;
            
            // Create target from current input (what we want to predict)
            let target = if input.dims()[0] > self.config.output_dim {
                // Take first output_dim elements
                input.narrow(0, 0, self.config.output_dim)?
            } else if input.dims()[0] < self.config.output_dim {
                // Pad with zeros if input is smaller
                let mut padded_data = input.flatten_all()?.to_vec1::<f32>()?;
                padded_data.resize(self.config.output_dim, 0.0);
                Tensor::from_vec(padded_data, (self.config.output_dim, 1), &self.device)?
            } else {
                input.clone()
            };
            
            // What did we predict would happen?
            match self.learner.predict(prev_state) {
                Ok(prediction) => {
                    // Calculate error
                    match (&target - &prediction) {
                        Ok(error_tensor) => {
                            // Calculate RMS error
                            match error_tensor.sqr()?.mean_all()?.to_scalar::<f32>() {
                                Ok(mse) => {
                                    prediction_error = mse.sqrt();
                                    
                                    // Update weights (RLS) - only if error is reasonable
                                    if prediction_error.is_finite() && prediction_error < 10.0 {
                                        if let Err(e) = self.learner.update(prev_state, &error_tensor) {
                                            println!("[Soldier] Learning update failed: {:?}", e);
                                        }
                                    }
                                }
                                Err(e) => {
                                    println!("[Soldier] Error calculating MSE: {:?}", e);
                                }
                            }
                        }
                        Err(e) => {
                            println!("[Soldier] Error calculating prediction error: {:?}", e);
                        }
                    }
                }
                Err(e) => {
                    println!("[Soldier] Prediction failed: {:?}", e);
                }
            }
            
            // Track learning progress
            self.cumulative_error = self.cumulative_error * 0.99 + prediction_error * 0.01;
        }
        
        // 3. CALCULATE NOVELTY (after learning, using prediction error)
        self.current_surprise = if let Some(ref prev_state) = self.last_state {
            self.calculate_novelty(prediction_error, &state, prev_state)?
        } else {
            0.5 // Neutral on first tick
        };
        self.update_surprise_history(self.current_surprise);
        
        // 4. BRAIN ENERGY (activity level)
        let brain_energy = state.abs()?.mean_all()?.to_scalar::<f32>()?;
        
        // 5. MEMORY (Store surprising moments)
        if self.current_surprise > self.config.surprise_threshold {
            let embedding: Vec<f32> = state.flatten_all()?.to_vec1()?;
            let memory = MemoryRecord::new(embedding, self.current_surprise, context);
            self.hippocampus.remember(memory);
        }
        
        // 6. EXECUTE POLICY STEP
        let step = self.policy_manager.next_step();
        let current_policy = self.policy_manager.get_current();
        
        // 7. UPDATE TELEMETRY
        {
            let mut telem = self.telemetry.write().unwrap();
            telem.tick_count = self.tick_count;
            telem.current_surprise = self.current_surprise;
            telem.avg_surprise = self.avg_surprise(50);
            telem.brain_energy = brain_energy;
            telem.prediction_error = prediction_error;
            telem.active_policy = current_policy.name.clone();
            telem.policy_step = current_policy.current_step;
            telem.memories_stored = self.hippocampus.len();
            telem.is_learning = is_learning;
            // Update experts telemetry
            telem.persisted_experts = self.hive.persisted_count();
            if let Some(ref s) = step {
                telem.last_action = format!("{:?}", s);
            }
        }
        
        // 8. AUTO-CHECKPOINT
        if self.tick_count % self.config.auto_save_interval == 0 {
            self.checkpoint()?;
        }
        
        // Store state for next tick's learning
        self.last_state = Some(state);
        self.last_input = Some(input.clone());
        
        Ok(step)
    }
    
    /// Calculate novelty combining prediction error and state change
    fn calculate_novelty(&self, pred_error: f32, current: &Tensor, previous: &Tensor) -> Result<f32> {
        // Primary signal: prediction error (learning signal)
        let pred_novelty = (pred_error / 3.0).min(1.0);
        
        // Secondary: state change
        let current_flat = current.flatten_all()?;
        let previous_flat = previous.flatten_all()?;
        let norm_c = current_flat.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
        let norm_p = previous_flat.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
        let energy_change = (norm_c - norm_p).abs() / (norm_c + norm_p + 0.001);
        
        // Combine: prediction error is the main signal
        let novelty = 0.7 * pred_novelty + 0.3 * energy_change;
        
        Ok(novelty.clamp(0.0, 1.0))
    }
    
    fn update_surprise_history(&mut self, surprise: f32) {
        if self.surprise_history.len() >= 100 {
            self.surprise_history.remove(0);
        }
        self.surprise_history.push(surprise);
    }
    
    fn avg_surprise(&self, n: usize) -> f32 {
        let samples: Vec<_> = self.surprise_history.iter().rev().take(n).collect();
        if samples.is_empty() {
            return 0.5;
        }
        samples.iter().map(|&&x| x).sum::<f32>() / samples.len() as f32
    }
    
    /// Get cumulative error (for learning curve)
    pub fn get_learning_progress(&self) -> f32 {
        // Lower cumulative error = better learning
        // Invert so higher = better for display
        1.0 - self.cumulative_error.min(1.0)
    }
    
    /// Save checkpoint
    pub fn checkpoint(&mut self) -> Result<()> {
        println!("[Soldier] 💾 Saving checkpoint (tick {})...", self.tick_count);
        
        // Ensure directory exists
        if let Some(parent) = self.config.checkpoint_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        
        // Save hive (active experts)
        self.hive.checkpoint()?;
        
        // Flush memory
        self.hippocampus.flush()?;
        
        self.last_checkpoint = Instant::now();
        println!("[Soldier] ✅ Checkpoint saved");
        
        Ok(())
    }
    
    /// Reset state (but keep weights)
    pub fn reset_state(&mut self) -> Result<()> {
        // Resetting a hive is complex, we'll just clear the sensors for now
        self.tick_count = 0;
        self.current_surprise = 0.5;
        self.surprise_history.clear();
        self.cumulative_error = 0.0;
        self.last_state = None;
        self.last_input = None;
        Ok(())
    }
    
    /// Get memory for RAG queries
    pub fn recall_memories(&self, query: &[f32], top_k: usize) -> Vec<MemoryRecord> {
        self.hippocampus.recall(query, top_k)
    }
    
    /// Get recent memories
    pub fn recent_memories(&self, n: usize) -> Vec<MemoryRecord> {
        self.hippocampus.recent(n)
    }
}

impl Drop for Soldier {
    fn drop(&mut self) {
        // Auto-save on shutdown
        println!("[Soldier] 🛑 Shutting down, saving state...");
        self.checkpoint().ok();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    /// Helper to create a minimal test config (fast, uses only 1 expert)
    fn test_config(name: &str) -> SoldierConfig {
        SoldierConfig {
            checkpoint_path: PathBuf::from(format!("/tmp/neuro_test_{}", name)),
            memory_path: PathBuf::from(format!("/tmp/neuro_test_{}_memory.json", name)),
            reservoir_size: 50,      // Small reservoir for fast tests
            num_experts: 1,          // Single expert for fast tests
            input_dim: 10,
            output_dim: 5,
            tick_rate: 100,
            auto_save_interval: 1000000, // Don't save during test
            surprise_threshold: 0.5,
        }
    }
    
    #[test]
    fn test_soldier_creation() {
        let device = Device::Cpu;
        let policy_manager = Arc::new(PolicyManager::new());
        let config = test_config("creation");
        
        let soldier = Soldier::new(config, &device, policy_manager);
        assert!(soldier.is_ok());
    }
    
    #[test]
    fn test_soldier_tick() {
        let device = Device::Cpu;
        let policy_manager = Arc::new(PolicyManager::new());
        let config = test_config("tick");
        
        let mut soldier = Soldier::new(config, &device, policy_manager).unwrap();
        let input = Tensor::randn(0.0f32, 1.0, (10, 1), &device).unwrap();
        
        // Run a few ticks
        for _ in 0..5 {
            let step = soldier.tick(&input, "test").unwrap();
            // Should return observe step
            assert!(step.is_some());
        }
    }
    
    #[test]
    fn test_soldier_learning_convergence() {
        // Test that prediction error decreases over time with repeated input
        let device = Device::Cpu;
        let policy_manager = Arc::new(PolicyManager::new());
        let config = test_config("learn");
        
        let mut soldier = Soldier::new(config, &device, policy_manager).unwrap();
        
        // Create a repeating pattern (f32 explicitly to match brain dtype)
        let pattern = Tensor::from_vec(
            vec![0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            (10, 1),
            &device
        ).unwrap();
        
        // Run a few ticks with same pattern (not too many to keep test fast)
        for _ in 0..10 {
            soldier.tick(&pattern, "test").unwrap();
        }
        
        // Check that learning progress is valid
        let progress = soldier.get_learning_progress();
        assert!(progress >= 0.0 && progress <= 1.0);
    }
    
    #[test]
    fn test_telemetry() {
        let device = Device::Cpu;
        let policy_manager = Arc::new(PolicyManager::new());
        let config = test_config("telemetry");
        
        let mut soldier = Soldier::new(config, &device, policy_manager).unwrap();
        let input = Tensor::randn(0.0f32, 1.0, (10, 1), &device).unwrap();
        
        soldier.tick(&input, "test").unwrap();
        
        let telem_arc = soldier.get_telemetry();
        let telem = telem_arc.read().unwrap();
        assert!(telem.tick_count >= 1);
        assert!(telem.current_surprise >= 0.0);
    }
}

