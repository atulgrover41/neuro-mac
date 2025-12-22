use anyhow::Result;
use candle_core::{Device, Tensor};
use neuro_core::hive::{LiquidHive, NeuroConfig};
use std::time::{Duration, Instant};

#[tokio::main]
async fn main() -> Result<()> {
    println!("=== NEURO-MAC: Phase 3.5 Elastic Hive Demo ===");
    println!("Initializing H-LMoE (Disk-Offloaded)...");

    let device = Device::new_metal(0).unwrap_or(Device::Cpu);
    
    // 1. Initialize Elastic Hive via Config
    // Target: 100 Experts for visual demo (4GB profile supports 1000)
    let config = NeuroConfig {
        num_experts: 100, // Visual limit
        expert_dim: 10,   // Low-res for visual
        input_dim: 4,
        active_k: 2,
        ..Default::default()
    };
    
    let mut hive = LiquidHive::new(config.clone(), &device)?;
    
    println!("Elastic Hive Initialized: {} Experts. Expert Dim: {}. Active K: {}.", config.num_experts, config.expert_dim, config.active_k);
    println!("Feeding Pattern A...");
    
    // Loop with shifting patterns
    let start = Instant::now();
    loop {
        let t = start.elapsed().as_secs_f32();
        
        // Pattern shifts every 5 seconds
        // Input: [sin(t), cos(t), sin(2t), cos(2t)]
        // This changing pattern should trigger different experts if gating is random (which it is).
        let input_data = vec![t.sin(), t.cos(), (2.0*t).sin(), (2.0*t).cos()];
        let input = Tensor::new(input_data.as_slice(), &device)?.reshape((4, 1))?;
        
        // Forward
        let (indices, gate_weights) = hive.gating.forward(&input)?;
        let output = hive.forward(&input)?;
        
        // Visualize
        // Active Experts Bar
        let mut visual = vec!['.'; config.num_experts];
        for &idx in &indices {
            if idx < config.num_experts {
                visual[idx] = '#';
            }
        }
        let visual_str: String = visual.into_iter().collect();
        
        // Output energy
        let energy = output.abs()?.sum_all()?.to_scalar::<f32>()?;
        
        print!("\r\x1b[K"); // Clear line
        print!("Pattern: [{:.2}, {:.2}..] | Experts: [{}] | Energy: {:.4}", 
            input_data[0], input_data[1], visual_str, energy);
            
        use std::io::Write;
        std::io::stdout().flush()?;
        
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}
