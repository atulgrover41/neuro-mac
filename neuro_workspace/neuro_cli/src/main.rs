use neuro_core::reservoir::Reservoir;
use neuro_core::plasticity::BlockDiagonalRLS;
use candle_core::{Device, Tensor};
use std::time::Duration;
use tokio::time::sleep;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    println!("NEURO-MAC: System Initialize");
    println!("-----------------------------");

    // 1. Setup Device (Metal if available)
    let device = Device::new_metal(0).unwrap_or(Device::Cpu);
    println!("Computing on: {:?}", device);

    // 2. Initialize Brain
    println!("Initializing Liquid Reservoir...");
    let input_dim = 1;
    let reservoir_size = 500; // Efficient size
    let output_dim = 1;
    
    let mut brain = Reservoir::new(
        input_dim, 
        reservoir_size, 
        0.1, // Leak rate
        0.95, // Spectral radius (near chaos)
        &device
    )?;

    // 3. Initialize Plasticity
    println!("Initializing Block-Diagonal RLS...");
    let mut learner = BlockDiagonalRLS::new(
        reservoir_size, 
        output_dim, 
        10, // 10 Blocks of 50 neurons
        &device
    )?;

    println!("Starting Simulation: Task = Phase Shift (Sin -> Cos)");
    println!("Step | Input | Target | Prediction | Error");

    // 4. Main Control Loop
    for t in 0..1000 {
        let time_val = (t as f64) * 0.1;
        
        // Input: Sin Wave
        let input_scalar = time_val.sin() as f32;
        let input = Tensor::from_vec(vec![input_scalar], (1, 1), &device)?;
        
        // Target: Cos Wave (Hard for static networks, easy for dynamical systems)
        let target_scalar = time_val.cos() as f32;
        let target = Tensor::from_vec(vec![target_scalar], (1, 1), &device)?;

        // A. Forward Pass (The Core)
        let brain_state = brain.forward(&input)?;

        // B. Prediction
        let prediction = learner.predict(&brain_state)?;
        let pred_vals = prediction.flatten_all()?.to_vec1::<f32>()?;
        let pred_scalar = pred_vals[0];

        // C. Error Calculation
        let error = (&target - &prediction)?;
        let err_vals = error.flatten_all()?.to_vec1::<f32>()?;
        let err_scalar = err_vals[0];

        // D. Learning (Online RLS)
        learner.update(&brain_state, &error)?;

        // Visualization
        if t % 10 == 0 {
            // Simple bar graph for error
            let bar_len = (err_scalar.abs() * 50.0) as usize;
            let bar: String = std::iter::repeat('#').take(bar_len).collect();
            println!("{:04} | {:+.2} | {:+.2} | {:+.2}     | {:.4} {}", 
                t, input_scalar, target_scalar, pred_scalar, err_scalar, bar);
        }

        // Real-time Constraint
        sleep(Duration::from_millis(10)).await;
    }

    println!("Simulation Complete.");
    Ok(())
}
