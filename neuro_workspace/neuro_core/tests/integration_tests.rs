use neuro_core::reservoir::Reservoir;
use neuro_core::plasticity::BlockDiagonalRLS;
use candle_core::{Device, Tensor};

#[test]
fn test_rls_learns_sine_wave() -> anyhow::Result<()> {
    // Setup
    let device = Device::Cpu; // Use CPU for CI/Tests stability
    let input_dim = 1;
    let res_size = 100;
    let output_dim = 1;
    
    let mut brain = Reservoir::new(input_dim, res_size, 0.1, 0.95, &device)?;
    let mut learner = BlockDiagonalRLS::new(res_size, output_dim, 10, &device)?; // 10 blocks of 10
    
    let mut total_error = 0.0;
    
    // Training Loop (1000 steps)
    for t in 0..1000 {
        let time_val = (t as f64) * 0.1;
        let input_val = time_val.sin(); // User input is the wave itself for now? 
        // Or input is constant and it generates wave? 
        // Let's say Input is a clock signal or just bias. 
        // RLS tasks usually map Input->Output. 
        // Let's try: Input = sin(t), Target = cos(t) (Phase shift task).
        
        let input = Tensor::from_vec(vec![input_val as f32], (1, 1), &device)?;
        let target = Tensor::from_vec(vec![time_val.cos() as f32], (1, 1), &device)?;
        
        // 1. Forward
        let state = brain.forward(&input)?;
        
        // 2. Predict
        let pred = learner.predict(&state)?;
        
        // 3. Error
        let error = (&target - &pred)?;
        
        // 4. Learn
        learner.update(&state, &error)?;
        
        // Track error
        let err_scalar = error.abs()?.sum_all()?.to_scalar::<f32>()?;
        if t > 900 {
            total_error += err_scalar;
        }
    }
    
    // Check minimal error in last 100 steps
    let avg_error = total_error / 100.0;
    println!("Average Error (Last 100 steps): {}", avg_error);
    assert!(avg_error < 0.1);
    
    Ok(())
}

#[test]
fn test_reservoir_stability_long_run() -> anyhow::Result<()> {
    let device = Device::Cpu;
    let mut brain = Reservoir::new(10, 500, 0.1, 0.99, &device)?; // High spectral radius
    let input = Tensor::randn(0.0f32, 1.0, (10, 1), &device)?;
    
    for _ in 0..5000 {
        let _ = brain.forward(&input)?;
    }
    
    let state_sum = brain.state.sum_all()?.to_scalar::<f32>()?;
    assert!(!state_sum.is_nan());
    assert!(state_sum.abs() < 1e6); // Should not explode
    
    Ok(())
}
