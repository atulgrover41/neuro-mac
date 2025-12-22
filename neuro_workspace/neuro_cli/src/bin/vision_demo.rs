use anyhow::Result;
use candle_core::{Device, Tensor};
use neuro_sensors::vision::{ScreenRetina, SemanticEncoder, SurpriseDetector};
use neuro_core::reservoir::Reservoir;
use neuro_sensors::proprioception::Proprioception;
use std::time::{Duration, Instant};

#[tokio::main]
async fn main() -> Result<()> {
    println!("=== NEURO-MAC: Phase 2 Vision Demo ===");
    println!("Initializing Visual Cortex...");

    // 1. Initialize Hardware (Retina & Brain)
    let retina = ScreenRetina::new()?;
    let proprioception = Proprioception::new();
    let device = Device::new_metal(0).unwrap_or(Device::Cpu);
    
    // 2. Initialize Encoder (Stubbed -> Fallback)
    // 2. Initialize Encoder (Stubbed -> Fallback)
    // We try to initialize, but expect failure due to stub.
    let _ = SemanticEncoder::new(&device).map_err(|e| {
        println!("Note: SemanticEncoder init failed (as expected for stub): {}", e);
        println!("Using Statistical Fallback (Pixel Hash).");
    });

    let mut surprise_detector = SurpriseDetector::new(0.005); // High sensitivity
    
    // 3. Initialize Liquid Brain
    // 500 Neurons, 1.0 Input (Surprise Magnitude or Projected Embedding)
    // For this demo, we project the 512-dim embedding to 1-dim "Excitation" for simplicity,
    // Or we feed the full 512-dim if we make the reservoir large enough.
    // But Reservoir was designed for N inputs.
    // Let's use 1 input (Gain Signal) + 50 inputs (Projected Vision).
    // For MVP Demo: Just feed "Surprise" (1 input) into the Reservoir to see it react.
    // Initialize Liquid Brain
    // input_dim=1 (Surprise), hidden_size=500, leak=0.1, radius=0.95
    let mut brain = Reservoir::new(1, 500, 0.1, 0.95, &device)?; 

    println!("Allocated 500 Neurons. Starting Visual Loop...");
    println!("Try switching windows or typing to see Brain Activity.");

    // Loop
    let mut last_frame = Instant::now();
    loop {
        let dt = last_frame.elapsed().as_secs_f32();
        last_frame = Instant::now();

        // A. Capture
        let image = match retina.capture() {
            Ok(img) => img,
            Err(e) => {
                eprintln!("Capture failed: {}", e);
                continue;
            }
        };

        // B. Encode (Fallback to Pixel Statistics if Model missing)
        // Simple "Visual Hash": Resize to 16x16 and flatten.
        // This is enough to detect changes.
        // Use re-exported image crate from neuro_sensors to avoid version mismatch
        use neuro_sensors::image::imageops::FilterType;
        let thumb = image.resize_exact(16, 16, FilterType::Triangle);
        let vec_rgb = thumb.to_rgb8().into_raw();
        let simple_tensor = Tensor::from_vec(vec_rgb, (16*16*3,), &device)?.to_dtype(candle_core::DType::F32)?;
        let scaled = (simple_tensor / 255.0)?;
        let norm = scaled.sqr()?.sum_all()?.sqrt()?;
        let normalized = scaled.broadcast_div(&norm)?; // L2 norm using broadcast

        // C. Compute Surprise
        let surprise = surprise_detector.calculate_surprise(&normalized).unwrap_or(0.0);

        // D. Proprioception
        let (mx, my) = proprioception.get_mouse_coords();
        
        // E. Feed Brain
        // Input: [Surprise] (Scalar) -> (1, 1)
        let input = Tensor::new(&[surprise], &device)?.reshape((1, 1))?;
        let state = brain.forward(&input)?;
        
        // F. Visualization
        // Calculate "Energy" (Mean absolute activation)
        let energy = state.abs()?.sum_all()?.to_scalar::<f32>()? / 500.0;
        
        // ASCII Bar
        let bar_len = (energy * 50.0) as usize;
        let bar: String = std::iter::repeat("#").take(bar_len).collect();
        let surprise_bar: String = std::iter::repeat("!").take((surprise * 20.0) as usize).collect();
        
        print!("\r\x1b[K"); // Clear Line
        print!("FPS: {:.0} | Mouse: ({:.2}, {:.2}) | Surprise: {:.4} [{}] | Brain Energy: {:.4} [{}]", 
            1.0/dt.max(0.001), mx, my, surprise, surprise_bar, energy, bar);
            
        use std::io::Write;
        std::io::stdout().flush()?;
        
        // Sleep to cap at ~30Hz (Human perception)
        // Liquid Brain runs faster usually, but visual sampling limited by screen capture.
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
}
