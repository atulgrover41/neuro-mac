use candle_core::{Device, Tensor, Result, DType};
use safetensors::{SafeTensors, serialize_to_file};
use std::path::Path;
use std::collections::HashMap;
use serde::{Serialize, Deserialize};


/// Serializable configuration for a Reservoir (saved separately as JSON)
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ReservoirConfig {
    pub input_dim: usize,
    pub reservoir_size: usize,
    pub leak_rate: f64,
    pub spectral_radius: f64,
}

/// # The Liquid Reservoir (LSM)
/// 
/// This struct implements a **Liquid State Machine**, a type of Recurrent Neural Network (RNN)
/// where the weights are fixed (randomly initialized) and only the readout layer is trained.
/// 
/// ## Mathematical Model
/// The system evolves according to the Leaky Integrator Echo State Network (LI-ESN) equation:
/// 
/// $$ x(t) = (1 - \alpha) \cdot x(t-1) + \alpha \cdot \tanh(W_{in} \cdot u(t) + W_{rec} \cdot x(t-1)) $$
/// 
/// Where:
/// *   $x(t)$: The current internal state (the "Liquid").
/// *   $u(t)$: The input vector (Sensory data).
/// *   $\alpha$: Leak Rate (Time constant inverse). Controls how fast the brain forgets.
/// *   $W_{in}$: Input Projection Matrix (Fixed).
/// *   $W_{rec}$: Recurrent Connection Matrix (Fixed, scaled by Spectral Radius).
pub struct Reservoir {
    pub input_dim: usize,
    pub reservoir_size: usize,
    /// Controls "Time Memory". Small alpha (e.g., 0.1) = Long Memory / Slow Dynamics.
    pub leak_rate: f64,
    /// Controls "Chaos". Radius < 1.0 = Stability. Radius > 1.0 = Chaos.
    /// We aim for "Edge of Chaos" (e.g., 0.95-0.99) for maximum compute power.
    pub spectral_radius: f64,
    
    // Weights
    w_in: Tensor,
    w_rec: Tensor,
    
    // State
    pub state: Tensor,
    
    // Device handle
    device: Device,
}

impl Reservoir {
    pub fn new(
        input_dim: usize,
        reservoir_size: usize,
        leak_rate: f64,
        spectral_radius: f64,
        device: &Device,
    ) -> Result<Self> {
        
        // 1. Initialize W_in (Uniform -1 to 1)
        // Projects low-dimensional input into high-dimensional reservoir space.
        let w_in = Tensor::rand(-1.0f32, 1.0f32, (reservoir_size, input_dim), device)?;
        
        // 2. Initialize W_rec (Gaussian, scaled by Spectral Radius)
        // This scaling is CRITICAL. It ensures signals don't explode (NaN) or die out (0.0).
        // Approximation: scale = rho / sqrt(N)
        let scale = spectral_radius / (reservoir_size as f64).sqrt();
        let w_rec = Tensor::randn(0.0f32, scale as f32, (reservoir_size, reservoir_size), device)?;
        
        // 3. Initialize State (Zeros)
        // The "Mind" starts blank.
        let state = Tensor::zeros((reservoir_size, 1), DType::F32, device)?;

        Ok(Self {
            input_dim,
            reservoir_size,
            leak_rate,
            spectral_radius,
            w_in,
            w_rec,
            state,
            device: device.clone(),
        })
    }

    /// # Forward Time Step
    /// 
    /// Advances the dynamical system by one tick (dt).
    /// 
    /// ## Logic
    /// 1. Project Input: $W_{in} \times u(t)$
    /// 2. Circulate State: $W_{rec} \times x(t-1)$
    /// 3. Fuse & Activate: $\tanh(Input + Recurrent)$
    /// 4. Leaky Update: Mix old state with new activation based on leak_rate.
    pub fn forward(&mut self, input: &Tensor) -> Result<Tensor> {
        // Ensure input is column vector (input_dim, 1)
        let u = input.reshape((self.input_dim, 1))?;
        
        // Linear Computation: Signal Mixing
        let input_signal = self.w_in.matmul(&u).map_err(|e| candle_core::Error::Msg(format!("Input matmul failed: {:?} W_in: {:?} U: {:?}", e, self.w_in.shape(), u.shape())))?;
        let recurrent_signal = self.w_rec.matmul(&self.state).map_err(|e| candle_core::Error::Msg(format!("Recurrent matmul failed: {:?} W_rec: {:?} State: {:?}", e, self.w_rec.shape(), self.state.shape())))?;
        
        let pre_activation = (input_signal + recurrent_signal).map_err(|e| candle_core::Error::Msg(format!("Sum failed: {:?}", e)))?;
        
        // Non-linearity: The "Neuron" firing function
        let update = pre_activation.tanh()?;
        
        // Leaky Integration: Implementing time dynamics (Low-pass filter)
        let alpha = self.leak_rate as f64;
        
        // x_new = (1 - alpha) * state + alpha * update
        // We use typical linear interpolation
        // Note: Candle Tensor * scalar ops work with f64, need to_dtype to keep F32
        let retained = self.state.affine(1.0 - alpha, 0.0)?;
        let injected = update.affine(alpha, 0.0)?;
        
        let next_state = (retained + injected)?;
        
        // Update valid internal state for next tick
        self.state = next_state.clone();
        
        Ok(next_state)
    }
    
    /// Reset state to zeros (e.g. after sleep or seizure reset)
    pub fn reset_state(&mut self) -> Result<()> {
        self.state = Tensor::zeros((self.reservoir_size, 1), DType::F32, &self.device)?;
        Ok(())
    }
    
    /// Returns the configuration for this reservoir
    pub fn config(&self) -> ReservoirConfig {
        ReservoirConfig {
            input_dim: self.input_dim,
            reservoir_size: self.reservoir_size,
            leak_rate: self.leak_rate,
            spectral_radius: self.spectral_radius,
        }
    }
    
    /// # Save Reservoir to Disk
    /// 
    /// Persists the reservoir weights and state to a safetensors file.
    /// Config is saved as a separate JSON file.
    /// 
    /// ## Files Created
    /// - `{path}.safetensors`: Weights (w_in, w_rec) and state
    /// - `{path}.json`: Configuration metadata
    pub fn save<P: AsRef<Path>>(&self, path: P) -> anyhow::Result<()> {
        let path = path.as_ref();
        
        // 1. Save config as JSON
        let config = self.config();
        let config_path = path.with_extension("json");
        let config_json = serde_json::to_string_pretty(&config)?;
        std::fs::write(&config_path, config_json)?;
        
        // 2. Convert tensors to CPU and get raw data
        let w_in_cpu = self.w_in.to_device(&Device::Cpu)?;
        let w_rec_cpu = self.w_rec.to_device(&Device::Cpu)?;
        let state_cpu = self.state.to_device(&Device::Cpu)?;
        
        // 3. Create tensor map for safetensors
        #[allow(unused)]
        let tensors: HashMap<String, safetensors::tensor::TensorView<'_>> = HashMap::new();
        
        // Get raw data as bytes
        let w_in_data = w_in_cpu.flatten_all()?.to_vec1::<f32>()?;
        let w_rec_data = w_rec_cpu.flatten_all()?.to_vec1::<f32>()?;
        let state_data = state_cpu.flatten_all()?.to_vec1::<f32>()?;
        
        // Create safetensors views
        let w_in_shape: Vec<usize> = w_in_cpu.dims().to_vec();
        let w_rec_shape: Vec<usize> = w_rec_cpu.dims().to_vec();
        let state_shape: Vec<usize> = state_cpu.dims().to_vec();
        
        // Serialize using safetensors crate directly
        let safetensors_path = path.with_extension("safetensors");
        
        // Convert f32 vecs to bytes
        let w_in_bytes: Vec<u8> = w_in_data.iter().flat_map(|f| f.to_le_bytes()).collect();
        let w_rec_bytes: Vec<u8> = w_rec_data.iter().flat_map(|f| f.to_le_bytes()).collect();
        let state_bytes: Vec<u8> = state_data.iter().flat_map(|f| f.to_le_bytes()).collect();
        
        let tensor_data: Vec<(&str, safetensors::tensor::TensorView<'_>)> = vec![
            ("w_in", safetensors::tensor::TensorView::new(
                safetensors::Dtype::F32,
                w_in_shape.clone(),
                &w_in_bytes
            )?),
            ("w_rec", safetensors::tensor::TensorView::new(
                safetensors::Dtype::F32,
                w_rec_shape.clone(),
                &w_rec_bytes
            )?),
            ("state", safetensors::tensor::TensorView::new(
                safetensors::Dtype::F32,
                state_shape.clone(),
                &state_bytes
            )?),
        ];
        
        serialize_to_file(tensor_data, None, &safetensors_path)?;
        
        Ok(())
    }
    
    /// # Load Reservoir from Disk
    /// 
    /// Restores the reservoir from a previously saved checkpoint.
    /// 
    /// ## Expected Files
    /// - `{path}.safetensors`: Weights and state
    /// - `{path}.json`: Configuration
    pub fn load<P: AsRef<Path>>(path: P, device: &Device) -> anyhow::Result<Self> {
        let path = path.as_ref();
        
        // 1. Load config
        let config_path = path.with_extension("json");
        let config_json = std::fs::read_to_string(&config_path)?;
        let config: ReservoirConfig = serde_json::from_str(&config_json)?;
        
        // 2. Load safetensors
        let safetensors_path = path.with_extension("safetensors");
        let file_data = std::fs::read(&safetensors_path)?;
        let tensors = SafeTensors::deserialize(&file_data)?;
        
        // 3. Extract tensors
        let w_in_view = tensors.tensor("w_in")?;
        let w_rec_view = tensors.tensor("w_rec")?;
        let state_view = tensors.tensor("state")?;
        
        // Convert bytes back to f32 and create Tensors
        let w_in_data: Vec<f32> = w_in_view.data()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let w_rec_data: Vec<f32> = w_rec_view.data()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let state_data: Vec<f32> = state_view.data()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        
        let w_in = Tensor::from_vec(w_in_data, w_in_view.shape(), device)?;
        let w_rec = Tensor::from_vec(w_rec_data, w_rec_view.shape(), device)?;
        let state = Tensor::from_vec(state_data, state_view.shape(), device)?;
        
        Ok(Self {
            input_dim: config.input_dim,
            reservoir_size: config.reservoir_size,
            leak_rate: config.leak_rate,
            spectral_radius: config.spectral_radius,
            w_in,
            w_rec,
            state,
            device: device.clone(),
        })
    }
    
    /// Check if a saved checkpoint exists at the given path
    pub fn checkpoint_exists<P: AsRef<Path>>(path: P) -> bool {
        let path = path.as_ref();
        path.with_extension("safetensors").exists() && path.with_extension("json").exists()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    
    #[test]
    fn test_reservoir_stability() {
        let device = Device::Cpu;
        let mut res = Reservoir::new(10, 100, 0.1, 0.9, &device).unwrap();
        
        let input = Tensor::randn(0.0f32, 1.0, (10, 1), &device).unwrap();
        
        // Run for 100 steps
        for _ in 0..100 {
            let _ = res.forward(&input).unwrap();
        }
        
        // Check if state is not NaN
        let sum = res.state.sum_all().unwrap().to_scalar::<f32>().unwrap();
        assert!(!sum.is_nan());
    }
    
    #[test]
    fn test_reservoir_save_load() {
        let device = Device::Cpu;
        let mut res = Reservoir::new(10, 100, 0.1, 0.9, &device).unwrap();
        
        // Run a few steps to get non-zero state
        let input = Tensor::randn(0.0f32, 1.0, (10, 1), &device).unwrap();
        for _ in 0..10 {
            let _ = res.forward(&input).unwrap();
        }
        
        // Save
        let temp_path = PathBuf::from("/tmp/neuro_test_reservoir");
        res.save(&temp_path).expect("Failed to save reservoir");
        
        // Load
        let loaded = Reservoir::load(&temp_path, &device).expect("Failed to load reservoir");
        
        // Verify config matches
        assert_eq!(res.input_dim, loaded.input_dim);
        assert_eq!(res.reservoir_size, loaded.reservoir_size);
        assert_eq!(res.leak_rate, loaded.leak_rate);
        assert_eq!(res.spectral_radius, loaded.spectral_radius);
        
        // Verify weights match (sum comparison)
        let orig_w_in_sum = res.w_in.sum_all().unwrap().to_scalar::<f32>().unwrap();
        let loaded_w_in_sum = loaded.w_in.sum_all().unwrap().to_scalar::<f32>().unwrap();
        assert!((orig_w_in_sum - loaded_w_in_sum).abs() < 1e-5, "w_in mismatch");
        
        let orig_state_sum = res.state.sum_all().unwrap().to_scalar::<f32>().unwrap();
        let loaded_state_sum = loaded.state.sum_all().unwrap().to_scalar::<f32>().unwrap();
        assert!((orig_state_sum - loaded_state_sum).abs() < 1e-5, "state mismatch");
        
        // Cleanup
        let _ = std::fs::remove_file(temp_path.with_extension("safetensors"));
        let _ = std::fs::remove_file(temp_path.with_extension("json"));
    }
    
    #[test]
    fn test_checkpoint_exists() {
        let path = PathBuf::from("/tmp/nonexistent_checkpoint");
        assert!(!Reservoir::checkpoint_exists(&path));
    }
}
