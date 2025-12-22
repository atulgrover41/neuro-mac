use candle_core::{Device, Tensor, Result, DType};

/// # Block-Diagonal Recursive Least Squares (RLS)
/// 
/// This struct implements the "Plasticity Engine" of the agent.
/// 
/// ## The problem with Standard RLS
/// Standard RLS minimizes squared error by maintaining an inverse correlation matrix $P$.
/// *   Complexity: $O(N^2)$ per step.
/// *   Memory: $O(N^2)$.
/// *    For $N=5000$, $N^2 = 25,000,000$ params. Inverting this at 100Hz is impossible on M1.
/// 
/// ## The Solution: Block-Diagonal Modularity
/// We split the reservoir into $K$ independent blocks. Each block learns its own relationship to the output.
/// *   Block Size $B = N / K$ (e.g., 5000 / 50 = 100).
/// *   Total Complexity: $K \times O(B^2)$.
/// *   Speedup: $N / B$ times faster (Linear scaling with number of blocks).
/// 
/// ## The Core Update Rule (Sherman-Morrison)
/// To avoid matrix inversion, we use the SM formula to update the inverse covariance matrix $P$ directly:
/// 
/// $$ k(t) = \frac{P(t-1) x(t)}{1 + x(t)^T P(t-1) x(t)} $$
/// $$ P(t) = P(t-1) - k(t) x(t)^T P(t-1) $$
/// $$ W(t) = W(t-1) + e(t) k(t)^T $$
pub struct BlockDiagonalRLS {
    blocks: Vec<RLSBlock>,
    _input_dim: usize, // Total N neurons
    _output_dim: usize, // M actions
    block_size: usize,
    _device: Device,
}

struct RLSBlock {
    // Covariance Matrix P (inverse correlation matrix)
    // Size: (block_size, block_size)
    // Conceptually: P = (X^T X)^-1
    p: Tensor,
    
    // Output weights for this block
    // Size: (output_dim, block_size)
    w_out: Tensor,
    
    // For indexing into the global state vector
    start_idx: usize,
    _end_idx: usize,
}

impl BlockDiagonalRLS {
    pub fn new(
        input_dim: usize,
        output_dim: usize,
        num_blocks: usize,
        device: &Device,
    ) -> Result<Self> {
        let block_size = input_dim / num_blocks;
        let mut blocks = Vec::with_capacity(num_blocks);

        for i in 0..num_blocks {
            // Initialize P as Identity * delta
            // Large delta (e.g. 10.0) implies "Initial Uncertainty" -> Fast initial learning.
            // Small delta (e.g. 0.01) implies "High Confidence" -> Slow learning.
            let mut p_data = vec![0.0f32; block_size * block_size];
            for k in 0..block_size {
                p_data[k * block_size + k] = 10.0; // Initial covariance (Uncertainty)
            }
            let p = Tensor::from_vec(p_data, (block_size, block_size), device)?;

            // Initialize W_out (Start with zero knowledge)
            let w_out = Tensor::zeros((output_dim, block_size), DType::F32, device)?;

            blocks.push(RLSBlock {
                p,
                w_out,
                start_idx: i * block_size,
                _end_idx: (i + 1) * block_size,
            });
        }

        Ok(Self {
            blocks,
            _input_dim: input_dim,
            _output_dim: output_dim,
            block_size,
            _device: device.clone(),
        })
    }

    /// # Prediction Step
    /// 
    /// Computes $y = \sum (W_{block} \times x_{block})$
    /// The output is the sum of contributions from all Expert Blocks.
    pub fn predict(&self, full_state: &Tensor) -> Result<Tensor> {
        let state_dims = full_state.dims();
        if state_dims.len() != 2 || state_dims[1] != 1 {
            return Err(candle_core::Error::DimOutOfRange { 
                shape: candle_core::Shape::from_dims(state_dims), 
                dim: 0, 
                op: "predict" 
            });
        }
        
        let mut total_output: Option<Tensor> = None;

        for block in &self.blocks {
            // Ensure we don't go out of bounds
            let available_size = state_dims[0].saturating_sub(block.start_idx);
            let actual_block_size = available_size.min(self.block_size);
            
            if actual_block_size == 0 {
                continue; // Skip this block if no data available
            }
            
            // Slicing: Extract only the neurons belonging to this block
            let x_block = full_state.narrow(0, block.start_idx, actual_block_size)?; 
            
            // If block is smaller than expected, pad with zeros
            let x_block = if actual_block_size < self.block_size {
                let mut padded_data = x_block.flatten_all()?.to_vec1::<f32>()?;
                padded_data.resize(self.block_size, 0.0);
                Tensor::from_vec(padded_data, (self.block_size, 1), &x_block.device())?
            } else {
                x_block
            };
            
            // Linear projection: y_block = W_block * x_block
            let y_block = block.w_out.matmul(&x_block)?;
            
            match total_output {
                None => total_output = Some(y_block),
                Some(acc) => total_output = Some((acc + y_block)?),
            }
        }
        
        Ok(total_output.unwrap_or_else(|| {
            // Fallback: return zeros if no blocks processed
            Tensor::zeros((self._output_dim, 1), DType::F32, &self._device).unwrap()
        }))
    }

    /// # Learning Step (Online RLS)
    /// 
    /// Updates the weights and covariance *instantly* based on the observed error.
    /// This allows the agent to learn from a single example (One-Shot Learning).
    pub fn update(&mut self, full_state: &Tensor, error: &Tensor) -> Result<()> {
        let state_dims = full_state.dims();
        let error_dims = error.dims();
        
        // Validate dimensions
        if state_dims.len() != 2 || state_dims[1] != 1 {
            return Err(candle_core::Error::DimOutOfRange { 
                shape: candle_core::Shape::from_dims(state_dims), 
                dim: 0, 
                op: "update_state" 
            });
        }
        
        if error_dims.len() != 2 || error_dims[1] != 1 {
            return Err(candle_core::Error::DimOutOfRange { 
                shape: candle_core::Shape::from_dims(error_dims), 
                dim: 0, 
                op: "update_error" 
            });
        }
        
        // Each block tries to minimize the *Global Error* greedily.
        // This works because the sum of greedy local updates approximates the global gradient.
        
        for block in &mut self.blocks {
            let available_size = state_dims[0].saturating_sub(block.start_idx);
            let actual_block_size = available_size.min(self.block_size);
            
            if actual_block_size == 0 {
                continue; // Skip this block if no data available
            }
            
            let x_block = full_state.narrow(0, block.start_idx, actual_block_size)?;
            
            // Pad if necessary
            let x_block = if actual_block_size < self.block_size {
                let mut padded_data = x_block.flatten_all()?.to_vec1::<f32>()?;
                padded_data.resize(self.block_size, 0.0);
                Tensor::from_vec(padded_data, (self.block_size, 1), &x_block.device())?
            } else {
                x_block
            };
            
            // 1. Compute P * x (Project input into correlation space)
            let px = block.p.matmul(&x_block)?; // (block, 1)
            
            // 2. Compute denominator: 1 + x^T * P * x
            // This normalizes the update step size.
            let xt_px = x_block.t()?.matmul(&px)?; // (1, 1) scalar
            let scalar_val = xt_px.reshape(())?.to_scalar::<f32>()?;
            let denom = 1.0 + scalar_val;
            
            // Avoid division by zero or very small numbers
            if denom.abs() < 1e-8 {
                continue;
            }
            
            // 3. Compute Gain Vector k = Px / denom
            // 'k' determines how much memory 'P' changes for this input.
            let k = (px.clone() / denom as f64)?; // (block, 1)
            
            // 4. Update Weights: W = W + error * k^T
            // If error is high and 'k' is high (novel input), weights shift heavily.
            let dw = error.matmul(&k.t()?)?;
            block.w_out = (block.w_out.clone() + dw)?;
            
            // 5. Update Covariance: P = P - k * (x^T * P)
            // We "subtract" information from P, effectively reducing uncertainty in this direction.
            // Note: (P*x)^T = x^T * P (Symmetry)
            let correction = k.matmul(&px.t()?)?; // (block, block)
            block.p = (block.p.clone() - correction)?;
        }
        
        Ok(())
    }
}
