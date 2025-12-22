use anyhow::Result;
use candle_core::{Device, Tensor, DType};
use image::DynamicImage;
use screenshots::Screen;

use candle_transformers::models::clip::{self, ClipConfig};

/// # The Screen Retina
/// 
/// Handles capturing the global screen state and normalizing it for the brain.
pub struct ScreenRetina {
    screen: Screen,
}

impl ScreenRetina {
    pub fn new() -> Result<Self> {
        let screens = Screen::all().map_err(|e| anyhow::anyhow!("Failed to list screens: {}", e))?;
        let screen = screens.into_iter().next().ok_or_else(|| anyhow::anyhow!("No screen found"))?;
        
        Ok(Self {
            screen,
        })
    }

    /// Captures the main screen.
    pub fn capture(&self) -> Result<DynamicImage> {
        let image = self.screen.capture().map_err(|e| anyhow::anyhow!("Failed to capture screen: {}", e))?;
        
        // screenshots 0.8.10 returns `image::ImageBuffer` (RgbaImage) directly in `capture()`.
        // So `image` IS an ImageBuffer.
        Ok(DynamicImage::ImageRgba8(image))
    }
}

/// # Semantic Encoder (The Vision)
/// 
/// Wraps a CLIP Vision Transformer to convert images into "Concept Vectors".
pub struct SemanticEncoder {
    model: clip::ClipModel,
    config: ClipConfig,
    device: Device,
}

impl SemanticEncoder {
    /// Loads the Pre-trained CLIP model from HuggingFace Hub.
    pub fn new(_device: &Device) -> Result<Self> {
        // Wrapper for model
        // Config loading is currently blocked by dependency issues (serde support in candle-transformers 0.8.2).
        // Returning error until resolved or manually mapped.
        Err(anyhow::anyhow!("SemanticEncoder::new not implemented: Config loading requires update."))
    }

    /// Encode an image into a 512-dim vector.
    pub fn encode_image(&self, image: &DynamicImage) -> Result<Tensor> {
        let (width, height) = (224, 224); // CLIP standard input
        let resized = image.resize_exact(width as u32, height as u32, image::imageops::FilterType::Triangle);
        
        // Normalization (Standard ImageNet mean/std)
        let vec_rgb = resized.to_rgb8().into_raw();
        let tensor = Tensor::from_vec(vec_rgb, (height, width, 3), &self.device)?
            .permute((2, 0, 1))? // (3, H, W)
            .to_dtype(DType::F32)?
            .affine(1. / 255., 0.)?; // 0-1 range

        let mean = Tensor::new(&[0.48145466f32, 0.4578275, 0.40821073], &self.device)?.reshape((3, 1, 1))?;
        let std = Tensor::new(&[0.26862954f32, 0.26130258, 0.27577711], &self.device)?.reshape((3, 1, 1))?;
        
        let input = (tensor.broadcast_sub(&mean)? / std.broadcast_as((3, 224, 224))?)?;
        let input_batch = input.unsqueeze(0)?; // (1, 3, 224, 224)
        
        let features = self.model.get_image_features(&input_batch)?;
        
        // L2 Normalize
         let norm = features.sqr()?.sum_keepdim(1)?.sqrt()?;
         let normalized_features = (features / norm)?;

        Ok(normalized_features) // (1, 512)
    }
}

/// # Surprise Detector (Gain Control)
/// 
/// Measures the "Novelty" of the current visual frame compared to the previous one.
/// This signal drives the "Norepinephrine" (Learning Rate / Gain) of the brain.
pub struct SurpriseDetector {
    last_embedding: Option<Tensor>,
    threshold: f32,
}

impl SurpriseDetector {
    pub fn new(threshold: f32) -> Self {
        Self {
            last_embedding: None,
            threshold,
        }
    }

    /// Calculates surprise (Cosine Distance).
    /// Returns a value between 0.0 (Identical) and 1.0 (Completely Opposite).
    pub fn calculate_surprise(&mut self, current_embedding: &Tensor) -> Result<f32> {
        match &self.last_embedding {
            None => {
                self.last_embedding = Some(current_embedding.clone());
                Ok(1.0) // Maximum surprise on first frame
            }
            Some(last) => {
                // Cosine Similarity = (A . B) / (|A| |B|)
                // Since embeddings are already normalized: (A . B)
                let similarity = (current_embedding * last)?.sum_all()?.to_scalar::<f32>()?;
                
                // Distance = 1 - Similarity
                // Range: [0, 2] (if opposite vectors). Typically [0, 1] for images.
                let surprise = 1.0 - similarity;
                
                self.last_embedding = Some(current_embedding.clone());
                
                if surprise > self.threshold {
                    Ok(surprise)
                } else {
                     Ok(0.0) // Ignore small jitters
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Tensor};

    #[test]
    fn test_surprise_detector() -> Result<()> {
        let device = Device::Cpu;
        let mut detector = SurpriseDetector::new(0.1);

        // 1. First Frame (Should be max surprise)
        let frame1 = Tensor::new(&[1.0f32, 0.0, 0.0], &device)?; // Vector A
        let surprise1 = detector.calculate_surprise(&frame1)?;
        assert_eq!(surprise1, 1.0, "First frame should have max surprise");

        // 2. Identical Frame (Should be 0 surprise)
        let surprise2 = detector.calculate_surprise(&frame1)?;
        assert!(surprise2 < 0.001, "Identical frame should have near 0 surprise");

        // 3. Different Frame (Orthogonal -> 1.0 Distance)
        let frame2 = Tensor::new(&[0.0f32, 1.0, 0.0], &device)?; // Vector B
        let surprise3 = detector.calculate_surprise(&frame2)?;
        assert!((surprise3 - 1.0).abs() < 0.001, "Orthogonal frame should have 1.0 surprise (Distance)");

        // 4. Similar Frame (Small angle)
        // Vector C: [0.99, 0.1, 0.0] -> Normalized
        let frame3_raw = Tensor::new(&[10.0f32, 1.0, 0.0], &device)?;
        let norm = (10.0f32*10.0 + 1.0).sqrt();
        let frame3 = (frame3_raw / (norm as f64))?;
        
        // frame1 was [1,0,0]. frame3 is close to [1,0,0].
        // Re-set state to frame1
        let _ = detector.calculate_surprise(&frame1)?; 
        
        let surprise4 = detector.calculate_surprise(&frame3)?;
        println!("Surprise for similar frame: {}", surprise4);
        assert!(surprise4 >= 0.0 && surprise4 < 0.1, "Similar frame should have low surprise");
        
        Ok(())
    }
}
