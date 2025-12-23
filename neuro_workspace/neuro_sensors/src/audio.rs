//! # Audio Cortex
//!
//! Real-time audio input with FFT feature extraction.
//! Provides a 128-dimensional frequency feature vector for the Liquid Brain.
//!
//! ## Architecture
//! Microphone → Ring Buffer → FFT → Mel-scale → Feature Vector

use anyhow::{Result, Context};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::sync::{Arc, Mutex};

/// Configuration for the Audio Cortex
#[derive(Clone, Debug)]
pub struct AudioConfig {
    /// Sample rate in Hz
    pub sample_rate: u32,
    /// FFT window size (must be power of 2)
    pub fft_size: usize,
    /// Output feature dimension
    pub feature_dim: usize,
    /// Hop size between FFT frames
    pub hop_size: usize,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16000,
            fft_size: 512,
            feature_dim: 128,
            hop_size: 256,
        }
    }
}

/// Audio feature buffer (thread-safe)
struct AudioBuffer {
    /// Raw samples ring buffer
    samples: Vec<f32>,
    /// Write position
    write_pos: usize,
    /// Latest FFT features
    features: Vec<f32>,
    /// FFT size
    fft_size: usize,
    /// Feature dimension
    feature_dim: usize,
}

impl AudioBuffer {
    fn new(fft_size: usize, feature_dim: usize) -> Self {
        Self {
            samples: vec![0.0; fft_size * 4], // 4x buffer for smoothing
            write_pos: 0,
            features: vec![0.0; feature_dim],
            fft_size,
            feature_dim,
        }
    }
    
    fn push_samples(&mut self, new_samples: &[f32]) {
        for &sample in new_samples {
            self.samples[self.write_pos] = sample;
            self.write_pos = (self.write_pos + 1) % self.samples.len();
        }
    }
    
    /// Compute FFT features from the current buffer
    fn compute_features(&mut self) {
        // Get the most recent fft_size samples
        let mut window = vec![0.0f32; self.fft_size];
        for i in 0..self.fft_size {
            let idx = (self.write_pos + self.samples.len() - self.fft_size + i) % self.samples.len();
            window[i] = self.samples[idx];
        }
        
        // Apply Hanning window
        for i in 0..self.fft_size {
            let hann = 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / (self.fft_size - 1) as f32).cos());
            window[i] *= hann;
        }
        
        // Simple DFT for magnitude spectrum (not optimized, but works)
        // For production, use rustfft crate
        let half_fft = self.fft_size / 2;
        let mut magnitudes = vec![0.0f32; half_fft];
        
        for k in 0..half_fft {
            let mut real = 0.0f32;
            let mut imag = 0.0f32;
            for n in 0..self.fft_size {
                let angle = -2.0 * std::f32::consts::PI * k as f32 * n as f32 / self.fft_size as f32;
                real += window[n] * angle.cos();
                imag += window[n] * angle.sin();
            }
            magnitudes[k] = (real * real + imag * imag).sqrt();
        }
        
        // Downsample magnitudes to feature_dim using mel-like binning
        let bins_per_feature = half_fft / self.feature_dim;
        for i in 0..self.feature_dim {
            let start = i * bins_per_feature;
            let end = ((i + 1) * bins_per_feature).min(half_fft);
            let sum: f32 = magnitudes[start..end].iter().sum();
            // Log-scale for better dynamic range
            self.features[i] = (sum / (end - start) as f32 + 1e-6).ln();
        }
        
        // Normalize to roughly [-1, 1]
        let max_abs = self.features.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        if max_abs > 0.0 {
            for f in &mut self.features {
                *f /= max_abs;
            }
        }
    }
    
    fn get_features(&self) -> Vec<f32> {
        self.features.clone()
    }
}

/// The Audio Cortex - real-time audio feature extraction
pub struct AudioCortex {
    config: AudioConfig,
    buffer: Arc<Mutex<AudioBuffer>>,
    stream: Option<cpal::Stream>,
    is_running: bool,
}

impl AudioCortex {
    /// Create a new Audio Cortex (does not start capturing)
    pub fn new(config: AudioConfig) -> Result<Self> {
        let buffer = Arc::new(Mutex::new(AudioBuffer::new(config.fft_size, config.feature_dim)));
        
        Ok(Self {
            config,
            buffer,
            stream: None,
            is_running: false,
        })
    }
    
    /// Start audio capture
    pub fn start(&mut self) -> Result<()> {
        if self.is_running {
            return Ok(());
        }
        
        let host = cpal::default_host();
        let device = host.default_input_device()
            .context("No audio input device found")?;
        
        println!("[AudioCortex] 🎤 Using device: {}", device.name().unwrap_or_default());
        
        let supported_config = device.default_input_config()
            .context("Failed to get default input config")?;
        
        println!("[AudioCortex] 📊 Sample rate: {}, Channels: {}", 
            supported_config.sample_rate().0,
            supported_config.channels());
        
        let buffer_clone = self.buffer.clone();
        let fft_size = self.config.fft_size;
        let hop_size = self.config.hop_size;
        let mut sample_count = 0usize;
        
        let stream = device.build_input_stream(
            &supported_config.into(),
            move |data: &[f32], _: &cpal::InputCallbackInfo| {
                let mut buf = buffer_clone.lock().unwrap();
                
                // Downsample if needed (take every Nth sample for mono)
                let mono_samples: Vec<f32> = data.chunks(2)
                    .map(|chunk| chunk.iter().sum::<f32>() / chunk.len() as f32)
                    .collect();
                
                buf.push_samples(&mono_samples);
                sample_count += mono_samples.len();
                
                // Compute features every hop_size samples
                if sample_count >= hop_size {
                    buf.compute_features();
                    sample_count = 0;
                }
            },
            |err| eprintln!("[AudioCortex] ❌ Stream error: {:?}", err),
            None,
        )?;
        
        stream.play()?;
        self.stream = Some(stream);
        self.is_running = true;
        
        println!("[AudioCortex] ✅ Audio capture started");
        Ok(())
    }
    
    /// Stop audio capture
    pub fn stop(&mut self) {
        self.stream = None;
        self.is_running = false;
        println!("[AudioCortex] 🛑 Audio capture stopped");
    }
    
    /// Get the latest audio features (128-dim vector)
    pub fn get_features(&self) -> Vec<f32> {
        self.buffer.lock().unwrap().get_features()
    }
    
    /// Check if audio capture is running
    pub fn is_running(&self) -> bool {
        self.is_running
    }
    
    /// Get feature dimension
    pub fn feature_dim(&self) -> usize {
        self.config.feature_dim
    }
}

impl Drop for AudioCortex {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_audio_buffer() {
        let mut buf = AudioBuffer::new(512, 128);
        
        // Push some samples
        let samples: Vec<f32> = (0..1024).map(|i| (i as f32 * 0.01).sin()).collect();
        buf.push_samples(&samples);
        buf.compute_features();
        
        let features = buf.get_features();
        assert_eq!(features.len(), 128);
        
        // Features should be normalized
        for f in &features {
            assert!(f.abs() <= 1.0 + 1e-6);
        }
    }
}

