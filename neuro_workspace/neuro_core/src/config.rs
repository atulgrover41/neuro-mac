//! # Unified Configuration
//!
//! Reads neuro_config.toml and provides configuration to all modules.
//! This allows brain reshaping without recompilation.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Brain configuration (Liquid Hive)
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BrainConfig {
    pub num_experts: usize,
    pub neurons_per_expert: usize,
    pub input_dim: usize,
    pub output_dim: usize,
    pub active_k: usize,
}

impl Default for BrainConfig {
    fn default() -> Self {
        Self {
            num_experts: 1000,
            neurons_per_expert: 1000,
            input_dim: 128,
            output_dim: 32,
            active_k: 2,
        }
    }
}

/// Learning configuration
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LearningConfig {
    pub tick_rate: u32,
    pub surprise_threshold: f32,
    pub auto_save_interval: u64,
}

impl Default for LearningConfig {
    fn default() -> Self {
        Self {
            tick_rate: 10,
            surprise_threshold: 0.1,
            auto_save_interval: 1000,
        }
    }
}

/// Teacher (LLM) configuration
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TeacherCfg {
    pub model: String,
    pub api_url: String,
    pub temperature: f32,
    pub max_tokens: usize,
}

impl Default for TeacherCfg {
    fn default() -> Self {
        Self {
            model: "phi3".to_string(),
            api_url: "http://localhost:11434/api/generate".to_string(),
            temperature: 0.7,
            max_tokens: 150,
        }
    }
}

/// Path configuration
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PathsConfig {
    pub checkpoint_dir: String,
    pub memory_file: String,
    pub training_log: String,
}

impl Default for PathsConfig {
    fn default() -> Self {
        Self {
            checkpoint_dir: "brain".to_string(),
            memory_file: "memory.json".to_string(),
            training_log: "training_log.json".to_string(),
        }
    }
}

/// Audio configuration
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AudioConfig {
    pub enabled: bool,
    pub sample_rate: u32,
    pub fft_size: usize,
    pub feature_dim: usize,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            sample_rate: 16000,
            fft_size: 512,
            feature_dim: 128,
        }
    }
}

/// Motor configuration
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MotorConfig {
    pub screen_width: u32,
    pub screen_height: u32,
}

impl Default for MotorConfig {
    fn default() -> Self {
        Self {
            screen_width: 2560,
            screen_height: 1600,
        }
    }
}

/// Complete NEURO-MAC configuration
#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct NeuroMacConfig {
    #[serde(default)]
    pub brain: BrainConfig,
    #[serde(default)]
    pub learning: LearningConfig,
    #[serde(default)]
    pub teacher: TeacherCfg,
    #[serde(default)]
    pub paths: PathsConfig,
    #[serde(default)]
    pub audio: AudioConfig,
    #[serde(default)]
    pub motor: MotorConfig,
}

impl NeuroMacConfig {
    /// Load configuration from TOML file
    pub fn load(path: &PathBuf) -> Result<Self> {
        if path.exists() {
            let content = std::fs::read_to_string(path)?;
            let config: NeuroMacConfig = toml::from_str(&content)?;
            println!("[Config] ✅ Loaded from: {}", path.display());
            Ok(config)
        } else {
            println!("[Config] ⚠️ Config not found, using defaults");
            Ok(Self::default())
        }
    }
    
    /// Load from default location (workspace/neuro_config.toml)
    pub fn load_default() -> Result<Self> {
        // Try multiple locations
        let locations = vec![
            PathBuf::from("neuro_config.toml"),
            PathBuf::from("../neuro_config.toml"),
            PathBuf::from("../../neuro_config.toml"),
            dirs::home_dir()
                .unwrap_or_else(|| PathBuf::from("."))
                .join(".neuro")
                .join("config.toml"),
        ];
        
        for path in locations {
            if path.exists() {
                return Self::load(&path);
            }
        }
        
        println!("[Config] ⚠️ No config file found, using defaults");
        Ok(Self::default())
    }
    
    /// Save configuration to TOML file
    pub fn save(&self, path: &PathBuf) -> Result<()> {
        let content = toml::to_string_pretty(self)?;
        std::fs::write(path, content)?;
        println!("[Config] 💾 Saved to: {}", path.display());
        Ok(())
    }
    
    /// Get the base neuro directory
    pub fn neuro_dir(&self) -> PathBuf {
        dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".neuro")
    }
    
    /// Get checkpoint path
    pub fn checkpoint_path(&self) -> PathBuf {
        self.neuro_dir().join(&self.paths.checkpoint_dir)
    }
    
    /// Get memory file path
    pub fn memory_path(&self) -> PathBuf {
        self.neuro_dir().join(&self.paths.memory_file)
    }
    
    /// Get training log path
    pub fn training_log_path(&self) -> PathBuf {
        self.neuro_dir().join(&self.paths.training_log)
    }
    
    /// Convert to SoldierConfig
    pub fn to_soldier_config(&self) -> crate::SoldierConfig {
        crate::SoldierConfig {
            checkpoint_path: self.checkpoint_path(),
            memory_path: self.memory_path(),
            reservoir_size: self.brain.neurons_per_expert,
            num_experts: self.brain.num_experts,
            input_dim: self.brain.input_dim,
            output_dim: self.brain.output_dim,
            tick_rate: self.learning.tick_rate,
            auto_save_interval: self.learning.auto_save_interval,
            surprise_threshold: self.learning.surprise_threshold,
        }
    }
    
    /// Convert to TeacherConfig
    pub fn to_teacher_config(&self) -> crate::TeacherConfig {
        crate::TeacherConfig {
            model: self.teacher.model.clone(),
            api_url: self.teacher.api_url.clone(),
            temperature: self.teacher.temperature,
            max_tokens: self.teacher.max_tokens,
            system_prompt: crate::TeacherConfig::default().system_prompt,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_default_config() {
        let config = NeuroMacConfig::default();
        assert_eq!(config.brain.num_experts, 1000);
        assert_eq!(config.brain.neurons_per_expert, 1000);
    }
    
    #[test]
    fn test_toml_roundtrip() {
        let config = NeuroMacConfig::default();
        let toml_str = toml::to_string_pretty(&config).unwrap();
        let parsed: NeuroMacConfig = toml::from_str(&toml_str).unwrap();
        assert_eq!(config.brain.num_experts, parsed.brain.num_experts);
    }
}

