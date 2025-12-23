//! # Neural Dreaming (Idle Training)
//!
//! The Dream Engine activates during system idle periods to:
//! 1. Replay memories from the Hippocampus
//! 2. Generate "optimal policies" from the Teacher (LLM)
//! 3. Distill these policies into the Soldier's weights
//!
//! This is essentially "training in sleep" - consolidating experiences
//! when the user isn't actively interacting.
//!
//! ## Architecture
//! ```text
//! Idle Detection
//!       │
//!       ▼
//! ┌─────────────┐
//! │ Hippocampus │──▶ Surprising/Embarrassing Memories
//! └─────────────┘
//!       │
//!       ▼
//! ┌─────────────┐
//! │   Teacher   │──▶ Generate Optimal Policy (post-hoc)
//! └─────────────┘
//!       │
//!       ▼
//! ┌─────────────┐
//! │   Soldier   │◀── Distill Policy into RLS Weights
//! └─────────────┘
//! ```
//!
//! ## Phase 7 Scope (PRD Section 6.2)
//! This module provides the infrastructure for idle training.
//! Full implementation is deferred to Phase 8.

use anyhow::Result;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::memory::{Hippocampus, MemoryRecord};
use crate::teacher::{Teacher, TeacherLog};
use crate::policy::Policy;

/// Configuration for the Dream Engine
#[derive(Clone, Debug)]
pub struct DreamConfig {
    /// Minimum idle time before dreaming starts (seconds)
    pub idle_threshold_secs: u64,
    /// Maximum memories to replay per dream session
    pub max_memories_per_session: usize,
    /// Minimum surprise level for memory to be replayed
    pub min_surprise: f32,
    /// Interval between dream cycles (seconds)
    pub dream_cycle_secs: u64,
}

impl Default for DreamConfig {
    fn default() -> Self {
        Self {
            idle_threshold_secs: 300, // 5 minutes
            max_memories_per_session: 10,
            min_surprise: 0.15, // Only surprising/embarrassing memories
            dream_cycle_secs: 60, // Dream every minute during idle
        }
    }
}

/// A dream record - what was replayed and learned
#[derive(Clone, Debug)]
pub struct DreamRecord {
    pub timestamp: String,
    pub memory: MemoryRecord,
    pub generated_policy: Option<Policy>,
    pub teacher_response: String,
    pub distillation_success: bool,
}

/// The Dream Engine - idle-time training system
pub struct DreamEngine {
    config: DreamConfig,
    /// Last user activity timestamp
    last_activity: Instant,
    /// Whether we're currently in a dream session
    is_dreaming: bool,
    /// Dream history for debugging/visualization
    dream_history: Vec<DreamRecord>,
    /// Last dream cycle timestamp
    last_dream: Instant,
}

impl DreamEngine {
    /// Create a new Dream Engine
    pub fn new(config: DreamConfig) -> Self {
        Self {
            config,
            last_activity: Instant::now(),
            is_dreaming: false,
            dream_history: Vec::new(),
            last_dream: Instant::now(),
        }
    }
    
    /// Record user activity (resets idle timer)
    pub fn record_activity(&mut self) {
        self.last_activity = Instant::now();
        if self.is_dreaming {
            println!("[Dream] 💤→🔆 User active, ending dream session");
            self.is_dreaming = false;
        }
    }
    
    /// Check if we should enter dream mode
    pub fn should_dream(&self) -> bool {
        let idle_duration = self.last_activity.elapsed();
        let since_last_dream = self.last_dream.elapsed();
        
        idle_duration.as_secs() >= self.config.idle_threshold_secs
            && since_last_dream.as_secs() >= self.config.dream_cycle_secs
    }
    
    /// Run a dream cycle
    /// 
    /// Returns the number of memories processed
    pub fn dream_cycle(
        &mut self,
        hippocampus: &Hippocampus,
        teacher: &mut Teacher,
    ) -> Result<usize> {
        if !self.should_dream() {
            return Ok(0);
        }
        
        self.is_dreaming = true;
        self.last_dream = Instant::now();
        println!("[Dream] 💤 Starting dream cycle...");
        
        // Get surprising memories to replay
        let memories = hippocampus.get_surprising_memories(
            self.config.min_surprise,
            self.config.max_memories_per_session,
        );
        
        if memories.is_empty() {
            println!("[Dream] 💤 No surprising memories to process");
            self.is_dreaming = false;
            return Ok(0);
        }
        
        let mut processed = 0;
        
        for memory in &memories {
            // Generate optimal policy from Teacher
            // The context tells the Teacher this is a "replay" for learning
            let prompt = format!(
                "[DREAM REPLAY] Previous context: {}\n\
                 Surprise level: {:.2}\n\
                 What would be the optimal response/action in this situation?",
                memory.context,
                memory.surprise
            );
            
            let response = match teacher.respond(&prompt, 0.0) {
                Ok(r) => r,
                Err(e) => {
                    println!("[Dream] ⚠️ Teacher failed: {:?}", e);
                    continue;
                }
            };
            
            // Parse policy from response
            let actions = teacher.parse_actions(&response);
            let policy = if !actions.is_empty() {
                Some(Policy::new(
                    &format!("Dream: {}", memory.context.chars().take(20).collect::<String>()),
                    actions.iter().map(|a| crate::PolicyStep::Observe).collect(), // Placeholder
                    &memory.context,
                ))
            } else {
                None
            };
            
            // Record the dream
            let record = DreamRecord {
                timestamp: chrono::Local::now().to_rfc3339(),
                memory: memory.clone(),
                generated_policy: policy,
                teacher_response: response,
                distillation_success: false, // TODO: Actual distillation in Phase 8
            };
            
            self.dream_history.push(record);
            processed += 1;
        }
        
        println!("[Dream] 💤 Processed {} memories", processed);
        self.is_dreaming = false;
        
        Ok(processed)
    }
    
    /// Get dream history
    pub fn get_history(&self) -> &[DreamRecord] {
        &self.dream_history
    }
    
    /// Check if currently dreaming
    pub fn is_dreaming(&self) -> bool {
        self.is_dreaming
    }
    
    /// Get idle duration
    pub fn idle_duration(&self) -> Duration {
        self.last_activity.elapsed()
    }
    
    /// Clear dream history
    pub fn clear_history(&mut self) {
        self.dream_history.clear();
    }
}

impl Default for DreamEngine {
    fn default() -> Self {
        Self::new(DreamConfig::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_dream_engine_creation() {
        let engine = DreamEngine::new(DreamConfig::default());
        assert!(!engine.is_dreaming());
    }
    
    #[test]
    fn test_activity_recording() {
        let mut engine = DreamEngine::new(DreamConfig {
            idle_threshold_secs: 1,
            ..Default::default()
        });
        
        // Should not dream immediately
        assert!(!engine.should_dream());
        
        // Record activity
        engine.record_activity();
        assert!(!engine.should_dream());
    }
}

