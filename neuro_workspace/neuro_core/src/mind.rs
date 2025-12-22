//! # The Mind Module (Reasoning Layer)
//!
//! This module converts raw brain output into actionable goals and decisions.
//! It implements a simplified Active Inference loop.
//!
//! ## Architecture
//! ```text
//! ┌───────────────────────────────────────────────────────────────┐
//! │                         MIND                                  │
//! ├───────────────────────────────────────────────────────────────┤
//! │  Brain State ─────► Goal Comparator ─────► Motor Intent       │
//! │       ↑                    ↑                    │             │
//! │       │              User Commands              │             │
//! │       │                    │                    │             │
//! │       └────────── Surprise/Error ◄──────────────┘             │
//! └───────────────────────────────────────────────────────────────┘
//! ```

use anyhow::Result;
use candle_core::{Device, Tensor, DType};
use std::collections::VecDeque;

/// Represents a high-level goal for the agent
#[derive(Debug, Clone)]
pub enum Goal {
    /// Do nothing, observe only
    Observe,
    /// Type specific text
    TypeText(String),
    /// Click at screen position (normalized 0-1)
    ClickAt(f64, f64),
    /// Move mouse to position
    MoveTo(f64, f64),
    /// Open an application
    OpenApp(String),
    /// Execute a learned pattern by name
    RunPattern(String),
    /// Wait for a specific duration (ms)
    Wait(u64),
}

/// The output of the Mind's reasoning
#[derive(Debug, Clone)]
pub struct MotorGoal {
    pub goal: Goal,
    pub confidence: f32,
    pub reasoning: String,
}

/// Accumulated context for decision making
#[derive(Debug, Clone)]
pub struct Context {
    /// Recent surprise values (for trend detection)
    pub surprise_history: VecDeque<f32>,
    /// Current active window (if known)
    pub active_window: String,
    /// Mouse position (normalized)
    pub mouse_pos: (f64, f64),
    /// Recent brain states (for pattern matching)
    pub recent_states: VecDeque<Vec<f32>>,
    /// User's last command (if any)
    pub last_user_command: Option<String>,
}

impl Default for Context {
    fn default() -> Self {
        Self {
            surprise_history: VecDeque::with_capacity(100),
            active_window: "Unknown".to_string(),
            mouse_pos: (0.5, 0.5),
            recent_states: VecDeque::with_capacity(10),
            last_user_command: None,
        }
    }
}

impl Context {
    pub fn update_surprise(&mut self, surprise: f32) {
        if self.surprise_history.len() >= 100 {
            self.surprise_history.pop_front();
        }
        self.surprise_history.push_back(surprise);
    }
    
    pub fn update_state(&mut self, state: Vec<f32>) {
        if self.recent_states.len() >= 10 {
            self.recent_states.pop_front();
        }
        self.recent_states.push_back(state);
    }
    
    /// Calculate average surprise over last N samples
    pub fn avg_surprise(&self, n: usize) -> f32 {
        let samples: Vec<_> = self.surprise_history.iter().rev().take(n).collect();
        if samples.is_empty() {
            return 0.0;
        }
        samples.iter().map(|&&x| x).sum::<f32>() / samples.len() as f32
    }
    
    /// Check if we're in a "surprise spike" (novelty event)
    pub fn is_surprised(&self) -> bool {
        if self.surprise_history.len() < 5 {
            return false;
        }
        let current = *self.surprise_history.back().unwrap_or(&0.0);
        let avg = self.avg_surprise(10);
        current > avg * 2.0 && current > 0.1
    }
}

/// The Mind: Converts brain output to motor goals
pub struct Mind {
    context: Context,
    /// Output projection weights (brain_dim -> goal_dim)
    _readout: Option<Tensor>,
    device: Device,
}

impl Mind {
    pub fn new(device: &Device) -> Self {
        Self {
            context: Context::default(),
            _readout: None,
            device: device.clone(),
        }
    }
    
    /// Process a user command and convert to goal
    pub fn process_command(&mut self, command: &str) -> Result<MotorGoal> {
        self.context.last_user_command = Some(command.to_string());
        
        let command_lower = command.to_lowercase();
        
        // Simple command parsing (Phase 7 will add LLM here)
        let goal = if command_lower.contains("type ") {
            let text = command.split("type ").nth(1).unwrap_or("").trim();
            Goal::TypeText(text.to_string())
        } else if command_lower.contains("click") {
            // Default to center if no position specified
            Goal::ClickAt(0.5, 0.5)
        } else if command_lower.contains("open ") {
            let app = command.split("open ").nth(1).unwrap_or("").trim();
            Goal::OpenApp(app.to_string())
        } else if command_lower.contains("wait") {
            Goal::Wait(2000)
        } else {
            Goal::Observe
        };
        
        Ok(MotorGoal {
            goal,
            confidence: 0.8,
            reasoning: format!("Parsed command: {}", command),
        })
    }
    
    /// Reason about the current brain state and context to decide next action
    pub fn reason(&mut self, brain_state: &Tensor, surprise: f32) -> Result<MotorGoal> {
        // Update context
        let state_vec: Vec<f32> = brain_state.flatten_all()?.to_vec1()?;
        self.context.update_surprise(surprise);
        self.context.update_state(state_vec);
        
        // Decision logic (simplified Active Inference)
        let goal = if self.context.is_surprised() {
            // High surprise = Something unexpected happened
            // Action: Observe and learn (don't act)
            MotorGoal {
                goal: Goal::Observe,
                confidence: 0.9,
                reasoning: "High surprise detected. Entering observation mode.".to_string(),
            }
        } else if let Some(ref cmd) = self.context.last_user_command.clone() {
            // User gave a command recently
            let result = self.process_command(cmd)?;
            self.context.last_user_command = None; // Clear after processing
            result
        } else {
            // Low surprise, no command = Routine observation
            MotorGoal {
                goal: Goal::Observe,
                confidence: 1.0,
                reasoning: "Normal operation. Observing patterns.".to_string(),
            }
        };
        
        Ok(goal)
    }
    
    /// Set a user command to be processed in the next reasoning cycle
    pub fn set_command(&mut self, command: String) {
        self.context.last_user_command = Some(command);
    }
    
    /// Get current context for debugging/visualization
    pub fn get_context(&self) -> &Context {
        &self.context
    }
    
    /// Update context with proprioception data
    pub fn update_proprioception(&mut self, window: &str, mouse: (f64, f64)) {
        self.context.active_window = window.to_string();
        self.context.mouse_pos = mouse;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_command_parsing() {
        let device = Device::Cpu;
        let mut mind = Mind::new(&device);
        
        // Test type command
        let goal = mind.process_command("type hello world").unwrap();
        match goal.goal {
            Goal::TypeText(text) => assert_eq!(text, "hello world"),
            _ => panic!("Expected TypeText goal"),
        }
        
        // Test open command
        let goal = mind.process_command("open spotify").unwrap();
        match goal.goal {
            Goal::OpenApp(app) => assert_eq!(app, "spotify"),
            _ => panic!("Expected OpenApp goal"),
        }
    }
    
    #[test]
    fn test_surprise_detection() {
        let mut ctx = Context::default();
        
        // Add low surprise values
        for _ in 0..10 {
            ctx.update_surprise(0.05);
        }
        assert!(!ctx.is_surprised());
        
        // Add a spike
        ctx.update_surprise(0.5);
        assert!(ctx.is_surprised());
    }
}

