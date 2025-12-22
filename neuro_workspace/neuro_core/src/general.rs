//! # The General (Async SLM Reasoning Layer)
//!
//! The General is the "slow brain" that generates policies for the Soldier.
//! It runs asynchronously and doesn't block the main control loop.
//!
//! ## Architecture: Teacher-Student
//! - The General (Teacher) generates policies from language commands
//! - The Soldier (Student/Liquid Brain) executes and learns to predict
//! - Over time, the Soldier can handle more without waking the General

use anyhow::Result;
use std::sync::{Arc, RwLock};
use std::path::PathBuf;
use tokio::sync::mpsc;
use crate::policy::{Policy, PolicyStep, PolicyManager};
use crate::memory::{Hippocampus, MemoryRecord};
use serde::{Serialize, Deserialize};

/// A request to the General
#[derive(Debug, Clone)]
pub struct GeneralRequest {
    /// The user's command (voice/text)
    pub command: String,
    /// Current context (active window, recent actions)
    pub context: GeneralContext,
    /// Relevant memories for RAG
    pub memories: Vec<MemoryRecord>,
}

/// Context provided to the General
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GeneralContext {
    pub active_window: String,
    pub mouse_position: (f64, f64),
    pub recent_actions: Vec<String>,
    pub current_time: String,
    pub surprise_level: f32,
}

/// Response from the General
#[derive(Debug, Clone)]
pub struct GeneralResponse {
    /// The generated policy
    pub policy: Policy,
    /// Natural language explanation
    pub explanation: String,
    /// Confidence (0-1)
    pub confidence: f32,
    /// Whether this should train the Soldier
    pub should_distill: bool,
}

/// The General - Async reasoning layer
pub struct General {
    /// Channel to send requests
    request_tx: mpsc::Sender<GeneralRequest>,
    /// Channel to receive responses
    response_rx: Arc<RwLock<Option<GeneralResponse>>>,
    /// Whether an LLM is loaded
    llm_loaded: bool,
    /// Path to LLM model (GGUF)
    model_path: Option<PathBuf>,
    /// Policy manager to enqueue policies
    policy_manager: Arc<PolicyManager>,
}

impl General {
    /// Create a new General with policy manager
    pub fn new(policy_manager: Arc<PolicyManager>) -> Self {
        let (request_tx, mut request_rx) = mpsc::channel::<GeneralRequest>(32);
        let response_rx = Arc::new(RwLock::new(None));
        let response_tx = response_rx.clone();
        let pm = policy_manager.clone();
        
        // Spawn the async reasoning thread
        tokio::spawn(async move {
            while let Some(request) = request_rx.recv().await {
                println!("[General] 🧠 Processing command: {}", request.command);
                
                // Generate policy from command
                let response = generate_policy_from_command(&request);
                
                // Enqueue the policy
                pm.enqueue(response.policy.clone());
                
                // Store response for reading
                *response_tx.write().unwrap() = Some(response);
            }
        });
        
        Self {
            request_tx,
            response_rx,
            llm_loaded: false,
            model_path: None,
            policy_manager,
        }
    }
    
    /// Load an LLM model (GGUF format)
    pub async fn load_model(&mut self, path: PathBuf) -> Result<()> {
        // In a full implementation, this would load a quantized LLM
        // For now, we use rule-based policy generation
        println!("[General] 📦 Model path set: {:?}", path);
        println!("[General] ⚠️  Using rule-based generation (LLM integration pending)");
        self.model_path = Some(path);
        self.llm_loaded = false; // Will be true when real LLM is loaded
        Ok(())
    }
    
    /// Send a command to the General (async)
    pub async fn command(&self, command: String, context: GeneralContext, memories: Vec<MemoryRecord>) -> Result<()> {
        let request = GeneralRequest {
            command,
            context,
            memories,
        };
        
        self.request_tx.send(request).await?;
        Ok(())
    }
    
    /// Send a command synchronously (for non-async contexts)
    pub fn command_sync(&self, command: String, context: GeneralContext, memories: Vec<MemoryRecord>) {
        let request = GeneralRequest {
            command,
            context,
            memories,
        };
        
        // Use blocking send
        let _ = self.request_tx.blocking_send(request);
    }
    
    /// Check if there's a response ready
    pub fn get_response(&self) -> Option<GeneralResponse> {
        self.response_rx.write().unwrap().take()
    }
    
    /// Check if LLM is loaded
    pub fn is_llm_loaded(&self) -> bool {
        self.llm_loaded
    }
}

/// Generate a policy from a command (rule-based for now)
/// In Phase 8, this will be replaced with actual LLM inference
fn generate_policy_from_command(request: &GeneralRequest) -> GeneralResponse {
    let cmd = request.command.to_lowercase();
    let mut steps = Vec::new();
    let mut explanation = String::new();
    let mut confidence = 0.8;
    
    // Parse command into policy steps
    if cmd.contains("type ") || cmd.contains("write ") {
        // Extract text to type
        let text = cmd
            .split(|c| c == '"' || c == '\'')
            .nth(1)
            .or_else(|| {
                cmd.split("type ").nth(1)
                    .or_else(|| cmd.split("write ").nth(1))
            })
            .unwrap_or("hello")
            .trim()
            .to_string();
        
        steps.push(PolicyStep::Type { text: text.clone() });
        explanation = format!("I will type: '{}'", text);
        
    } else if cmd.contains("click") {
        if cmd.contains("center") || cmd.contains("middle") {
            steps.push(PolicyStep::MoveTo { x: 0.5, y: 0.5 });
        }
        steps.push(PolicyStep::Click);
        explanation = "I will click.".to_string();
        
    } else if cmd.contains("open ") {
        let app = cmd.split("open ").nth(1).unwrap_or("Finder").trim().to_string();
        steps.push(PolicyStep::OpenApp { name: app.clone() });
        steps.push(PolicyStep::Wait { ms: 1000 });
        explanation = format!("I will open {}", app);
        
    } else if cmd.contains("move") && cmd.contains("mouse") {
        // Parse position from command
        let (x, y) = parse_position(&cmd);
        steps.push(PolicyStep::MoveTo { x, y });
        explanation = format!("Moving mouse to ({:.2}, {:.2})", x, y);
        
    } else if cmd.contains("say ") || cmd.contains("speak ") {
        let text = cmd
            .split("say ").nth(1)
            .or_else(|| cmd.split("speak ").nth(1))
            .unwrap_or("hello")
            .trim()
            .to_string();
        steps.push(PolicyStep::Speak { text: text.clone() });
        explanation = format!("I will say: '{}'", text);
        
    } else if cmd.contains("wait") {
        let ms = cmd.split_whitespace()
            .find_map(|w| w.parse::<u64>().ok())
            .unwrap_or(2000);
        steps.push(PolicyStep::Wait { ms });
        explanation = format!("Waiting for {}ms", ms);
        
    } else if cmd.contains("clean") && cmd.contains("download") {
        // Complex task: clean downloads folder
        steps.push(PolicyStep::KeyCombo { keys: vec!["Cmd".to_string(), "Space".to_string()] });
        steps.push(PolicyStep::Wait { ms: 500 });
        steps.push(PolicyStep::Type { text: "Downloads".to_string() });
        steps.push(PolicyStep::Wait { ms: 500 });
        steps.push(PolicyStep::KeyCombo { keys: vec!["Return".to_string()] });
        steps.push(PolicyStep::Wait { ms: 1000 });
        steps.push(PolicyStep::KeyCombo { keys: vec!["Cmd".to_string(), "A".to_string()] });
        steps.push(PolicyStep::Speak { text: "Selected all files in Downloads. Awaiting confirmation to delete.".to_string() });
        explanation = "I will open Downloads and select all files. Awaiting your confirmation.".to_string();
        confidence = 0.6; // Lower confidence for destructive action
        
    } else if cmd.contains("status") || cmd.contains("how are you") {
        steps.push(PolicyStep::Speak { text: "I am operational. Liquid brain active.".to_string() });
        explanation = "Reporting status.".to_string();
        
    } else if cmd.contains("stop") || cmd.contains("cancel") {
        // Interrupt policy
        steps.push(PolicyStep::Observe);
        explanation = "Stopping current action.".to_string();
        
    } else {
        // Default: just observe and acknowledge
        steps.push(PolicyStep::Speak { 
            text: format!("I heard: {}. I'm still learning to handle this.", request.command)
        });
        steps.push(PolicyStep::Observe);
        explanation = format!("I don't fully understand '{}' yet. Observing.", request.command);
        confidence = 0.3;
    }
    
    let policy = Policy::new(&request.command, steps, &request.command);
    
    GeneralResponse {
        policy,
        explanation,
        confidence,
        should_distill: confidence > 0.5, // Only distill high-confidence policies
    }
}

/// Parse position from natural language
fn parse_position(cmd: &str) -> (f64, f64) {
    // Try to find numbers
    let numbers: Vec<f64> = cmd
        .split_whitespace()
        .filter_map(|w| w.trim_matches(|c: char| !c.is_numeric() && c != '.').parse().ok())
        .collect();
    
    if numbers.len() >= 2 {
        let x = numbers[0].min(1.0).max(0.0);
        let y = numbers[1].min(1.0).max(0.0);
        return (x, y);
    }
    
    // Named positions
    if cmd.contains("center") {
        (0.5, 0.5)
    } else if cmd.contains("top left") {
        (0.1, 0.1)
    } else if cmd.contains("top right") {
        (0.9, 0.1)
    } else if cmd.contains("bottom left") {
        (0.1, 0.9)
    } else if cmd.contains("bottom right") {
        (0.9, 0.9)
    } else {
        (0.5, 0.5) // Default to center
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_command_parsing() {
        let request = GeneralRequest {
            command: "type hello world".to_string(),
            context: GeneralContext::default(),
            memories: vec![],
        };
        
        let response = generate_policy_from_command(&request);
        assert!(!response.policy.steps.is_empty());
        assert!(matches!(response.policy.steps[0], PolicyStep::Type { .. }));
    }
    
    #[test]
    fn test_position_parsing() {
        assert_eq!(parse_position("move to center"), (0.5, 0.5));
        assert_eq!(parse_position("move to top left"), (0.1, 0.1));
        assert_eq!(parse_position("move to 0.3 0.7"), (0.3, 0.7));
    }
}

