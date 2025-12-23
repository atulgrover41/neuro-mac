//! # The Teacher (LLM-based reasoning)
//!
//! The Teacher is the "slow brain" that provides intelligent responses
//! when the Liquid Core (Student) doesn't know how to respond.
//!
//! ## Teacher-Student Distillation
//! 1. User sends command
//! 2. Student (Liquid Core) tries to respond
//! 3. If confidence < threshold, Teacher (LLM) responds
//! 4. Teacher's response is logged for future training
//! 5. Over time, Student learns patterns and needs Teacher less

use anyhow::Result;
use serde::{Serialize, Deserialize};
use std::sync::{Arc, Mutex};
use std::io::{BufRead, BufReader};

/// Configuration for the Teacher
#[derive(Clone, Debug)]
pub struct TeacherConfig {
    /// Ollama model name (e.g., "phi3", "llama3.2", "mistral")
    pub model: String,
    /// Ollama API URL
    pub api_url: String,
    /// Temperature for generation
    pub temperature: f32,
    /// Maximum tokens to generate
    pub max_tokens: usize,
    /// System prompt
    pub system_prompt: String,
}

impl Default for TeacherConfig {
    fn default() -> Self {
        Self {
            model: "phi3".to_string(),  // Small but capable
            api_url: "http://localhost:11434/api/generate".to_string(),
            temperature: 0.7,
            max_tokens: 150,
            system_prompt: r#"You are NEURO-MAC, a local AI assistant running on the user's Mac.
You can:
- Type text: respond with ACTION: TYPE "text here"
- Click: respond with ACTION: CLICK
- Open apps: respond with ACTION: OPEN "app name"
- Move mouse: respond with ACTION: MOVE x y (0-1 normalized)
- Speak: respond with ACTION: SAY "text"
- Just observe: respond with ACTION: OBSERVE

Keep responses brief and action-focused. If just chatting, respond naturally without ACTION prefix.
You are learning the user's patterns. Be helpful but concise."#.to_string(),
        }
    }
}

/// Request to the LLM
#[derive(Serialize)]
struct OllamaRequest {
    model: String,
    prompt: String,
    system: String,
    stream: bool,
    options: OllamaOptions,
}

#[derive(Serialize)]
struct OllamaOptions {
    temperature: f32,
    num_predict: usize,
}

/// Response from the LLM
#[derive(Deserialize, Debug)]
struct OllamaResponse {
    response: String,
    done: bool,
}

/// A logged interaction for future training
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TeacherLog {
    pub timestamp: String,
    pub user_input: String,
    pub teacher_response: String,
    pub actions_taken: Vec<String>,
    pub student_confidence: f32,
}

/// The Teacher - LLM-based reasoning
pub struct Teacher {
    config: TeacherConfig,
    /// Log of all teacher responses (for training)
    training_log: Arc<Mutex<Vec<TeacherLog>>>,
    /// Whether Ollama is available
    ollama_available: bool,
    /// Recent conversation context
    conversation_history: Vec<(String, String)>,
    /// Last time we checked Ollama availability
    last_check: std::time::Instant,
    /// Check interval (retry every 30 seconds if offline)
    check_interval: std::time::Duration,
}

impl Teacher {
    pub fn new(config: TeacherConfig) -> Self {
        Self {
            config,
            training_log: Arc::new(Mutex::new(Vec::new())),
            ollama_available: false,
            conversation_history: Vec::new(),
            last_check: std::time::Instant::now(),
            check_interval: std::time::Duration::from_secs(30),
        }
    }
    
    /// Check if Ollama is running
    pub fn check_availability(&mut self) -> bool {
        self.last_check = std::time::Instant::now();
        
        // Try a simple request to Ollama
        match ureq::AgentBuilder::new()
            .timeout(std::time::Duration::from_secs(2))
            .build()
            .get("http://localhost:11434/api/tags")
            .call()
        {
            Ok(_) => {
                if !self.ollama_available {
                    println!("[Teacher] ✅ Ollama is now available!");
                }
                self.ollama_available = true;
                true
            }
            Err(_) => {
                if self.ollama_available {
                    println!("[Teacher] ⚠️ Ollama went offline");
                }
                self.ollama_available = false;
                false
            }
        }
    }
    
    /// Ask the Teacher for a response
    pub fn respond(&mut self, user_input: &str, student_confidence: f32) -> Result<String> {
        // Periodically retry Ollama if it was offline
        if !self.ollama_available && self.last_check.elapsed() > self.check_interval {
            println!("[Teacher] 🔄 Retrying Ollama connection...");
            self.check_availability();
        }
        
        // Build context from conversation history
        let context: String = self.conversation_history
            .iter()
            .rev()
            .take(3)
            .rev()
            .map(|(u, a)| format!("User: {}\nAssistant: {}", u, a))
            .collect::<Vec<_>>()
            .join("\n");
        
        let prompt = if context.is_empty() {
            format!("User: {}", user_input)
        } else {
            format!("{}\n\nUser: {}", context, user_input)
        };
        
        // Try LLM first, then fallback with student inference
        let response = if self.ollama_available {
            match self.call_ollama(&prompt) {
                Ok(resp) => resp,
                Err(e) => {
                    println!("[Teacher] ⚠️ Ollama call failed: {:?}", e);
                    self.ollama_available = false;
                    self.student_inference(user_input, student_confidence)
                }
            }
        } else {
            // Use Student inference (Liquid Brain based)
            self.student_inference(user_input, student_confidence)
        };
        
        // Log for training
        let log = TeacherLog {
            timestamp: chrono::Local::now().to_rfc3339(),
            user_input: user_input.to_string(),
            teacher_response: response.clone(),
            actions_taken: vec![],
            student_confidence,
        };
        
        self.training_log.lock().unwrap().push(log);
        
        // Update conversation history
        self.conversation_history.push((user_input.to_string(), response.clone()));
        if self.conversation_history.len() > 10 {
            self.conversation_history.remove(0);
        }
        
        Ok(response)
    }
    
    /// Call Ollama API
    fn call_ollama(&self, prompt: &str) -> Result<String> {
        let request = OllamaRequest {
            model: self.config.model.clone(),
            prompt: prompt.to_string(),
            system: self.config.system_prompt.clone(),
            stream: false,
            options: OllamaOptions {
                temperature: self.config.temperature,
                num_predict: self.config.max_tokens,
            },
        };
        
        let response = ureq::post(&self.config.api_url)
            .set("Content-Type", "application/json")
            .timeout(std::time::Duration::from_secs(30))
            .send_json(&request)?;
        
        let ollama_resp: OllamaResponse = response.into_json()?;
        
        Ok(ollama_resp.response.trim().to_string())
    }
    
    /// Student inference - generate response from patterns learned
    /// This is where the Liquid Brain tries to respond WITHOUT the teacher
    fn student_inference(&self, input: &str, confidence: f32) -> String {
        let input_lower = input.to_lowercase();
        
        // Simple pattern matching (future: use learned embeddings)
        // The confidence score tells us how sure the brain is
        
        // Keywords -> responses mapping (learned patterns)
        let patterns = vec![
            (vec!["hello", "hi", "hey"], "Hello! I'm learning to respond on my own. The Teacher is offline, but I'm trying!"),
            (vec!["help"], "I can try: 'type [text]', 'click', 'open [app]', 'say [text]'. Still learning!"),
            (vec!["status", "how are you"], "Brain active, learning from visual patterns. Teacher offline."),
            (vec!["type "], ""), // Handled by action parsing
            (vec!["click"], ""),
            (vec!["open "], ""),
            (vec!["say ", "speak "], ""),
        ];
        
        // Check for action patterns first
        if input_lower.starts_with("type ") {
            let text = input_lower.strip_prefix("type ").unwrap_or("hello");
            return format!("ACTION: TYPE \"{}\"\nI'll type that for you!", text);
        }
        if input_lower.starts_with("say ") || input_lower.starts_with("speak ") {
            let text = input_lower.split_once(' ').map(|x| x.1).unwrap_or("hello");
            return format!("ACTION: SAY \"{}\"\nSpeaking...", text);
        }
        if input_lower.starts_with("open ") {
            let app = input_lower.strip_prefix("open ").unwrap_or("Finder");
            return format!("ACTION: OPEN \"{}\"\nOpening {}...", app, app);
        }
        if input_lower.contains("click") {
            return "ACTION: CLICK\nClicking!".to_string();
        }
        
        // Check patterns
        for (keywords, response) in &patterns {
            if keywords.iter().any(|k| input_lower.contains(k)) {
                if !response.is_empty() {
                    return response.to_string();
                }
            }
        }
        
        // Generate a "thinking" response based on input characteristics
        let response = if input.len() < 10 {
            format!("You said '{}'. I'm learning to understand short messages.", input)
        } else if input.contains('?') {
            format!("Good question! I sensed: '{}'. Still training my response patterns.", 
                &input[..input.len().min(40)])
        } else {
            format!("I noticed: '{}'. My neural patterns are forming - responses will improve!", 
                &input[..input.len().min(40)])
        };
        
        // Add learning indicator
        format!("{}\n\n[Student mode - confidence: {:.0}%]", response, confidence * 100.0)
    }
    
    /// Fallback when Ollama isn't available (deprecated - use student_inference)
    fn fallback_response(&self, input: &str) -> String {
        let input_lower = input.to_lowercase();
        
        if input_lower.contains("hello") || input_lower.contains("hi") || input_lower.contains("hey") {
            "Hello! I'm NEURO-MAC. I'm still learning - please install Ollama for smarter responses: `brew install ollama && ollama pull phi3`".to_string()
        } else if input_lower.contains("help") {
            "Commands: 'type [text]', 'say [text]', 'open [app]', 'click', 'move center'. For smarter responses, install Ollama!".to_string()
        } else if input_lower.contains("status") {
            "I'm running but in fallback mode. My Teacher (Ollama) isn't available, so I can't learn deeply yet.".to_string()
        } else if input_lower.contains("type ") {
            let text = input_lower.split("type ").nth(1).unwrap_or("hello");
            format!("ACTION: TYPE \"{}\"", text)
        } else if input_lower.contains("say ") {
            let text = input_lower.split("say ").nth(1).unwrap_or("hello");
            format!("ACTION: SAY \"{}\"", text)
        } else if input_lower.contains("open ") {
            let app = input_lower.split("open ").nth(1).unwrap_or("Finder");
            format!("ACTION: OPEN \"{}\"", app)
        } else if input_lower.contains("click") {
            "ACTION: CLICK".to_string()
        } else {
            format!("I heard: \"{}\". Install Ollama for smarter responses: `brew install ollama && ollama pull phi3`", 
                if input.len() > 40 { &input[..40] } else { input })
        }
    }
    
    /// Parse actions from teacher response
    pub fn parse_actions(&self, response: &str) -> Vec<String> {
        let mut actions = Vec::new();
        
        for line in response.lines() {
            if line.starts_with("ACTION:") {
                actions.push(line.trim_start_matches("ACTION:").trim().to_string());
            }
        }
        
        actions
    }
    
    /// Get training data for the Student
    pub fn get_training_data(&self) -> Vec<TeacherLog> {
        self.training_log.lock().unwrap().clone()
    }
    
    /// Save training log to disk
    pub fn save_training_log(&self, path: &std::path::Path) -> Result<()> {
        let log = self.training_log.lock().unwrap();
        let json = serde_json::to_string_pretty(&*log)?;
        std::fs::write(path, json)?;
        Ok(())
    }
    
    /// Load training log from disk
    pub fn load_training_log(&self, path: &std::path::Path) -> Result<()> {
        if path.exists() {
            let json = std::fs::read_to_string(path)?;
            let log: Vec<TeacherLog> = serde_json::from_str(&json)?;
            *self.training_log.lock().unwrap() = log;
        }
        Ok(())
    }
    
    /// Check if Ollama is available
    pub fn is_available(&self) -> bool {
        self.ollama_available
    }
    
    /// Get training log count
    pub fn training_count(&self) -> usize {
        self.training_log.lock().unwrap().len()
    }
    
    /// Get Student-only response (Liquid Core pattern-based inference)
    /// This exposes student_inference publicly for dual-response display
    pub fn get_student_response(&self, input: &str) -> String {
        let confidence = self.estimate_student_confidence(input);
        self.student_inference(input, confidence)
    }
    
    /// Estimate Student confidence based on input pattern matching
    /// Returns 0.0-1.0 where higher = more confident the Student can handle this
    pub fn estimate_student_confidence(&self, input: &str) -> f32 {
        let input_lower = input.to_lowercase();
        
        // High confidence patterns (Student knows these well)
        let high_conf_patterns = [
            "type ", "say ", "speak ", "open ", "click", 
            "hello", "hi", "hey", "help", "status"
        ];
        
        // Check if input matches known patterns
        for pattern in high_conf_patterns {
            if input_lower.contains(pattern) {
                return 0.8; // High confidence for known commands
            }
        }
        
        // Medium confidence for short, simple inputs
        if input.len() < 15 {
            return 0.5;
        }
        
        // Low confidence for complex queries
        if input.contains('?') || input.len() > 50 {
            return 0.2;
        }
        
        // Default medium-low confidence
        0.35
    }
    
    /// Get the training log for display in the UI
    pub fn get_training_log(&self) -> Vec<TeacherLog> {
        self.training_log.lock().unwrap().clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_fallback_responses() {
        let teacher = Teacher::new(TeacherConfig::default());
        
        let resp = teacher.fallback_response("hello");
        assert!(resp.contains("NEURO-MAC"));
        
        let resp = teacher.fallback_response("type hello world");
        assert!(resp.contains("ACTION: TYPE"));
    }
    
    #[test]
    fn test_action_parsing() {
        let teacher = Teacher::new(TeacherConfig::default());
        
        let response = "I'll help you with that.\nACTION: TYPE \"hello\"\nDone!";
        let actions = teacher.parse_actions(response);
        
        assert_eq!(actions.len(), 1);
        assert!(actions[0].contains("TYPE"));
    }
}

