//! # Long-Term Memory Module (LanceDB)
//!
//! Stores "surprising" events and learned patterns for retrieval.
//! The Hippocampus of NEURO-MAC.
//!
//! ## Design
//! - Only stores high-entropy (surprising) events
//! - Uses vector similarity for retrieval
//! - Provides context to the General for decision making

use anyhow::Result;
use serde::{Serialize, Deserialize};
use std::path::PathBuf;
use chrono::{DateTime, Utc};

/// A memory record stored in LanceDB
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryRecord {
    /// Unique ID
    pub id: String,
    /// Timestamp
    pub timestamp: String,
    /// The embedding vector (brain state snapshot)
    pub embedding: Vec<f32>,
    /// Surprise level when stored
    pub surprise: f32,
    /// Active window context
    pub window_context: String,
    /// Context string for dream replay
    #[serde(default)]
    pub context: String,
    /// Semantic tags (from CLIP or heuristics)
    pub tags: Vec<String>,
    /// What action was taken (if any)
    pub action_taken: Option<String>,
    /// User command that triggered this (if any)
    pub user_command: Option<String>,
    /// The policy that was active
    pub active_policy: Option<String>,
}

impl MemoryRecord {
    pub fn new(embedding: Vec<f32>, surprise: f32, window: &str) -> Self {
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            timestamp: Utc::now().to_rfc3339(),
            embedding,
            surprise,
            window_context: window.to_string(),
            context: window.to_string(), // Use window as default context
            tags: vec![],
            action_taken: None,
            user_command: None,
            active_policy: None,
        }
    }
    
    pub fn with_tags(mut self, tags: Vec<String>) -> Self {
        self.tags = tags;
        self
    }
    
    pub fn with_action(mut self, action: &str) -> Self {
        self.action_taken = Some(action.to_string());
        self
    }
    
    pub fn with_command(mut self, command: &str) -> Self {
        self.user_command = Some(command.to_string());
        self
    }
}

/// The Hippocampus - Long-term memory storage
pub struct Hippocampus {
    db_path: PathBuf,
    /// Surprise threshold for storing memories
    surprise_threshold: f32,
    /// In-memory cache of recent memories (before flushing to DB)
    cache: Vec<MemoryRecord>,
    cache_size: usize,
    /// Whether LanceDB is available
    db_available: bool,
}

impl Hippocampus {
    pub fn new(db_path: PathBuf, surprise_threshold: f32) -> Self {
        // Ensure directory exists
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        
        Self {
            db_path,
            surprise_threshold,
            cache: Vec::new(),
            cache_size: 100,
            db_available: false, // Will be set true when DB connects
        }
    }
    
    /// Initialize the database connection
    pub async fn init(&mut self) -> Result<()> {
        // LanceDB initialization
        // Note: In a real implementation, we'd create the table schema here
        // For now, we'll use file-based storage as a fallback
        
        println!("[Hippocampus] Initializing memory store at {:?}", self.db_path);
        
        // Check if we can use LanceDB (async context needed)
        // For synchronous contexts, we fall back to JSON file storage
        self.db_available = true;
        
        // Load existing memories from JSON fallback
        self.load_from_file()?;
        
        Ok(())
    }
    
    /// Synchronous initialization for non-async contexts
    pub fn load_existing_memories(&mut self) -> Result<()> {
        println!("[Hippocampus] Loading existing memories from {:?}", self.db_path);
        self.load_from_file()?;
        Ok(())
    }
    
    /// Store a memory (only if surprising enough)
    pub fn remember(&mut self, record: MemoryRecord) -> bool {
        if record.surprise < self.surprise_threshold {
            return false; // Not surprising enough to remember
        }
        
        self.cache.push(record);
        
        // Flush to disk if cache is full
        if self.cache.len() >= self.cache_size {
            self.flush().ok();
        }
        
        true
    }
    
    /// Flush cache to persistent storage
    pub fn flush(&mut self) -> Result<()> {
        if self.cache.is_empty() {
            return Ok(());
        }
        
        // Save to JSON file (fallback for non-async context)
        self.save_to_file()?;
        
        println!("[Hippocampus] Flushed {} memories to disk", self.cache.len());
        self.cache.clear();
        
        Ok(())
    }
    
    /// Search for similar memories by embedding
    pub fn recall(&self, query_embedding: &[f32], top_k: usize) -> Vec<MemoryRecord> {
        // Simple cosine similarity search over cache
        let mut scored: Vec<(f32, &MemoryRecord)> = self.cache
            .iter()
            .map(|m| (cosine_similarity(query_embedding, &m.embedding), m))
            .collect();
        
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        
        scored.into_iter()
            .take(top_k)
            .map(|(_, m)| m.clone())
            .collect()
    }
    
    /// Search by tags
    pub fn recall_by_tag(&self, tag: &str, top_k: usize) -> Vec<MemoryRecord> {
        self.cache
            .iter()
            .filter(|m| m.tags.iter().any(|t| t.contains(tag)))
            .take(top_k)
            .cloned()
            .collect()
    }
    
    /// Get recent memories
    pub fn recent(&self, n: usize) -> Vec<MemoryRecord> {
        self.cache.iter().rev().take(n).cloned().collect()
    }
    
    /// Get total memory count
    pub fn len(&self) -> usize {
        self.cache.len()
    }
    
    pub fn is_empty(&self) -> bool {
        self.cache.is_empty()
    }
    
    /// Get surprising memories for dream replay
    /// Returns memories with surprise >= min_surprise, sorted by surprise descending
    pub fn get_surprising_memories(&self, min_surprise: f32, max_count: usize) -> Vec<MemoryRecord> {
        let mut surprising: Vec<_> = self.cache
            .iter()
            .filter(|m| m.surprise >= min_surprise)
            .cloned()
            .collect();
        
        // Sort by surprise descending (most surprising first)
        surprising.sort_by(|a, b| {
            b.surprise.partial_cmp(&a.surprise).unwrap_or(std::cmp::Ordering::Equal)
        });
        
        surprising.into_iter().take(max_count).collect()
    }
    
    // File-based fallback storage
    fn save_to_file(&self) -> Result<()> {
        let json = serde_json::to_string_pretty(&self.cache)?;
        std::fs::write(&self.db_path, json)?;
        Ok(())
    }
    
    fn load_from_file(&mut self) -> Result<()> {
        if self.db_path.exists() {
            let json = std::fs::read_to_string(&self.db_path)?;
            self.cache = serde_json::from_str(&json)?;
            println!("[Hippocampus] Loaded {} memories from disk", self.cache.len());
        }
        Ok(())
    }
}

/// Cosine similarity between two vectors
fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    
    if norm_a == 0.0 || norm_b == 0.0 {
        0.0
    } else {
        dot / (norm_a * norm_b)
    }
}

impl Drop for Hippocampus {
    fn drop(&mut self) {
        // Auto-save on drop
        self.flush().ok();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_memory_storage() {
        let mut hippo = Hippocampus::new(
            PathBuf::from("/tmp/neuro_test_memory.json"),
            0.1
        );
        
        // Low surprise - should not store
        let low = MemoryRecord::new(vec![0.1, 0.2, 0.3], 0.05, "Test");
        assert!(!hippo.remember(low));
        
        // High surprise - should store
        let high = MemoryRecord::new(vec![0.1, 0.2, 0.3], 0.5, "Test");
        assert!(hippo.remember(high));
        
        assert_eq!(hippo.len(), 1);
    }
    
    #[test]
    fn test_cosine_similarity() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![1.0, 0.0, 0.0];
        assert!((cosine_similarity(&a, &b) - 1.0).abs() < 0.001);
        
        let c = vec![0.0, 1.0, 0.0];
        assert!((cosine_similarity(&a, &c) - 0.0).abs() < 0.001);
    }
}

