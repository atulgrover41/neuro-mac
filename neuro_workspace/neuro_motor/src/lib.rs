use anyhow::{Result, anyhow};
use enigo::{
    Button, Coordinate, Direction, Enigo, Key, Keyboard, Mouse, Settings,
};
use std::sync::{Arc, Mutex};

/// Represents a distinct action the brain wants to perform.
#[derive(Debug, Clone)]
pub enum MotorIntent {
    MouseMove { x: i32, y: i32 },
    MouseClick, // Left click
    TypeText(String),
    PressKey(String), // Simplified representation
}

/// Safety Layer to prevent "Robot Uprising" scenarios (or just bugs).
pub struct SafetyLayer {
    pub max_typing_length: usize,
    pub allow_mouse_movement: bool,
}

impl Default for SafetyLayer {
    fn default() -> Self {
        Self {
            max_typing_length: 50, // Don't let it write an essay in one tick
            allow_mouse_movement: true,
        }
    }
}

impl SafetyLayer {
    pub fn validate(&self, intent: &MotorIntent) -> Result<()> {
        match intent {
            MotorIntent::TypeText(text) => {
                if text.len() > self.max_typing_length {
                    return Err(anyhow!("Safety Violation: Typing length {} exceeds limit {}", text.len(), self.max_typing_length));
                }
            }
            MotorIntent::MouseMove { .. } | MotorIntent::MouseClick => {
                if !self.allow_mouse_movement {
                    return Err(anyhow!("Safety Violation: Mouse movement disabled"));
                }
            }
            _ => {}
        }
        Ok(())
    }
}

/// The Body. Executes actions on the OS.
pub struct VirtualMotor {
    enigo: Arc<Mutex<Enigo>>,
    safety: SafetyLayer,
}

impl VirtualMotor {
    pub fn new() -> Self {
        // Enigo 0.2: init with default settings
        let enigo = Enigo::new(&Settings::default()).expect("Failed to initialize Enigo");
        Self {
            enigo: Arc::new(Mutex::new(enigo)),
            safety: SafetyLayer::default(),
        }
    }

    /// Execute a motor intent safely.
    pub fn act(&mut self, intent: MotorIntent) -> Result<()> {
        // 1. Validate
        self.safety.validate(&intent)?;
        
        // 2. Execute
        let mut enigo = self.enigo.lock().map_err(|_| anyhow!("Internal Mutex Poisoned"))?;
        
        match intent {
            MotorIntent::MouseMove { x, y } => {
                // Coordinate::Abs for absolute positioning
                enigo.move_mouse(x, y, Coordinate::Abs).map_err(|e| anyhow!("Mouse Move Error: {:?}", e))?;
            }
            MotorIntent::MouseClick => {
                enigo.button(Button::Left, Direction::Click).map_err(|e| anyhow!("Click Error: {:?}", e))?;
            }
            MotorIntent::TypeText(text) => {
                enigo.text(&text).map_err(|e| anyhow!("Type Error: {:?}", e))?;
            }
            MotorIntent::PressKey(k) => {
                if k == "Enter" {
                    enigo.key(Key::Return, Direction::Click).map_err(|e| anyhow!("Key Error: {:?}", e))?;
                } else if k == "Space" {
                    enigo.key(Key::Space, Direction::Click).map_err(|e| anyhow!("Key Error: {:?}", e))?;
                }
            }
        }
        
        Ok(())
    }
    
    // ========================================================================
    // Convenience methods for direct use
    // ========================================================================
    
    /// Move mouse to absolute screen coordinates
    pub fn move_to(&mut self, x: i32, y: i32) {
        let _ = self.act(MotorIntent::MouseMove { x, y });
    }
    
    /// Click left mouse button
    pub fn click(&mut self) {
        let _ = self.act(MotorIntent::MouseClick);
    }
    
    /// Type text (with safety limits)
    pub fn type_text(&mut self, text: &str) {
        // Split long text into chunks to respect safety limits
        for chunk in text.chars().collect::<Vec<_>>().chunks(self.safety.max_typing_length) {
            let chunk_str: String = chunk.iter().collect();
            let _ = self.act(MotorIntent::TypeText(chunk_str));
        }
    }
    
    /// Press a key
    pub fn press_key(&mut self, key: &str) {
        let _ = self.act(MotorIntent::PressKey(key.to_string()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_safety_stops_long_text() {
        // We can test safety without needing Enigo backend (which might fail in CI)
        // by invoking validate directly.
        let safety = SafetyLayer::default();
        let long_text = "a".repeat(100);
        let intent = MotorIntent::TypeText(long_text);
        
        let result = safety.validate(&intent);
        assert!(result.is_err());
    }
}
