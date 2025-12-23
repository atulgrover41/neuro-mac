//! # Proprioception (Motor State Sensing)
//!
//! Provides the agent's sense of its own "body" position:
//! - Mouse position (absolute and delta)
//! - Last key pressed
//! - Active window context
//!
//! This feeds into the Liquid Brain for learning motor patterns.

use core_graphics::display::CGDisplay;
use core_graphics::event::CGEvent;
use core_graphics::event_source::{CGEventSource, CGEventSourceStateID};
use std::time::Instant;

/// Motor state snapshot
#[derive(Clone, Debug, Default)]
pub struct MotorState {
    /// Normalized mouse X (0.0 - 1.0)
    pub mouse_x: f64,
    /// Normalized mouse Y (0.0 - 1.0)
    pub mouse_y: f64,
    /// Delta X since last sample
    pub delta_x: f64,
    /// Delta Y since last sample
    pub delta_y: f64,
    /// Absolute mouse X in pixels
    pub abs_x: f64,
    /// Absolute mouse Y in pixels
    pub abs_y: f64,
    /// Last key pressed (as u8 keycode)
    pub last_key: u8,
    /// Time since last key press (seconds)
    pub key_age: f64,
    /// Active window title
    pub active_window: String,
}

impl MotorState {
    /// Convert to a fixed-size feature vector for the Liquid Brain
    /// Returns 32-dimensional vector
    pub fn to_features(&self) -> Vec<f32> {
        let mut features = Vec::with_capacity(32);
        
        // Position features (4)
        features.push(self.mouse_x as f32);
        features.push(self.mouse_y as f32);
        features.push(self.delta_x as f32);
        features.push(self.delta_y as f32);
        
        // Motion magnitude and direction (2)
        let motion_mag = ((self.delta_x * self.delta_x + self.delta_y * self.delta_y) as f32).sqrt();
        let motion_dir = (self.delta_y.atan2(self.delta_x) / std::f64::consts::PI) as f32;
        features.push(motion_mag.min(1.0));
        features.push(motion_dir);
        
        // Key encoding (8) - one-hot-ish encoding of key ranges
        let key = self.last_key as f32 / 255.0;
        features.push(key);
        features.push(if self.last_key >= 65 && self.last_key <= 90 { 1.0 } else { 0.0 }); // A-Z
        features.push(if self.last_key >= 48 && self.last_key <= 57 { 1.0 } else { 0.0 }); // 0-9
        features.push(if self.last_key == 32 { 1.0 } else { 0.0 }); // Space
        features.push(if self.last_key == 13 || self.last_key == 10 { 1.0 } else { 0.0 }); // Enter
        features.push(if self.last_key == 8 || self.last_key == 127 { 1.0 } else { 0.0 }); // Backspace
        features.push((1.0 - (self.key_age as f32).min(5.0) / 5.0).max(0.0)); // Key recency
        features.push(if self.key_age < 0.5 { 1.0 } else { 0.0 }); // Recent key flag
        
        // Screen region encoding (4) - which quadrant
        features.push(if self.mouse_x < 0.5 { 1.0 } else { 0.0 }); // Left half
        features.push(if self.mouse_y < 0.5 { 1.0 } else { 0.0 }); // Top half
        features.push((self.mouse_x * 2.0 - 1.0) as f32); // X centered
        features.push((self.mouse_y * 2.0 - 1.0) as f32); // Y centered
        
        // Window context hash (8) - simple character frequency
        let window_lower = self.active_window.to_lowercase();
        let window_features: Vec<f32> = "aeioustnd".chars()
            .take(8)
            .map(|c| {
                let count = window_lower.matches(c).count();
                (count as f32).min(3.0) / 3.0
            })
            .collect();
        features.extend(window_features);
        
        // Pad to 32 if needed
        while features.len() < 32 {
            features.push(0.0);
        }
        
        features.truncate(32);
        features
    }
}

/// Proprioception sensor for motor state
pub struct Proprioception {
    display: CGDisplay,
    last_mouse: (f64, f64),
    last_key: u8,
    last_key_time: Instant,
    screen_width: f64,
    screen_height: f64,
}

impl Proprioception {
    pub fn new() -> Self {
        let display = CGDisplay::main();
        let width = display.pixels_wide() as f64;
        let height = display.pixels_high() as f64;
        
        Self {
            display,
            last_mouse: (0.5, 0.5),
            last_key: 0,
            last_key_time: Instant::now(),
            screen_width: width,
            screen_height: height,
        }
    }

    /// Sample the current motor state
    pub fn sample(&mut self) -> MotorState {
        let (norm_x, norm_y, abs_x, abs_y) = self.get_mouse_position();
        let (delta_x, delta_y) = (norm_x - self.last_mouse.0, norm_y - self.last_mouse.1);
        self.last_mouse = (norm_x, norm_y);
        
        MotorState {
            mouse_x: norm_x,
            mouse_y: norm_y,
            delta_x,
            delta_y,
            abs_x,
            abs_y,
            last_key: self.last_key,
            key_age: self.last_key_time.elapsed().as_secs_f64(),
            active_window: self.get_active_window(),
        }
    }

    /// Returns the Mouse Coordinates (Normalized 0.0 - 1.0) and absolute
    fn get_mouse_position(&self) -> (f64, f64, f64, f64) {
        let source = match CGEventSource::new(CGEventSourceStateID::HIDSystemState) {
            Ok(s) => s,
            Err(_) => return (0.5, 0.5, self.screen_width / 2.0, self.screen_height / 2.0),
        };
        
        match CGEvent::new(source) {
            Ok(event) => {
                let point = event.location();
                let norm_x = (point.x / self.screen_width).clamp(0.0, 1.0);
                let norm_y = (point.y / self.screen_height).clamp(0.0, 1.0);
                (norm_x, norm_y, point.x, point.y)
            }
            Err(_) => (0.5, 0.5, self.screen_width / 2.0, self.screen_height / 2.0),
        }
    }

    /// Returns the Mouse Coordinates (Normalized 0.0 - 1.0)
    pub fn get_mouse_coords(&self) -> (f64, f64) {
        let (norm_x, norm_y, _, _) = self.get_mouse_position();
        (norm_x, norm_y)
    }
    
    /// Record a key press (called externally when key events are captured)
    pub fn record_key(&mut self, keycode: u8) {
        self.last_key = keycode;
        self.last_key_time = Instant::now();
    }

    /// Returns the active window title.
    /// Note: This requires Accessibility permissions on macOS.
    pub fn get_active_window(&self) -> String {
        // Full implementation would use CGWindowListCopyWindowInfo
        // For now, return a basic placeholder
        // TODO: Implement proper window info extraction
        "Active".to_string()
    }
    
    /// Get screen dimensions
    pub fn screen_size(&self) -> (f64, f64) {
        (self.screen_width, self.screen_height)
    }
}

impl Default for Proprioception {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_motor_state_features() {
        let state = MotorState {
            mouse_x: 0.5,
            mouse_y: 0.5,
            delta_x: 0.1,
            delta_y: -0.05,
            abs_x: 1280.0,
            abs_y: 800.0,
            last_key: 65, // 'A'
            key_age: 0.2,
            active_window: "Safari".to_string(),
        };
        
        let features = state.to_features();
        assert_eq!(features.len(), 32);
        
        // Check mouse position
        assert!((features[0] - 0.5).abs() < 0.01);
        assert!((features[1] - 0.5).abs() < 0.01);
    }
}
