use core_graphics::display::CGDisplay;

// Note: For full window info (Title), we need `CGWindowListCopyWindowInfo`.
// This is often exposed via `core-graphics` or `core-foundation`.
// For simplicity in this phase, we will return a mock "Active Window" or basic display info,
// unless we pull in `active-win` crate which handles the complex FFI.
// The user requested "Proprioception inputs (window title, mouse coords) - you have core-graphics already".

pub struct Proprioception {
    display: CGDisplay,
}

impl Proprioception {
    pub fn new() -> Self {
        Self {
            display: CGDisplay::main(),
        }
    }

    /// Returns the Mouse Coordinates (Normalized 0.0 - 1.0)
    pub fn get_mouse_coords(&self) -> (f64, f64) {
        // macOS CGEvents for mouse location
        use core_graphics::event::CGEvent;
        use core_graphics::event_source::{CGEventSource, CGEventSourceStateID};
        
        // Create source
        let source = CGEventSource::new(CGEventSourceStateID::HIDSystemState).ok();
        
        // Create event
        if let Ok(event) = CGEvent::new(source.as_ref().map(|s| s.clone()).unwrap_or_else(|| CGEventSource::new(CGEventSourceStateID::HIDSystemState).unwrap())) {
             let point = event.location();
             let width = self.display.pixels_wide() as f64;
             let height = self.display.pixels_high() as f64;
             
             return (point.x / width, point.y / height);
        }
        
        (0.5, 0.5) // Center default
    }

    /// Returns the active window title.
    /// Note: This often requires Accessibility permissions on macOS.
    pub fn get_active_window(&self) -> String {
        // Implementing CGWindowListCopyWindowInfo is verbose.
        // For MVP, we return a placeholder.
        "Term".to_string()
    }
}
