use anyhow::Result;
use neuro_motor::{VirtualMotor, MotorIntent};
use std::thread::sleep;
use std::time::Duration;

fn main() -> Result<()> {
    println!("=== NEURO-MAC: Phase 4 Motor Demo ===");
    println!("Initializing Virtual Motor with Safety Layer...");

    let mut motor = VirtualMotor::new();

    // 1. Test Safety Violation
    println!("Testing Safety Layer (Should reject 100-char string)...");
    let long_intent = MotorIntent::TypeText("X".repeat(100));
    match motor.act(long_intent) {
        Err(e) => println!("Confirmed Safety Reject: {}", e),
        Ok(_) => println!("WARNING: Safety Layer Failed!"),
    }

    // 2. Test Safe Action
    println!("Preparing to type 'NEURO-MAC' in 2 seconds...");
    println!("Please click into a text field if you want to see the effect.");
    sleep(Duration::from_secs(2));

    println!("Action: Typing...");
    motor.act(MotorIntent::TypeText("NEURO-MAC ".to_string()))?;
    
    println!("\nMotor Demo Complete.");
    Ok(())
}
