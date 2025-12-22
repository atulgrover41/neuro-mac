use anyhow::Result;
use neuro_voice::VocalCords;

fn main() -> Result<()> {
    println!("=== NEURO-MAC: Phase 4 Voice Demo ===");
    println!("Initializing Vocal Cords (DSP Synthesis)...");

    let voice = VocalCords::new();

    println!("Synthesizing Startup Tone (440Hz)...");
    voice.synthesize_tone(440.0, 0.5)?;

    println!("Synthesizing AI sequence (Singing)...");
    // F4, G4, A4 (Robot song)
    let melody = vec![65.0, 67.0, 69.0, 72.0]; // MIDI Notes
    voice.sing(&melody, 0.3)?;

    println!("Voice Demo Complete.");
    Ok(())
}
