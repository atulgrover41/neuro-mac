use anyhow::Result;
use rodio::{Sink, buffer::SamplesBuffer, OutputStreamBuilder};
use fundsp::hacker::*;

/// The Voice Box. Uses DSP to synthesize sound.
pub struct VocalCords {
}

impl VocalCords {
    pub fn new() -> Self {
        Self {}
    }

    /// Generates a "Robot Voice" tone at a specific frequency and duration.
    /// Uses a Sawtooth wave filtered by a lowpass (simulating glottis + tract).
    pub fn synthesize_tone(&self, freq: f64, duration_secs: f64) -> Result<()> {
        // rodio 0.21: Use OutputStreamBuilder
        let stream = OutputStreamBuilder::open_default_stream()?;
        let sink = Sink::connect_new(stream.mixer());

        // fundsp 0.20: Use saw_hz and lowpass_hz
        let mut audio_graph = saw_hz(freq as f32) >> lowpass_hz(2000.0, 1.0);
        
        let sample_rate = 44100.0;
        let num_samples = (duration_secs * sample_rate) as usize;
        
        let mut samples: Vec<f32> = Vec::with_capacity(num_samples);
        for _ in 0..num_samples {
            // fundsp hacker prelude uses f64 by default
            let sample = audio_graph.get_mono() as f32;
            samples.push(sample);
        }

        let buffer = SamplesBuffer::new(1, sample_rate as u32, samples);
        sink.append(buffer);
        sink.sleep_until_end();

        Ok(())
    }
    
    /// Sings a sequence of notes (MIDI numbers)
    pub fn sing(&self, midi_notes: &[f64], beat_len: f64) -> Result<()> {
         let stream = OutputStreamBuilder::open_default_stream()?;
         let sink = Sink::connect_new(stream.mixer());
         
         let sample_rate = 44100.0;
         
         for &note in midi_notes {
             let freq = midi_hz(note);
             let duration = beat_len;
             
             // Simple graph: saw at freq filtered at 1500Hz
             let mut note_graph = saw_hz(freq as f32) >> lowpass_hz(1500.0, 1.0);
             
             let num_samples = (duration * sample_rate) as usize;
             let mut samples = Vec::with_capacity(num_samples);
             for _ in 0..num_samples {
                 samples.push(note_graph.get_mono() as f32);
             }
             
             let buffer = SamplesBuffer::new(1, sample_rate as u32, samples);
             sink.append(buffer);
         }
         
         sink.sleep_until_end();
         Ok(())
    }
}

// ============================================================================
// VocalSynth - High-level speech interface
// ============================================================================

/// A simple speech synthesizer that uses macOS TTS or DSP fallback
pub struct VocalSynth {
    use_system_tts: bool,
    cords: VocalCords,
}

impl VocalSynth {
    pub fn new() -> Result<Self> {
        Ok(Self {
            use_system_tts: true,  // Prefer macOS 'say' for natural speech
            cords: VocalCords::new(),
        })
    }
    
    /// Speak text using TTS or DSP
    pub fn speak(&self, text: &str) -> Result<()> {
        if self.use_system_tts {
            // Use macOS 'say' command for natural speech
            std::process::Command::new("say")
                .arg(text)
                .spawn()?;
            Ok(())
        } else {
            // Fallback: Play a tone sequence (robot-like)
            // Convert text length to a musical phrase
            let note_count = std::cmp::Ord::min(text.len(), 8);
            let notes: Vec<f64> = (0..note_count)
                .map(|i| 60.0 + (i as f64 * 2.0))  // C4 ascending scale
                .collect();
            self.cords.sing(&notes, 0.1)
        }
    }
    
    /// Speak with blocking (wait for completion)
    pub fn speak_blocking(&self, text: &str) -> Result<()> {
        if self.use_system_tts {
            std::process::Command::new("say")
                .arg(text)
                .status()?;
            Ok(())
        } else {
            self.speak(text)
        }
    }
    
    /// Play an acknowledgment beep
    pub fn beep(&self) -> Result<()> {
        self.cords.synthesize_tone(880.0, 0.1)
    }
    
    /// Play an error tone
    pub fn error_tone(&self) -> Result<()> {
        self.cords.synthesize_tone(220.0, 0.3)
    }
}
