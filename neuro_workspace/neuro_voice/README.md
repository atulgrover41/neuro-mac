# neuro_voice: The Voice

Pure Rust DSP-based vocal synthesis.

### Features
- **VocalCords**: Encapsulates `fundsp` graphs for real-time waveform generation.
- **Mathematical Speech**: Generates audio (Sawtooth, Lowpass, Sine) without external assets.
- **Melodic Sequences**: Supports MIDI-based interval synthesis for robotic "singing".

### Usage
```rust
use neuro_voice::VocalCords;

let voice = VocalCords::new();
voice.synthesize_tone(440.0, 1.0).unwrap();
```

### Verification
Run the Voice synthesis demo:
```bash
cargo run -p neuro_cli --bin voice_demo
```
