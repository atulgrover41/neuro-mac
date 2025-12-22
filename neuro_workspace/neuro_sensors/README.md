# neuro_sensors: The Eyes

Handles multimodal input streams and converts them into semantic latent vectors.

### Features
- **Visual Cortex**: High-frequency screen capture with surprise-based novelty detection.
- **Proprioception**: Real-time tracking of mouse coordinates and active window context.
- **Semantic Encoding**: Integrates with CLIP-style models for zero-shot UI understanding.

### Usage
```rust
use neuro_sensors::vision::ScreenRetina;

let mut retina = ScreenRetina::new(224, 224);
let frame = retina.capture_semantic();
```

### Verification
Run the Vision/Brain activity demo:
```bash
cargo run -p neuro_cli --bin vision_demo
```
