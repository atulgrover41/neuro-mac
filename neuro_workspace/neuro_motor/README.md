# neuro_motor: The Body

Provides safe OS interaction through simulated input.

### Features
- **VirtualMotor**: High-level API for typing, clicking, and mouse movement using `enigo`.
- **SafetyLayer**: Mandatory interceptor that blocks risky actions (e.g., restricted keys, high-frequency typing).
- **MotorIntent**: Enum-based abstraction of all physical actions.

### Usage
```rust
use neuro_motor::{VirtualMotor, MotorIntent};

let mut motor = VirtualMotor::new();
motor.act(MotorIntent::TypeText("Safe action".to_string())).unwrap();
```

### Verification
Run the Motor safety demo:
```bash
cargo run -p neuro_cli --bin motor_demo
```
