# neuro_core: The Brain

This crate implements the **Sparse Hierarchical Liquid Mixture of Experts (H-LMoE)**.

### Features
- **LiquidExpert**: A specialized Reservoir computing unit using Liquid Neural Network dynamics.
- **GatingNetwork**: A sparse router that selects the Top-K experts for any given input.
- **ExpertStorage**: Implements disk offloading to handle massive scale (1,000+ experts) within a 4GB RAM footprint.

### Usage
```rust
use neuro_core::hive::{LiquidHive, NeuroConfig};

// Initialize a brain with 1,000 experts
let config = NeuroConfig::default();
let hive = LiquidHive::new(config);
```

### Verification
Run the Hive scaling demo:
```bash
cargo run -p neuro_cli --bin hive_demo
```
