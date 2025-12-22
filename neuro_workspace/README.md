# NEURO-MAC: Bio-Mimetic Local Agent

The foundation for an "Always-On" macOS Agent, powered by a 10M-neuron Sparse Liquid Mixture of Experts (H-LMoE).

---

## 🚀 Master Launch Guide

The system is organized into a modular workspace. You can run the full Dashboard (Master Control) or individual sub-system demos.

### 1. The Dashboard (Master Controller)
The **Dashboard** is a Tauri-based desktop app that serves as the Mission Control for the agent. It provides real-time telemetry, brain activity heatmaps, and a master Start/Stop toggle.

**Requirements:** [Node.js](https://nodejs.org/) and [Rust](https://rustup.rs/).

**To Launch:**
```bash
cd neuro_dashboard
npm install
npm run tauri dev
```
*Note: The first launch will compile the Rust backend and the frontend assets. This may take a minute.*

---

### 2. Sub-System Demos (CLI)
You can run individual modules from the root workspace using `cargo run`.

#### 👁️ Vision & Proprioception
Captures your screen and mouse position, feeding them into a Liquid Reservoir to detect "Surprise" (Novelty).
```bash
cargo run -p neuro_cli --bin vision_demo
```

#### 🧠 The Hive (Large-Scale Brain)
Visualizes the Gating Network switching between 100+ experts in real-time.
```bash
cargo run -p neuro_cli --bin hive_demo
```

#### 🦾 Virtual Motor (Physical Action)
Demonstrates the agent safely typing and moving the mouse (with a 2-second countdown).
```bash
cargo run -p neuro_cli --bin motor_demo
```

#### 🔊 Vocal Cords (DSP Speech)
Synthesizes robotic tones and melodic sequences purely from mathematical waveforms.
```bash
cargo run -p neuro_cli --bin voice_demo
```

---

## 🏗️ Project Architecture

| Crate | Role | Technology |
| :--- | :--- | :--- |
| `neuro_core` | **The Brain** | H-LMoE, Liquid State Machines, Safetensors. |
| `neuro_sensors` | **The Eyes** | `screenshots`, CLIP-style Semantic Encoding. |
| `neuro_motor` | **The Body** | `enigo`, Safety Reflex Layer. |
| `neuro_voice` | **The Voice** | `fundsp`, `rodio` (Pure Rust DSP). |
| `neuro_dashboard`| **The Interface** | Tauri v2, Glassmorphism, real-time telemetry. |

---

## 🛡️ Safety & Controls
NEURO-MAC is designed with a **Safety-First** philosophy:
1.  **Safety Layer**: Every motor action is validated against user-defined constraints (e.g., max typing speed).
2.  **Master Kill-switch**: The Dashboard provides a global "Stop Agent" toggle.
3.  **Local-Only**: All neural weights and sensory data stay on your machine.

---

## 📅 Version Info
- **Foundation v2.0.0**: Completed December 21, 2024.
- **Blueprint**: See `Blueprint.MD` for technical specs.
