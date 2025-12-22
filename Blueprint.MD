

# PRD: Project NEURO-MAC (Bio-Mimetic Local Agent)

**Version:** 2.0.0
**Date:** 2024-12-21
**Target Hardware:** Apple Mac Mini (M1/M2/M3 Series)
**Language:** Rust (2024 Edition)
**Status:** **Foundation Complete** (Phases 1-5 Verified)

---

## 🏗️ Implementation Status (v2.0.0)

| Module | Status | Feature |
| :--- | :--- | :--- |
| **Cortex** | ✅ **COMPLETE** | 1,000 Expert H-LMoE (Sparse Liquid Brain) with Disk Offloading. |
| **Sensors** | ✅ **COMPLETE** | Screen capture, Mouse tracking, and Semantic Vision (Pixel Hash + CLIP). |
| **Motor** | ✅ **COMPLETE** | Virtual keyboard/mouse (`enigo`) with a mandatory `SafetyLayer`. |
| **Voice** | ✅ **COMPLETE** | DSP-based Vocal Synthesis (`fundsp`) - Mathematical speech. |
| **Interface**| ✅ **COMPLETE** | Tauri Dashboard (Telemetry heatmap + Master Control). |
| **Logic** | 🛠️ *PENDING* | Autonomous task decomposition and Goal-seeking loop. |

---

## 1. Project Vision & Goals

### 1.1 High-Level Objective
Build a "Always-On" Desktop Agent that exists as a background process on macOS. Unlike Large Language Models (LLMs) which are static text predictors, this agent is a **Dynamical System** that:
1.  **Learns continuously** via interaction (Online Learning).
2.  **Runs locally** with minimal resource footprint (<4GB RAM).
3.  **Operates in Real-Time** (<10ms control loop).
4.  **Generalizes** basic computer skills while **Specializing** to the specific user.

### 1.2 The "New Thing" (Differentiation)
| Feature | Traditional LLM | NEURO-MAC (Our Design) |
| :--- | :--- | :--- |
| **Architecture** | Transformer (Attention Blocks) | **Liquid State Machine (Neural ODEs)** |
| **Learning** | Backpropagation (Offline, Expensive) | **Block-Diagonal RLS (Online, Instant)** |
| **Memory** | Context Window (Finite, Expensive) | **Vector DB + Recurrent State (Infinite, Cheap)** |
| **Logic** | Probability (Next Token) | **Active Inference (Goal Seeking)** |

---

## 2. System Architecture

The system is designed as a **Hierarchical Control Loop** composed of three independent Rust modules (Crates).

### Module A: The Cortex (The Core Brain)
*   **Role:** Processing, State Maintenance, and Prediction.
*   **Component:** **Liquid Neural Network (LNN)**.
*   **Math:** The core is a Reservoir of $N$ neurons (e.g., $N=5000$) connected sparsely. The state $x(t)$ evolves according to a differential equation:
    $$ \frac{dx}{dt} = -\frac{x}{\tau} + \tanh(W_{in}u(t) + W_{rec}x(t)) $$
*   **Why:** This equation allows the model to handle "Time" naturally. It understands that 1 second of silence is different from 10 seconds of silence.

### Module B: The Plasticity Engine (The Learner)
*   **Role:** Updating weights instantly to learn from mistakes.
*   **Algorithm:** **Block-Diagonal Recursive Least Squares (RLS)**.
*   **Problem Clarrification:** Standard RLS is $O(N^2)$. For 5000 neurons, inverting a $5000 \times 5000$ matrix at 100Hz is impossible on a Mac Mini.
*   **The Fix:** We use **Sparsity & Modularity**.
    *   The Reservoir is partitioned into $K$ blocks (e.g., 50 blocks of 100 neurons).
    *   RLS is applied locally to each block.
    *   **Cost:** $50 \times O(100^2)$ operations $\approx$ 1/50th of the computational load.
*   **Mechanism:**
    *   *Input:* Prediction $y_{pred}$, Reality $y_{true}$.
    *   *Action:* Update Output Weights $W_{out}$ instantly to minimize error.

### Module C: The Hippocampus (The Memory)
*   **Role:** Long-term storage of "Surprising" events.
*   **Component:** **LanceDB** (Embedded Vector Store).
*   **Logic:** The system does NOT store everything. It uses an **Entropy Trigger**:
    *   If Prediction Error > Threshold $\rightarrow$ Save State to DB.
    *   If Prediction Error $\approx$ 0 $\rightarrow$ Discard (Routine event).

---

## 3. Detailed Functional Requirements

### 3.1 The Sensory System (Multimodal Inputs)
The agent must ingest multiple data streams into a single **Latent Vector**.

*   **R1.1 Visual Cortex (The "Frozen Retina"):**
    *   **Tech:** `CoreML` (running on Apple Neural Engine).
    *   **Model:** **MobileCLIP** (Quantized) or **SigLIP**.
    *   **Why:** A random projection is blind to semantics. We need the agent to know that a "Trash Can" is a "Trash Can" from Day 1.
    *   **Workflow:**
        1.  Screen Input (Pixels) $\rightarrow$ MobileCLIP (ANE) $\rightarrow$ **Semantic Vector (512-dim)**.
        2.  This vector acts as the "Concept" input to the Liquid Reservoir.
    *   **Benefit:** Zero-shot understanding of UI elements (Grounding Language to Pixels).

*   **R1.2 Auditory Cortex (Voice/System Audio):**
    *   **Tech:** `cpal` (Rust Audio) for raw stream.
    *   **Processing:** 
        1.  **Raw Tone:** FFT (Fast Fourier Transform) fed to Reservoir (to detect emotion/urgency).
        2.  **Semantic:** `whisper-rs` (quantized) runs only when "Voice Activity" is detected to convert Speech $\rightarrow$ Text Embeddings.

*   **R1.3 Proprioception (System State):**
    *   **Input:** Active Window Title, Mouse Coordinates, CPU Load.
    *   **Why:** The agent must know "I am currently in VS Code" vs "I am in YouTube."

### 3.2 The Motor System (Action & Tools)
The agent interacts with the OS via "Effectors."

*   **R2.1 The Actuators:**
    *   **Mouse:** `enigo` for coordinate-based movement.
    *   **Keyboard (The "Muscle Memory" Approach):** 
        *   Text is not generated as tokens. It is generated as **Motor Targets**.
        *   The Agent views the keyboard as a 2D map. To type "H", it moves its "Virtual Finger" to the coordinates of the "H" key.
        *   **Benefit:** This allows the agent to learn shortcuts, rhythms, and IDE auto-complete behaviors naturally.
    *   **Shell:** `std::process::Command` to execute Sandbox Terminal commands.

*   **R2.2 The Safety Valve (CRITICAL):**
    *   Before *any* physical action is executed, it passes through the **Simulation Layer**.
    *   The model predicts the result of the action.
    *   If **Risk Score > 0.5**, the action is blocked, and the agent asks the user: *"I plan to execute `rm -rf`. Confirm?"*

### 3.3 The User Interface (The "Neuro-Dashboard")
*   **Tech Stack:** **Tauri** (Rust backend + Web frontend) for minimal resource usage.
*   **Goal:** Visualize the "Mind" of the agent to build trust.

#### 3.3.1 Tab 1: The "EKG" (Vital Signs)
*   **Visual:** A scrolling line graph (Heartbeat monitor).
*   **Metric:** Active Inference "Surprise" (Prediction Error).
*   **Interpretation:**
    *   **Green Flatline:** "Routine Mode. I know exactly what you are doing."
    *   **Red Spikes:** "Plasticity Mode. You did something new! I am learning."

#### 3.3.2 Tab 2: The "Brain Scan" (Heatmap)
*   **Visual:** A 10x10 Grid representing the Reservoir's Modular Blocks.
*   **Metric:** Neural Activity Level per Block.
*   **Interpretation:** Shows which "parts" of the brain are active (e.g., Block 1-10 for Vision, Block 50-60 for Coding).

#### 3.3.3 Tab 3: The "Mirror" (Vocal Analysis)
*   **Visual:** Dual Waveform overlay.
    *   **Blue Line:** User's Voice.
    *   **Orange Line:** Agent's Internal Simulation/Prediction.
*   **Goal:** When lines overlap, the agent has effectively "cloned" your intent/tone.

#### 3.3.4 Tab 4: The Chat & Memory Log
*   **Feature:** **"Why did you do that?"**
    *   Right-click any action in the log.
    *   **Response:** Logic tracing from LanceDB.
    *   *Example:* "I opened Terminal because at 10:00 PM on Sundays, you usually deploy code."

---

## 4. The Generalization Strategy (Transfer Learning)

To satisfy the requirement of "Sharing with your sister," we implement **Split-Weight Architecture**.

### 4.1 The "Core" (Shared)
*   **File:** `neuro_core_v1.bin`
*   **Contains:**
    *   Reservoir Weights ($W_{rec}$, $W_{in}$).
    *   General Vision/Audio Projections.
    *   "Base Skills" Readout (e.g., Understanding English, Basic UI navigation).
*   **Status:** Read-Only during normal operation. Updated only during "Sleep Consolidation."

### 4.2 The "Adapter" (Personal)
*   **File:** `user_atul.adapter`
*   **Contains:**
    *   **RLS Covariance Matrix:** The mathematical history of *your* specific corrections.
    *   **Bias Weights:** Personal preferences.
    *   **Vector DB Path:** Reference to your private LanceDB folder.
*   **Mechanism:**
    $$ Output = (W_{core} \times State) + (W_{adapter} \times State) $$
*   **Sharing Workflow:** You send the `neuro_core_v1.bin` to your sister. She generates a new `user_sister.adapter`.

---

## 5. Technical Stack (The "How")

### 5.1 Rust Crate Dependencies (`Cargo.toml`)

```toml
[dependencies]
# ML & Math
candle-core = { version = "0.3", features = ["metal"] } # The Engine
candle-nn = "0.3"
ndarray = "0.15" # Linear Algebra for RLS

# System & Hardware
cpal = "0.15" # Audio Input
rodio = "0.17" # Audio Output
core-graphics = "0.22" # Screen Capture
enigo = "0.1" # Keyboard/Mouse Control

# Async & Runtime
tokio = { version = "1", features = ["full"] } # Event Loop
anyhow = "1.0"

# Storage
lancedb = "0.4" # Vector Memory
# UI
iced = "0.10" # OR Tauri for the Neuro-Dashboard
serde = { version = "1.0", features = ["derive"] }
serde_json = "1.0"
dioxus = "0.4" # Or Tauri for the GUI
```

### 5.2 Performance Constraints on Mac Mini
*   **Memory Budget:**
    *   Reservoir (Float32): ~200MB.
    *   Vector DB Cache: ~500MB.
    *   Whisper/TTS Models: ~1GB.
    *   **Total:** ~1.7GB (Leaves plenty for OS).
*   **Compute Budget:**
    *   Target: < 10% GPU Load on Metal (M1/M2).
    *   Inference tick: < 5ms.

---

## 6. Implementation Roadmap

### Phase 1: The Pulse (Week 1)
*   **Objective:** Get the Liquid Reservoir running in Rust on Metal.
*   **Deliverable:** A Rust binary that generates a chaotic liquid state and stabilizes it. No inputs yet.

### Phase 2: The Eyes (Week 2)
*   **Objective:** Connect Screen Capture to the Reservoir.
*   **Deliverable:** The agent watches your screen. You see a real-time graph of its "Neural Activity" reacting to you opening/closing windows.

### Phase 3: The Handshake (Week 3)
*   **Objective:** Implement RLS Learning.
*   **Deliverable:** The "Imitation Game." You move the mouse left; the agent predicts you will move it left. It starts minimizing the error.

### Phase 4: The Voice (Week 4)
*   **Objective:** Full Multimodal Loop.
*   **Deliverable:** You can say "Computer, watch this," perform a task, and then say "Computer, do it again."

---

## 7. Data Flow Algorithm (The "Game Loop")

This is the pseudo-code for the `main.rs` loop:

```rust
loop {
    // 1. SENSE
    let visual = screen.capture(); // Tensor[3, 224, 224]
    let audio = mic.capture(); // Tensor[1024]
    
    // 2. FUSE
    let input_vector = encoder.fuse(visual, audio);
    
    // 3. THINK (The Liquid Step)
    // Evolve the differential equation
    let brain_state = reservoir.forward(input_vector, dt); 
    
    // 4. PREDICT & SIMULATE
    let predicted_action = readout.predict(brain_state);
    let risk = safety_module.assess(predicted_action);
    
    // 5. ACT (If Safe)
    if risk < Threshold {
        motor.execute(predicted_action);
    }
    
    // 6. OBSERVE & LEARN (Auto-Improve)
    let actual_outcome = sensor.observe_next_frame();
    let error = actual_outcome - predicted_action;
    
    if error.abs() > 0.0 {
        // The RLS Magic: Instant Weight Update
        readout.rls_update(brain_state, error);
    }
    
    // 7. MEMORIZE (If Surprised)
    if error.abs() > High_Threshold {
        memory_db.save(brain_state, "high_entropy_event");
    }
    
    sleep(10ms); // Maintain 100Hz Control Loop
}
```

## 8. The Active Inference Equation (Why it obeys)

To ensure the agent is not just a "Mimic" but a "Servant," we modify the fundamental energy equation.

$$ E_{total} = \underbrace{(State_{pred} - State_{actual})}_{\text{Perception (Reality)}} + \lambda \underbrace{( State_{current} - State_{GOAL})}_{\text{Desire (Goal)}} $$

1.  **Force 1 (Reality):** "I must correctly predict the consequences of my actions." (Keeps the agent grounded).
2.  **Force 2 (Desire):** "I must act to make the Current State look like the Goal State."

**Example Workflow:**
1.  **User:** "Open Spotify."
2.  **Encoder:** Converts text "Open Spotify" $\rightarrow$ Target Visual Embedding $V_{goal}$ (Visual representation of Spotify App).
3.  **Gap:** $Brain State \neq V_{goal}$. Error is High.
4.  **Action:** The Brain fires motor neurons to click icons until the Screen matches $V_{goal}$.
5.  **Resolution:** Screen shows Spotify. $Brain State \approx V_{goal}$. Error drops. Agent rests.

## 9. Risk Mitigation (Biological Solutions)

To prevent the dynamic system from becoming unstable, we implement three "Neuro-Chemical" failsafes.

### 9.1 Solution A: "Liquid Inertia" (The Cmd+Tab Problem)
*   **Risk:** The Brain has "momentum" and keeps typing code for seconds after you switch to Spotify.
*   **Bio-Mechanism:** **Norepinephrine (Surprise Spike)**.
*   **Implementation:** **Adaptive Gain Control**.
    *   Monitor Pixel Difference ($\Delta P$) between frames.
    *   If $\Delta P < 10\%$: Gain $G = 1.0$ (Normal).
    *   If $\Delta P > 50\%$ (Scene Cut): Gain $G = 10.0$.
*   **Effect:** High gain makes the Reservoir dynamics run 10x faster for 1 tick, instantly "washing away" old context. The agent is "startled" into the new context.

### 9.2 Solution B: The "Hidden State" Trap (Spinning Wheel)
*   **Risk:** Agent clicks "Save" 50 times because the app is frozen (pixels aren't changing).
*   **Bio-Mechanism:** **Pain / Inhibition**.
*   **Implementation:** **Accessibility API Wait-State**.
    *   We query `AXUIElement` for the window status.
    *   If Cursor == "Busy" OR Window == "Not Responding":
        *   Fire **Inhibitory Neuron** ($I_{wait} = 1.0$).
        *   This neuron strictly zeroes out the Motor Cortex ($Action = 0$).
*   **Effect:** The agent is physically incapable of acting when the system is hanging. It mimics human patience.

### 9.3 Solution C: The Typing "Local Minima"
*   **Risk:** Agent gets stuck holding a key: "HHHHHH".
*   **Bio-Mechanism:** **Refractory Period**.
*   **Implementation:** **Split Motor Modes**.
    *   **Mouse:** Continuous Analog Control (LNN-driven).
    *   **Keyboard:** Discrete Probability Distribution + **Refractory Time**.
    *   **Rule:** Once a key fires, it enters a 50ms "Cooldown" where it cannot fire again.
*   **Effect:** Physically prevents key-spamming unless the intention signal is dangerously high.


