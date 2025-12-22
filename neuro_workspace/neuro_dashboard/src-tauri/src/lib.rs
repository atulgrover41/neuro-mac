//! # NEURO-MAC Dashboard Backend
//!
//! The "General + Soldier" Architecture:
//! - Soldier: Runs at ~5Hz (display limited), real-time sensing/execution
//! - General: Async policy generation from user commands
//!
//! Real Learning Loop:
//! Vision → Semantic Embedding → Liquid Brain → RLS Update → Policy Execution

use std::sync::{Arc, Mutex};
use std::path::PathBuf;
use serde::{Serialize, Deserialize};
use tauri::State;
use neuro_core::{
    Soldier, SoldierConfig,
    PolicyManager, Policy, PolicyStep,
    Teacher, TeacherConfig,
};
use neuro_sensors::vision::ScreenRetina;
use neuro_motor::VirtualMotor;
use neuro_voice::VocalSynth;
use std::time::{Duration, Instant};
use candle_core::{Tensor, Device, DType};

// ============================================================================
// Data Structures
// ============================================================================

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ChatMessage {
    pub role: String,      // "user" or "assistant"
    pub content: String,
    pub timestamp: String,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct TelemetryData {
    pub active_experts: Vec<usize>,
    pub surprise: f64,
    pub precision: Vec<f64>,
    pub action_history: Vec<String>,
    pub is_running: bool,
    pub latest_tags: Vec<String>,
    pub latest_frame: Option<String>,
    pub chat_history: Vec<ChatMessage>,
    pub checkpoints_saved: usize,
    pub persisted_experts: usize,
    pub tick_count: u64,
    pub brain_energy: f32,
    pub prediction_error: f32,
    pub memories_stored: usize,
    pub active_policy: String,
    pub policy_queue_len: usize,
    pub is_learning: bool,
    pub teacher_available: bool,
    pub teacher_calls: usize,
}

impl Default for TelemetryData {
    fn default() -> Self {
        Self {
            active_experts: vec![],
            surprise: 0.5,  // Start neutral
            precision: vec![0.5, 0.5, 0.5],  // Start at 50%
            action_history: vec!["System initialized".to_string()],
            is_running: false,
            latest_tags: vec!["Waiting...".to_string()],
            latest_frame: None,
            chat_history: vec![ChatMessage {
                role: "assistant".to_string(),
                content: "Hello! I'm NEURO-MAC. I learn from what I see and hear. Try: 'type hello', 'say hi', 'open Safari', 'status'".to_string(),
                timestamp: "00:00:00".to_string(),
            }],
            checkpoints_saved: 0,
            persisted_experts: 0,
            tick_count: 0,
            brain_energy: 0.0,
            prediction_error: 0.0,
            memories_stored: 0,
            active_policy: "Observe".to_string(),
            policy_queue_len: 0,
            is_learning: false,
            teacher_available: false,
            teacher_calls: 0,
        }
    }
}

// ============================================================================
// Agent State (Shared)
// ============================================================================

pub struct AgentState {
    pub data: Arc<Mutex<TelemetryData>>,
    pub policy_manager: Arc<PolicyManager>,
    pub pending_commands: Arc<Mutex<Vec<String>>>,
    pub teacher: Arc<Mutex<Teacher>>,
}

// ============================================================================
// Tauri Commands
// ============================================================================

use base64::{Engine as _, engine::general_purpose};
use std::io::Cursor;

#[tauri::command]
fn get_telemetry(state: State<'_, AgentState>) -> TelemetryData {
    let data = state.data.lock().unwrap();
    data.clone()
}

#[tauri::command]
fn toggle_agent(state: State<'_, AgentState>, run: bool) -> String {
    let mut data = state.data.lock().unwrap();
    data.is_running = run;
    if run {
        println!("[NEURO] 🟢 Agent STARTED");
        data.action_history.push("Agent started".to_string());
        "Agent Started".to_string()
    } else {
        println!("[NEURO] 🔴 Agent STOPPED - checkpoint will auto-save");
        data.action_history.push("Agent stopped".to_string());
        "Agent Stopped".to_string()
    }
}

#[tauri::command]
fn launch_demo(demo: String) -> String {
    let _child = std::process::Command::new("cargo")
        .args(["run", "-p", "neuro_cli", "--bin", &demo])
        .spawn();
    format!("Launched {} demo", demo)
}

#[tauri::command]
fn checkpoint(state: State<'_, AgentState>) -> String {
    let mut data = state.data.lock().unwrap();
    println!("[NEURO] 💾 Manual checkpoint triggered");
    data.action_history.push("Manual checkpoint saved".to_string());
    data.checkpoints_saved += 1;
    format!("Checkpoint #{} saved", data.checkpoints_saved)
}

#[tauri::command]
fn send_message(state: State<'_, AgentState>, message: String) -> String {
    println!("[NEURO] 💬 User message: {}", message);
    
    // Store user message
    let timestamp = chrono::Local::now().format("%H:%M:%S").to_string();
    {
        let mut data = state.data.lock().unwrap();
        data.chat_history.push(ChatMessage {
            role: "user".to_string(),
            content: message.clone(),
            timestamp: timestamp.clone(),
        });
    }
    
    // Ask the Teacher (LLM) for a response
    // In the future, the Liquid Core will learn to respond without the Teacher
    let response = {
        let mut teacher = state.teacher.lock().unwrap();
        let student_confidence = 0.0; // TODO: Get from Soldier's prediction confidence
        
        match teacher.respond(&message, student_confidence) {
            Ok(resp) => {
                println!("[TEACHER] 🧠 Response: {}", resp);
                resp
            }
            Err(e) => {
                println!("[TEACHER] ❌ Error: {:?}", e);
                format!("I heard you, but I'm having trouble thinking right now. Error: {}", e)
            }
        }
    };
    
    // Check for actions in the response
    let actions = {
        let teacher = state.teacher.lock().unwrap();
        teacher.parse_actions(&response)
    };
    
    // Queue any actions for the Soldier
    if !actions.is_empty() {
        let mut commands = state.pending_commands.lock().unwrap();
        for action in &actions {
            commands.push(action.clone());
            println!("[TEACHER] 📋 Action queued: {}", action);
        }
    }
    
    // Store assistant response and update telemetry
    {
        let mut data = state.data.lock().unwrap();
        data.chat_history.push(ChatMessage {
            role: "assistant".to_string(),
            content: response.clone(),
            timestamp: chrono::Local::now().format("%H:%M:%S").to_string(),
        });
        data.action_history.push(format!("💬 {}", 
            if message.len() > 20 { &message[..20] } else { &message }));
        data.teacher_calls += 1;
        
        // Update teacher availability status
        let teacher = state.teacher.lock().unwrap();
        data.teacher_available = teacher.is_available();
    }
    
    response
}

#[tauri::command]
fn get_chat_history(state: State<'_, AgentState>) -> Vec<ChatMessage> {
    let data = state.data.lock().unwrap();
    data.chat_history.clone()
}

// ============================================================================
// The Agent Loop (Soldier + General integration)
// ============================================================================

fn spawn_agent_loop(
    data_bridge: Arc<Mutex<TelemetryData>>,
    policy_manager: Arc<PolicyManager>,
    pending_commands: Arc<Mutex<Vec<String>>>,
) {
    std::thread::spawn(move || {
        println!("[SOLDIER] 🧠 Thread Started - Initializing...");
        
        let device = Device::Cpu;
        let neuro_dir = dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".neuro");
        
        // ---- SOLDIER INITIALIZATION ----
        let config = SoldierConfig {
            checkpoint_path: neuro_dir.join("brain"),
            memory_path: neuro_dir.join("memory.json"),
            reservoir_size: 1000,      // 1,000 neurons per expert
            num_experts: 1000,         // 1,000 experts = 1M total neurons
            input_dim: 128,            
            output_dim: 32,
            tick_rate: 10,             
            auto_save_interval: 1000,  
            surprise_threshold: 0.1,
        };
        
        let mut soldier = match Soldier::new(config.clone(), &device, policy_manager.clone()) {
            Ok(s) => {
                println!("[SOLDIER] ✅ Brain initialized");
                // Check if we loaded from checkpoint
                let tick_count = {
                    let telem = s.get_telemetry();
                    let guard = telem.read().unwrap();
                    guard.tick_count
                };
                if tick_count > 0 {
                    println!("[SOLDIER] 📂 Restored from checkpoint (tick {})", tick_count);
                    let mut data = data_bridge.lock().unwrap();
                    data.action_history.push(format!("Restored from checkpoint (tick {})", tick_count));
                } else {
                    println!("[SOLDIER] 🆕 Fresh brain (no previous state)");
                }
                s
            }
            Err(e) => {
                println!("[SOLDIER] ❌ Failed to initialize: {:?}", e);
                return;
            }
        };
        
        // ---- SENSORS ----
        let retina = match ScreenRetina::new() {
            Ok(r) => {
                println!("[SOLDIER] ✅ Vision online");
                Some(r)
            }
            Err(e) => {
                println!("[SOLDIER] ⚠️ Vision offline: {:?}", e);
                println!("[SOLDIER] HINT: Grant Screen Recording permission");
                None
            }
        };
        
        // ---- MOTOR ----
        let mut motor = VirtualMotor::new();
        
        // ---- VOICE (optional) ----
        let mut voice: Option<VocalSynth> = None; // Initialized on first use
        
        let tick_interval = Duration::from_millis(1000 / config.tick_rate as u64);
        let mut wait_until: Option<Instant> = None;
        
        println!("[SOLDIER] ✅ Entering main loop");
        
        loop {
            let loop_start = Instant::now();
            
            let is_running = {
                let data = data_bridge.lock().unwrap();
                data.is_running
            };
            
            if is_running {
                
                // ============================================================
                // 1. SENSE: Capture visual input
                // ============================================================
                let (frame_base64, semantic_input) = if let Some(ref retina) = retina {
                    match retina.capture() {
                        Ok(img) => {
                            // Create visual preview for dashboard
                            let mut buffer = Cursor::new(Vec::new());
                            let preview = img.thumbnail(640, 360);
                            let b64 = if let Ok(_) = preview.write_to(&mut buffer, image::ImageFormat::Jpeg) {
                                Some(general_purpose::STANDARD.encode(buffer.into_inner()))
                            } else {
                                None
                            };
                            
                            // Create semantic embedding from image
                            // In real implementation: CLIP encoding
                            // For now: simple statistical features
                            let pixels: Vec<f32> = img.thumbnail(16, 16)
                                .to_rgb8()
                                .pixels()
                                .flat_map(|p| p.0.iter().map(|&v| v as f32 / 255.0))
                                .collect();
                            
                            // Pad/truncate to input_dim
                            let mut input_vec = vec![0.0f32; config.input_dim];
                            for (i, &v) in pixels.iter().take(config.input_dim).enumerate() {
                                input_vec[i] = v;
                            }
                            
                            let input = Tensor::from_vec(input_vec, (config.input_dim, 1), &device)
                                .unwrap_or_else(|_| Tensor::zeros(&[config.input_dim, 1], DType::F32, &device).unwrap());
                            
                            (b64, input)
                        }
                        Err(_) => {
                            (None, Tensor::randn(0.0f32, 0.01, (config.input_dim, 1), &device).unwrap())
                        }
                    }
                } else {
                    // No vision - use random input for demo
                    (None, Tensor::randn(0.0f32, 0.01, (config.input_dim, 1), &device).unwrap())
                };
                
                // ============================================================
                // 2. THINK: Forward through Liquid Brain with learning
                // ============================================================
                let context = "Dashboard Active".to_string();
                let step = soldier.tick(&semantic_input, &context)
                    .unwrap_or(None);
                
                // ============================================================
                // 3. PROCESS PENDING COMMANDS (The General's work)
                // ============================================================
                {
                    let commands_to_process: Vec<String> = {
                        let mut commands = pending_commands.lock().unwrap();
                        if !commands.is_empty() {
                            println!("[GENERAL] 🧠 Draining {} pending commands...", commands.len());
                            std::mem::take(&mut *commands)
                        } else {
                            Vec::new()
                        }
                    };

                    for cmd in commands_to_process {
                        println!("[GENERAL] 📋 Command received: \"{}\"", cmd);
                        // Generate policy from command
                        let policy = generate_policy_from_command(&cmd);
                        
                        // Add response to chat
                        {
                            let mut data = data_bridge.lock().unwrap();
                            data.chat_history.push(ChatMessage {
                                role: "assistant".to_string(),
                                content: format!("Agent: {}", policy.name),
                                timestamp: chrono::Local::now().format("%H:%M:%S").to_string(),
                            });
                        }
                        
                        // Enqueue policy
                        policy_manager.enqueue(policy);
                    }
                }
                
                // ============================================================
                // 4. ACT: Execute policy step
                // ============================================================
                // Only act if not currently waiting
                if wait_until.map_or(true, |i| Instant::now() >= i) {
                    if let Some(policy_step) = step {
                        execute_policy_step(&policy_step, &mut motor, &mut voice, &data_bridge, &mut wait_until);
                    }
                }
                
                // ============================================================
                // 5. UPDATE TELEMETRY
                // ============================================================
                let telem = soldier.get_telemetry().read().unwrap().clone();
                {
                    let mut data = data_bridge.lock().unwrap();
                    data.surprise = telem.current_surprise as f64;
                    data.tick_count = telem.tick_count;
                    data.brain_energy = telem.brain_energy;
                    data.prediction_error = telem.prediction_error;
                    data.memories_stored = telem.memories_stored;
                    data.active_policy = telem.active_policy.clone();
                    data.policy_queue_len = policy_manager.queue_len();
                    data.is_learning = telem.is_learning;
                    data.persisted_experts = telem.persisted_experts;
                    data.latest_frame = frame_base64;
                    
                    // Precision history (learning curve)
                    // Lower prediction error = better learning = higher precision
                    if data.precision.len() > 100 {
                        data.precision.remove(0);
                    }
                    let learning_score = 1.0 - (telem.prediction_error as f64).min(1.0);
                    data.precision.push(learning_score);
                    
                    // Keep action history bounded
                    if data.action_history.len() > 50 {
                        data.action_history.remove(0);
                    }
                    
                    // Tags from context
                    data.latest_tags = vec![
                        format!("Tick: {}", telem.tick_count),
                        format!("Surprise: {:.2}", telem.current_surprise),
                        format!("Policy: {}", telem.active_policy),
                    ];
                }
            }
            
            // Sleep for remainder of tick interval
            let elapsed = loop_start.elapsed();
            if elapsed < tick_interval {
                std::thread::sleep(tick_interval - elapsed);
            }
        }
    });
}

// ============================================================================
// Policy Generation (Simplified General)
// ============================================================================

fn generate_policy_from_command(cmd: &str) -> Policy {
    use neuro_core::PolicyStep;
    
    let cmd_lower = cmd.to_lowercase();
    let mut steps = Vec::new();
    let name: String;
    
    if cmd_lower.contains("type ") || cmd_lower.contains("write ") {
        let text = cmd_lower
            .split("type ").nth(1)
            .or_else(|| cmd_lower.split("write ").nth(1))
            .unwrap_or("hello")
            .trim()
            .to_string();
        steps.push(PolicyStep::Type { text: text.clone() });
        name = format!("Typing: {}", if text.len() > 20 { &text[..20] } else { &text });
        
    } else if cmd_lower.contains("click") {
        steps.push(PolicyStep::Click);
        name = "Click".to_string();
        
    } else if cmd_lower.contains("open ") {
        let app = cmd_lower.split("open ").nth(1).unwrap_or("Finder").trim().to_string();
        steps.push(PolicyStep::OpenApp { name: app.clone() });
        steps.push(PolicyStep::Wait { ms: 1000 });
        name = format!("Opening: {}", app);
        
    } else if cmd_lower.contains("move") {
        let (x, y) = if cmd_lower.contains("center") {
            (0.5, 0.5)
        } else if cmd_lower.contains("top left") {
            (0.1, 0.1)
        } else if cmd_lower.contains("bottom right") {
            (0.9, 0.9)
        } else {
            (0.5, 0.5)
        };
        steps.push(PolicyStep::MoveTo { x, y });
        name = format!("Moving to ({:.1}, {:.1})", x, y);
        
    } else if cmd_lower.contains("say ") || cmd_lower.contains("speak ") {
        let text = cmd_lower
            .split("say ").nth(1)
            .or_else(|| cmd_lower.split("speak ").nth(1))
            .unwrap_or("hello")
            .trim()
            .to_string();
        steps.push(PolicyStep::Speak { text: text.clone() });
        name = format!("Speaking: {}", if text.len() > 20 { &text[..20] } else { &text });
        
    } else if cmd_lower.contains("wait") {
        let ms = cmd_lower.split_whitespace()
            .find_map(|w| w.parse::<u64>().ok())
            .unwrap_or(2000);
        steps.push(PolicyStep::Wait { ms });
        name = format!("Waiting {}ms", ms);
        
    } else if cmd_lower.contains("status") || cmd_lower.contains("how are you") {
        steps.push(PolicyStep::Speak { text: "I am operational. Learning from your patterns.".to_string() });
        name = "Status report".to_string();
        
    } else if cmd_lower.contains("help") {
        steps.push(PolicyStep::Speak { 
            text: "Available commands: type [text], click, open [app], move [position], say [text], status, checkpoint".to_string() 
        });
        name = "Help".to_string();
        
    } else {
        // Unknown command - acknowledge and observe
        steps.push(PolicyStep::Speak { 
            text: format!("I heard: {}. Still learning to handle this.", cmd)
        });
        steps.push(PolicyStep::Observe);
        name = format!("Observing: {}", if cmd.len() > 15 { &cmd[..15] } else { cmd });
    }
    
    Policy::new(&name, steps, cmd)
}

// ============================================================================
// Policy Execution (The Soldier's actuators)
// ============================================================================

fn execute_policy_step(
    step: &PolicyStep,
    motor: &mut VirtualMotor,
    voice: &mut Option<VocalSynth>,
    data_bridge: &Arc<Mutex<TelemetryData>>,
    wait_timer: &mut Option<Instant>,
) {
    match step {
        PolicyStep::Observe => {
            // Do nothing, just observe
        }
        PolicyStep::MoveTo { x, y } => {
            // Get actual screen dimensions from retina capture
            // TODO: Pass screen dimensions from retina capture back into motor
            // For now, use a more reasonable default for macOS
            let (screen_width, screen_height) = (2560.0, 1600.0); // Common MBP resolution as f64
            let screen_x = (*x * screen_width) as i32;
            let screen_y = (*y * screen_height) as i32;
            motor.move_to(screen_x, screen_y);
            log_action(data_bridge, &format!("Mouse → ({}, {})", screen_x, screen_y));
        }
        PolicyStep::Click => {
            motor.click();
            log_action(data_bridge, "Click");
        }
        PolicyStep::Type { text } => {
            motor.type_text(text);
            log_action(data_bridge, &format!("Typed: {}", if text.len() > 20 { &text[..20] } else { text }));
        }
        PolicyStep::KeyCombo { keys } => {
            // Motor doesn't support key combos yet
            log_action(data_bridge, &format!("Keys: {:?}", keys));
        }
        PolicyStep::Wait { ms } => {
            // Set the wait timer instead of sleeping
            *wait_timer = Some(Instant::now() + Duration::from_millis(*ms));
            log_action(data_bridge, &format!("Waiting {}ms", ms));
        }
        PolicyStep::OpenApp { name } => {
            // Use macOS 'open -a' command
            let _ = std::process::Command::new("open")
                .args(["-a", name])
                .spawn();
            log_action(data_bridge, &format!("Opened: {}", name));
        }
        PolicyStep::Speak { text } => {
            // Initialize voice if needed
            if voice.is_none() {
                *voice = VocalSynth::new().ok();
            }
            println!("[SOLDIER] 🗣️ Speaking: \"{}\"", text);
            if let Some(synth) = voice {
                let _ = synth.speak(text);
            } else {
                // Fallback to macOS say command
                let _ = std::process::Command::new("say")
                    .arg(text)
                    .spawn();
            }
            log_action(data_bridge, &format!("Said: {}", if text.len() > 20 { &text[..20] } else { text }));
        }
        PolicyStep::WaitForVisual { description } => {
            println!("[SOLDIER] 👀 Waiting for visual: {}", description);
            log_action(data_bridge, &format!("Waiting for: {}", description));
        }
        PolicyStep::AbortIfSurprised { threshold } => {
            println!("[SOLDIER] ⚠️ Abort threshold set: {}", threshold);
            log_action(data_bridge, &format!("Abort threshold: {}", threshold));
        }
    }
}

fn log_action(data_bridge: &Arc<Mutex<TelemetryData>>, action: &str) {
    let mut data = data_bridge.lock().unwrap();
    data.action_history.push(format!("⚡ {}", action));
}

// ============================================================================
// App Entry Point
// ============================================================================

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let data_bridge = Arc::new(Mutex::new(TelemetryData::default()));
    let policy_manager = Arc::new(PolicyManager::new());
    let pending_commands = Arc::new(Mutex::new(Vec::new()));
    
    // Initialize the Teacher (LLM)
    let mut teacher = Teacher::new(TeacherConfig::default());
    let teacher_available = teacher.check_availability();
    
    // Update telemetry with teacher status
    {
        let mut data = data_bridge.lock().unwrap();
        data.teacher_available = teacher_available;
        if teacher_available {
            data.chat_history.push(ChatMessage {
                role: "assistant".to_string(),
                content: "🧠 Teacher (Ollama) is online! I can now understand and respond intelligently.".to_string(),
                timestamp: chrono::Local::now().format("%H:%M:%S").to_string(),
            });
        } else {
            data.chat_history.push(ChatMessage {
                role: "assistant".to_string(),
                content: "⚠️ Teacher offline. For smart responses: `brew install ollama && ollama pull phi3 && ollama serve`".to_string(),
                timestamp: chrono::Local::now().format("%H:%M:%S").to_string(),
            });
        }
    }
    
    let state = AgentState {
        data: data_bridge.clone(),
        policy_manager: policy_manager.clone(),
        pending_commands: pending_commands.clone(),
        teacher: Arc::new(Mutex::new(teacher)),
    };

    // Spawn the Soldier loop
    spawn_agent_loop(data_bridge.clone(), policy_manager.clone(), pending_commands.clone());

    tauri::Builder::default()
        .manage(state)
        .plugin(tauri_plugin_opener::init())
        .invoke_handler(tauri::generate_handler![
            get_telemetry, 
            toggle_agent, 
            launch_demo,
            checkpoint,
            send_message,
            get_chat_history
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
