const { invoke } = window.__TAURI__.core;

let isRunning = false;
let currentTab = "brain-tab";

let sessionStart = Date.now();

async function init() {
  setupTabs();
  setupExpertGrid();
  setupChat();
  setupCheckpoint();

  const toggleBtn = document.getElementById("toggle-btn");
  const agentStatus = document.getElementById("agent-status");

  toggleBtn.addEventListener("click", async () => {
    isRunning = !isRunning;
    await invoke("toggle_agent", { run: isRunning });

    if (isRunning) {
      toggleBtn.innerText = "STOP AGENT";
      toggleBtn.classList.add("running");
      agentStatus.innerText = "ACTIVE";
      agentStatus.style.color = "#ff00ff";
      sessionStart = Date.now();
      addLog("Master Control: Agent Initialized.");
    } else {
      toggleBtn.innerText = "START AGENT";
      toggleBtn.classList.remove("running");
      agentStatus.innerText = "IDLE";
      agentStatus.style.color = "#00f2ff";
      addLog("Master Control: Agent Stopped.");
    }
  });

  // Start polling
  setInterval(updateTelemetry, 200);
  setInterval(updateSessionTime, 1000);

  // Load chat history
  await loadChatHistory();
}

function setupCheckpoint() {
  const checkpointBtn = document.getElementById("checkpoint-btn");
  if (checkpointBtn) {
    checkpointBtn.addEventListener("click", async () => {
      const result = await invoke("checkpoint");
      addLog(result);
    });
  }
}

function setupChat() {
  const chatInput = document.getElementById("chat-input");
  const chatSend = document.getElementById("chat-send");

  if (chatSend && chatInput) {
    chatSend.addEventListener("click", () => sendMessage());
    chatInput.addEventListener("keypress", (e) => {
      if (e.key === "Enter") sendMessage();
    });
  }
}

async function sendMessage() {
  const chatInput = document.getElementById("chat-input");
  const message = chatInput.value.trim();
  if (!message) return;

  chatInput.value = "";

  // Add user message to UI immediately
  addChatMessage("user", message);

  // Send to backend and get response
  const response = await invoke("send_message", { message });

  // Add assistant response
  addChatMessage("assistant", response);
}

function addChatMessage(role, content) {
  const container = document.getElementById("chat-messages");
  if (!container) return;

  const msgDiv = document.createElement("div");
  msgDiv.className = `chat-message ${role}`;

  const time = new Date().toLocaleTimeString();
  msgDiv.innerHTML = `
    <span class="chat-role">${role === "user" ? "YOU" : "NEURO"}</span>
    <span class="chat-time">${time}</span>
    <div class="chat-content">${content}</div>
  `;

  container.appendChild(msgDiv);
  container.scrollTop = container.scrollHeight;
}

async function loadChatHistory() {
  try {
    const history = await invoke("get_chat_history");
    const container = document.getElementById("chat-messages");
    if (container && history) {
      container.innerHTML = "";
      history.forEach(msg => {
        addChatMessage(msg.role, msg.content);
      });
    }
  } catch (e) {
    console.log("Could not load chat history", e);
  }
}

function updateSessionTime() {
  const el = document.getElementById("session-time");
  if (!el || !isRunning) return;

  const elapsed = Math.floor((Date.now() - sessionStart) / 1000);
  const hours = Math.floor(elapsed / 3600).toString().padStart(2, "0");
  const mins = Math.floor((elapsed % 3600) / 60).toString().padStart(2, "0");
  const secs = (elapsed % 60).toString().padStart(2, "0");
  el.innerText = `${hours}:${mins}:${secs}`;
}

function setupTabs() {
  document.querySelectorAll(".nav-link").forEach(link => {
    link.addEventListener("click", () => {
      document.querySelectorAll(".nav-link").forEach(l => l.classList.remove("active"));
      document.querySelectorAll(".tab-pane").forEach(p => p.classList.remove("active"));

      link.classList.add("active");
      currentTab = link.dataset.tab;
      document.getElementById(currentTab).classList.add("active");
    });
  });

  // Demo buttons
  document.querySelectorAll(".demo-btn").forEach(btn => {
    btn.addEventListener("click", async () => {
      const demo = btn.dataset.demo;
      addLog(`Launching demo: ${demo}...`);
      const result = await invoke("launch_demo", { demo });
      addLog(`Status: ${result}`);
    });
  });
}

function setupExpertGrid() {
  const grid = document.getElementById("expert-grid");
  grid.innerHTML = ""; // Clear existing
  for (let i = 0; i < 1000; i++) {
    const dot = document.createElement("div");
    dot.className = "expert-dot";
    dot.id = `expert-${i}`;
    grid.appendChild(dot);
  }
}

async function updateTelemetry() {
  const agentStatus = document.getElementById("agent-status");

  if (!isRunning) {
    agentStatus.innerText = "IDLE";
    agentStatus.style.color = "#00f2ff";
    // Periodically update chat history even when stopped so we see offline history
    if (Math.random() < 0.1) await loadChatHistory();
    return;
  }

  try {
    const data = await invoke("get_telemetry");

    // 1. Brain Tab Updates - New metrics from Soldier
    const surpriseEl = document.getElementById("val-surprise");
    if (surpriseEl) surpriseEl.innerText = data.surprise.toFixed(3);

    const energyEl = document.getElementById("val-energy");
    if (energyEl) energyEl.innerText = (data.brain_energy || 0).toFixed(3);

    const predErrorEl = document.getElementById("val-pred-error");
    if (predErrorEl) {
      const errVal = data.prediction_error || 0;
      predErrorEl.innerText = errVal.toFixed(4);
      // Color code: red if high error, green if low
      predErrorEl.style.color = errVal > 0.5 ? "#ff6b6b" : errVal < 0.1 ? "#6bff6b" : "#00f2ff";
    }

    const tickEl = document.getElementById("val-tick-count");
    if (tickEl) tickEl.innerText = data.tick_count || 0;

    const memoriesEl = document.getElementById("val-memories");
    if (memoriesEl) memoriesEl.innerText = data.memories_stored || 0;

    const policyEl = document.getElementById("val-policy");
    if (policyEl) policyEl.innerText = data.active_policy || "Observe";

    // Update brain grid based on surprise (visualize brain activity)
    const surpriseLevel = data.surprise || 0;
    const activeDots = Math.floor(surpriseLevel * 100); // 0-100 dots light up
    document.querySelectorAll(".expert-dot").forEach((d, i) => {
      if (i < activeDots || Math.random() < (data.brain_energy || 0) * 0.1) {
        d.classList.add("active");
      } else {
        d.classList.remove("active");
      }
    });

    // 2. Sensory Tab Updates
    if (data.latest_frame) {
      const retinaView = document.getElementById("retina-view");
      retinaView.style.backgroundImage = `url(data:image/jpeg;base64,${data.latest_frame})`;
      retinaView.style.backgroundSize = "cover";
      retinaView.style.backgroundPosition = "center";
    }

    // Update semantic tags
    const tagBox = document.getElementById("clip-tags");
    if (data.latest_tags && data.latest_tags.length > 0) {
      tagBox.innerHTML = data.latest_tags.map(t => `<div># ${t}</div>`).join("");
    }

    // Learning status display (Sensors tab)
    const sensorNovelty = document.getElementById("sensor-novelty");
    if (sensorNovelty) sensorNovelty.innerText = (data.surprise || 0).toFixed(3);
    
    const sensorPredError = document.getElementById("sensor-pred-error");
    if (sensorPredError) sensorPredError.innerText = (data.prediction_error || 0).toFixed(4);
    
    const sensorLearning = document.getElementById("sensor-learning");
    if (sensorLearning) {
      sensorLearning.innerText = data.is_learning ? "YES" : "NO";
      sensorLearning.style.color = data.is_learning ? "#ff00ff" : "#666";
    }
    
    const learningBar = document.getElementById("learning-progress-bar");
    if (learningBar) {
      // Show inverse of prediction error as "progress"
      const progress = Math.max(0, 1 - (data.prediction_error || 0));
      learningBar.style.width = (progress * 100) + "%";
    }

    // 3. History Tab Updates - Learning curve (lower error = better)
    // Convert to "learning progress" where higher = better
    const learningProgress = data.precision.map(p => Math.max(0, Math.min(1, p)));
    drawPrecisionChart(learningProgress);

    // Update checkpoint count
    const checkpointCount = document.getElementById("checkpoint-count");
    if (checkpointCount) {
      checkpointCount.innerText = `Saved: ${data.checkpoints_saved || 0}`;
    }

    // 4. Chat Tab Updates
    const persistedCount = document.getElementById("persisted-count");
    if (persistedCount) {
      persistedCount.innerText = data.memories_stored || 0;
    }

    const teacherStatus = document.getElementById("teacher-status");
    if (teacherStatus) {
      teacherStatus.innerText = data.teacher_available ? "ONLINE ✓" : "OFFLINE";
      teacherStatus.style.color = data.teacher_available ? "#6bff6b" : "#ff6b6b";
    }
    
    const teacherCalls = document.getElementById("teacher-calls");
    if (teacherCalls) {
      teacherCalls.innerText = data.teacher_calls || 0;
    }

    const chatAgentState = document.getElementById("chat-agent-state");
    if (chatAgentState) {
      chatAgentState.innerText = data.is_learning ? "LEARNING" : "OBSERVING";
      chatAgentState.style.color = data.is_learning ? "#ff00ff" : "#00f2ff";
    }

    // Add action log entries
    if (data.action_history && data.action_history.length > 0) {
      const lastAction = data.action_history[data.action_history.length - 1];
      const logContainer = document.getElementById("log-container");
      // Check if we already logged this specific index/timestamp pair? 
      // For now, simple deduplication by tracking the last processed length
      if (window.lastLogLength === undefined) window.lastLogLength = 0;
      if (data.action_history.length > window.lastLogLength) {
        addLog(lastAction);
        window.lastLogLength = data.action_history.length;
      }
    }

    // 5. PERIODIC CHAT REFRESH
    // If on chat tab, or every 5 seconds, sync the chat state
    if (currentTab === "chat-tab" || Math.random() < 0.05) {
      await loadChatHistory();
    }

  } catch (e) {
    console.error("Telemetry failed", e);
  }
}

function drawPrecisionChart(points) {
  const chart = document.getElementById("precision-chart");
  if (!points || points.length < 2) return;

  const width = chart.clientWidth;
  const height = chart.clientHeight;
  const step = width / (points.length - 1);

  let d = `M 0 ${height - (points[0] * height)}`;
  for (let i = 1; i < points.length; i++) {
    d += ` L ${i * step} ${height - (points[i] * height)}`;
  }

  chart.innerHTML = `<svg width="100%" height="100%" preserveAspectRatio="none">
    <path d="${d}" fill="none" stroke="#00f2ff" stroke-width="2" />
  </svg>`;
}

function addLog(msg) {
  const container = document.getElementById("log-container");
  const entry = document.createElement("div");
  entry.className = "log-entry";
  entry.innerText = `[${new Date().toLocaleTimeString()}] ${msg}`;
  container.prepend(entry);
}

window.addEventListener("DOMContentLoaded", init);
