const { invoke } = window.__TAURI__.core;

let isRunning = false;
let currentTab = "brain-tab";
let dualResponseMode = true; // Show both Student and Teacher responses
let sessionStart = Date.now();
let confidenceHistory = []; // Track student confidence over time
let lastStudentConfidence = 0;

async function init() {
  setupTabs();
  setupExpertGrid();
  setupChat();
  setupCheckpoint();
  setupLabTab();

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
  const dualToggle = document.getElementById("dual-response-toggle");

  if (chatSend && chatInput) {
    chatSend.addEventListener("click", () => sendMessage());
    chatInput.addEventListener("keypress", (e) => {
      if (e.key === "Enter") sendMessage();
    });
  }

  if (dualToggle) {
    dualToggle.addEventListener("change", (e) => {
      dualResponseMode = e.target.checked;
      addLog(`Dual response mode: ${dualResponseMode ? "ON" : "OFF"}`);
    });
  }
}

function setupLabTab() {
  // Run Tests button
  const runTestsBtn = document.getElementById("run-tests-btn");
  if (runTestsBtn) {
    runTestsBtn.addEventListener("click", async () => {
      const resultsEl = document.getElementById("test-results");
      resultsEl.innerHTML = '<div class="test-running">Running tests...</div>';
      try {
        const result = await invoke("run_cargo_tests");
        resultsEl.innerHTML = `<pre class="test-output">${escapeHtml(result)}</pre>`;
      } catch (e) {
        resultsEl.innerHTML = `<pre class="test-error">Error: ${e}</pre>`;
      }
    });
  }

  // Export Brain button
  const exportBtn = document.getElementById("export-brain-btn");
  if (exportBtn) {
    exportBtn.addEventListener("click", async () => {
      const statusEl = document.getElementById("export-status");
      statusEl.innerText = "Exporting...";
      try {
        const result = await invoke("export_brain");
        statusEl.innerText = result;
        addLog("Brain exported successfully!");
      } catch (e) {
        statusEl.innerText = `Error: ${e}`;
      }
    });
  }

  // Import Brain button
  const importBtn = document.getElementById("import-brain-btn");
  if (importBtn) {
    importBtn.addEventListener("click", async () => {
      const statusEl = document.getElementById("export-status");
      statusEl.innerText = "Import feature coming soon...";
    });
  }
  
  // Periodic training log refresh when on lab tab
  setInterval(async () => {
    if (currentTab === "lab-tab") {
      await loadTrainingLog();
    }
  }, 5000);
}

async function loadTrainingLog() {
  try {
    const logs = await invoke("get_training_log");
    const container = document.getElementById("training-log-container");
    if (!container || !logs || logs.length === 0) {
      if (container) {
        container.innerHTML = '<div class="log-placeholder">No training logs yet...</div>';
      }
      return;
    }
    
    // Show most recent logs first (max 20)
    const recentLogs = logs.slice(-20).reverse();
    container.innerHTML = recentLogs.map(log => `
      <div class="training-log-entry">
        <div class="log-time">${log.timestamp}</div>
        <div class="log-input">User: ${escapeHtml(log.user_input.substring(0, 50))}${log.user_input.length > 50 ? '...' : ''}</div>
        <div class="log-response">Response: ${escapeHtml(log.teacher_response.substring(0, 80))}${log.teacher_response.length > 80 ? '...' : ''}</div>
        <div class="log-confidence">Confidence: ${Math.round(log.student_confidence * 100)}%</div>
      </div>
    `).join('');
  } catch (e) {
    console.log("Could not load training log", e);
  }
}

async function sendMessage() {
  const chatInput = document.getElementById("chat-input");
  const message = chatInput.value.trim();
  if (!message) return;

  chatInput.value = "";

  // Add user message to UI immediately
  addChatMessage("user", message);

  // Send to backend and get dual response
  try {
    const dualResponse = await invoke("send_message", { message });
    
    // Update student confidence
    lastStudentConfidence = dualResponse.student_confidence || 0;
    updateConfidenceMeter(lastStudentConfidence);
    
    // Track confidence history
    confidenceHistory.push(lastStudentConfidence);
    if (confidenceHistory.length > 100) confidenceHistory.shift();
    
    if (dualResponseMode && dualResponse.used_teacher) {
      // Show both responses side-by-side
      addDualChatMessage(dualResponse);
    } else {
      // Show single response (prefer teacher if available)
      const content = dualResponse.used_teacher ? 
        dualResponse.teacher_response : 
        dualResponse.student_response;
      const source = dualResponse.used_teacher ? "teacher" : "student";
      addChatMessage("assistant", content, source, dualResponse.student_confidence);
    }
  } catch (e) {
    console.error("Send message failed:", e);
    addChatMessage("assistant", `Error: ${e}`, "error");
  }
}

function addChatMessage(role, content, source = null, confidence = null) {
  const container = document.getElementById("chat-messages");
  if (!container) return;

  const msgDiv = document.createElement("div");
  msgDiv.className = `chat-message ${role}`;
  if (source) msgDiv.classList.add(`source-${source}`);

  const time = new Date().toLocaleTimeString();
  const roleLabel = role === "user" ? "YOU" : "NEURO";
  const sourceBadge = source ? `<span class="source-badge ${source}">${source.toUpperCase()}</span>` : "";
  const confBadge = confidence !== null ? `<span class="conf-badge">${Math.round(confidence * 100)}%</span>` : "";
  
  msgDiv.innerHTML = `
    <div class="chat-header">
      <span class="chat-role">${roleLabel}</span>
      ${sourceBadge}
      ${confBadge}
      <span class="chat-time">${time}</span>
    </div>
    <div class="chat-content">${escapeHtml(content)}</div>
  `;

  container.appendChild(msgDiv);
  container.scrollTop = container.scrollHeight;
}

function addDualChatMessage(dualResponse) {
  const container = document.getElementById("chat-messages");
  if (!container) return;

  const msgDiv = document.createElement("div");
  msgDiv.className = "chat-message assistant dual-response";

  const time = new Date().toLocaleTimeString();
  const confPercent = Math.round(dualResponse.student_confidence * 100);
  
  msgDiv.innerHTML = `
    <div class="chat-header">
      <span class="chat-role">NEURO</span>
      <span class="source-badge dual">DUAL VIEW</span>
      <span class="chat-time">${time}</span>
    </div>
    <div class="dual-response-container">
      <div class="response-panel student-panel">
        <div class="panel-header">
          <span class="panel-label">STUDENT (Liquid Core)</span>
          <span class="conf-badge">${confPercent}%</span>
        </div>
        <div class="panel-content">${escapeHtml(dualResponse.student_response)}</div>
      </div>
      <div class="response-panel teacher-panel">
        <div class="panel-header">
          <span class="panel-label">TEACHER (LLM)</span>
          <span class="source-indicator">${dualResponse.used_teacher ? "ACTIVE" : "FALLBACK"}</span>
        </div>
        <div class="panel-content">${escapeHtml(dualResponse.teacher_response)}</div>
      </div>
    </div>
    <div class="confidence-bar-mini">
      <div class="conf-fill" style="width: ${confPercent}%"></div>
    </div>
  `;

  container.appendChild(msgDiv);
  container.scrollTop = container.scrollHeight;
}

function updateConfidenceMeter(confidence) {
  const studentMeter = document.getElementById("student-meter");
  const teacherMeter = document.getElementById("teacher-meter");
  const confEl = document.getElementById("student-confidence");
  
  if (studentMeter) {
    studentMeter.style.width = `${confidence * 100}%`;
  }
  if (teacherMeter) {
    teacherMeter.style.width = `${(1 - confidence) * 100}%`;
  }
  if (confEl) {
    confEl.innerText = `${Math.round(confidence * 100)}%`;
    confEl.style.color = confidence > 0.6 ? "#00f2ff" : confidence > 0.3 ? "#ffff00" : "#ff6b6b";
  }
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

async function loadChatHistory() {
  try {
    const history = await invoke("get_chat_history");
    const container = document.getElementById("chat-messages");
    if (container && history) {
      container.innerHTML = "";
      history.forEach(msg => {
        addChatMessage(msg.role, msg.content, msg.source || null, msg.student_confidence || null);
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
    drawPrecisionChart(learningProgress, "precision-chart");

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
      teacherStatus.innerText = data.teacher_available ? "ONLINE" : "OFFLINE";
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

    // 5. Lab Tab Updates
    updateLabTab(data);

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

    // 6. PERIODIC CHAT REFRESH
    // If on chat tab, or every 5 seconds, sync the chat state
    if (currentTab === "chat-tab" || Math.random() < 0.05) {
      await loadChatHistory();
    }

  } catch (e) {
    console.error("Telemetry failed", e);
  }
}

function updateLabTab(data) {
  // Update Lab tab metrics
  const labStudentConf = document.getElementById("lab-student-conf");
  if (labStudentConf && confidenceHistory.length > 0) {
    const avgConf = confidenceHistory.reduce((a, b) => a + b, 0) / confidenceHistory.length;
    labStudentConf.innerText = `${Math.round(avgConf * 100)}%`;
  }

  const labTeacherCalls = document.getElementById("lab-teacher-calls");
  if (labTeacherCalls) {
    labTeacherCalls.innerText = data.teacher_calls || 0;
  }

  const labAutonomousRate = document.getElementById("lab-autonomous-rate");
  if (labAutonomousRate && confidenceHistory.length > 0) {
    // Autonomous = when student confidence > 0.6
    const autonomous = confidenceHistory.filter(c => c > 0.6).length;
    const rate = (autonomous / confidenceHistory.length) * 100;
    labAutonomousRate.innerText = `${Math.round(rate)}%`;
  }

  const labPersisted = document.getElementById("lab-persisted");
  if (labPersisted) {
    labPersisted.innerText = data.persisted_experts || 0;
  }

  const labMemories = document.getElementById("lab-memories");
  if (labMemories) {
    labMemories.innerText = data.memories_stored || 0;
  }

  // Draw confidence chart
  if (confidenceHistory.length > 1) {
    drawPrecisionChart(confidenceHistory, "confidence-chart");
  }
}

function drawPrecisionChart(points, chartId) {
  const chart = document.getElementById(chartId);
  if (!chart || !points || points.length < 2) return;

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
  if (!container) return;
  const entry = document.createElement("div");
  entry.className = "log-entry";
  entry.innerText = `[${new Date().toLocaleTimeString()}] ${msg}`;
  container.prepend(entry);
}

window.addEventListener("DOMContentLoaded", init);
