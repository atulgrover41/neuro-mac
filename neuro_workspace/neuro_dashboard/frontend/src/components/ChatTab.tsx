import { useState, useEffect, useRef } from 'react';
import { sendMessage, getChatHistory, startAutonomousMode, stopAutonomousMode, setVoiceThreshold, checkVoiceActivity } from '../api';
import { DualResponseCard } from './DualResponseCard';
import type { ChatMessage, DualResponse, TelemetryData } from '../types';

interface ChatTabProps {
  telemetry: TelemetryData;
}

// Extended message type that can hold dual responses
interface DisplayMessage {
  type: 'user' | 'single' | 'dual';
  userContent?: string;
  timestamp: string;
  // For single response
  content?: string;
  source?: string;
  studentConfidence?: number;
  // For dual response
  dualResponse?: DualResponse;
}

export function ChatTab({ telemetry }: ChatTabProps) {
  const [displayMessages, setDisplayMessages] = useState<DisplayMessage[]>([]);
  const [input, setInput] = useState('');
  const [dualMode, setDualMode] = useState(true);
  const [loading, setLoading] = useState(false);
  const [autonomousMode, setAutonomousMode] = useState(false);
  const [voiceThreshold, setVoiceThresholdState] = useState(0.1);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  // Load chat history on mount
  useEffect(() => {
    getChatHistory().then((messages: ChatMessage[]) => {
      // Convert to display messages
      const displayMsgs: DisplayMessage[] = messages.map(msg => ({
        type: msg.role === 'user' ? 'user' : 'single',
        userContent: msg.role === 'user' ? msg.content : undefined,
        content: msg.role === 'assistant' ? msg.content : undefined,
        source: msg.source || undefined,
        studentConfidence: msg.student_confidence,
        timestamp: msg.timestamp,
      }));
      setDisplayMessages(displayMsgs);
    }).catch(console.error);
  }, []);

  // Check for autonomous voice activity
  useEffect(() => {
    if (!autonomousMode) return;
    
    const interval = setInterval(async () => {
      try {
        const response = await checkVoiceActivity();
        if (response) {
          const autoMsg: DisplayMessage = {
            type: 'single',
            content: response,
            source: 'autonomous',
            timestamp: new Date().toLocaleTimeString(),
          };
          setDisplayMessages(prev => [...prev, autoMsg]);
        }
      } catch (e) {
        console.error('Voice activity check failed:', e);
      }
    }, 1000);
    
    return () => clearInterval(interval);
  }, [autonomousMode]);

  // Scroll to bottom on new messages
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [displayMessages]);

  const handleSend = async () => {
    if (!input.trim() || loading) return;

    const userMessage = input.trim();
    setInput('');
    setLoading(true);

    // Add user message immediately
    const userMsg: DisplayMessage = {
      type: 'user',
      userContent: userMessage,
      timestamp: new Date().toLocaleTimeString(),
    };
    setDisplayMessages(prev => [...prev, userMsg]);

    try {
      const response = await sendMessage(userMessage);
      
      if (dualMode) {
        // Always show dual view when enabled - shows BOTH Student and Teacher
        const dualMsg: DisplayMessage = {
          type: 'dual',
          dualResponse: response,
          timestamp: response.timestamp,
        };
        setDisplayMessages(prev => [...prev, dualMsg]);
      } else {
        // Single response mode - show whichever was used
        const content = response.used_teacher ? response.teacher_response : response.student_response;
        const singleMsg: DisplayMessage = {
          type: 'single',
          content,
          source: response.used_teacher ? 'teacher' : 'student',
          studentConfidence: response.student_confidence,
          timestamp: response.timestamp,
        };
        setDisplayMessages(prev => [...prev, singleMsg]);
      }
    } catch (e) {
      console.error('Send failed:', e);
      const errorMsg: DisplayMessage = {
        type: 'single',
        content: `Error: ${e}`,
        source: 'system',
        timestamp: new Date().toLocaleTimeString(),
      };
      setDisplayMessages(prev => [...prev, errorMsg]);
    }

    setLoading(false);
  };

  const handleAutonomousToggle = async () => {
    try {
      if (autonomousMode) {
        await stopAutonomousMode();
        setAutonomousMode(false);
      } else {
        await startAutonomousMode();
        setAutonomousMode(true);
      }
    } catch (e) {
      console.error('Autonomous mode toggle failed:', e);
    }
  };

  const handleVoiceThresholdChange = async (threshold: number) => {
    try {
      await setVoiceThreshold(threshold);
      setVoiceThresholdState(threshold);
    } catch (e) {
      console.error('Voice threshold change failed:', e);
    }
  };

  const confPercent = Math.round((telemetry.precision[telemetry.precision.length - 1] || 0.5) * 100);

  return (
    <div className="grid grid-cols-[2fr_1fr] gap-4 h-full">
      {/* Chat Panel */}
      <div className="cyber-panel flex flex-col">
        <h3 className="text-xs tracking-widest px-4 py-3 bg-white/5 border-b border-neuro-border text-neuro-cyan">
          💬 NEURAL INTERFACE
        </h3>

        {/* Controls */}
        <div className="px-4 py-2 border-b border-neuro-border space-y-2">
          <label className="flex items-center gap-2 cursor-pointer text-xs text-white/60">
            <input
              type="checkbox"
              checked={dualMode}
              onChange={(e) => setDualMode(e.target.checked)}
              className="w-4 h-4 accent-neuro-cyan"
            />
            <span className={dualMode ? 'text-neuro-cyan' : ''}>
              🧠 DUAL VIEW (Show Student + Teacher side-by-side)
            </span>
          </label>
          
          <div className="flex items-center gap-4">
            <label className="flex items-center gap-2 cursor-pointer text-xs text-white/60">
              <input
                type="checkbox"
                checked={autonomousMode}
                onChange={handleAutonomousToggle}
                className="w-4 h-4 accent-neuro-magenta"
              />
              <span className={autonomousMode ? 'text-neuro-magenta' : ''}>
                🎤 AUTONOMOUS MODE
              </span>
            </label>
            
            {autonomousMode && (
              <div className="flex items-center gap-2 text-xs">
                <span className="text-white/40">Voice Threshold:</span>
                <input
                  type="range"
                  min="0.01"
                  max="1.0"
                  step="0.01"
                  value={voiceThreshold}
                  onChange={(e) => handleVoiceThresholdChange(parseFloat(e.target.value))}
                  className="w-16 accent-neuro-magenta"
                />
                <span className="text-neuro-magenta w-8">{voiceThreshold.toFixed(2)}</span>
              </div>
            )}
          </div>
        </div>

        {/* Messages */}
        <div className="flex-1 overflow-y-auto p-4 space-y-4 min-h-0">
          {displayMessages.map((msg, i) => (
            <div key={i}>
              {msg.type === 'user' && (
                <div className="flex justify-end">
                  <div className="max-w-[80%] p-3 rounded-lg bg-neuro-cyan/15 border border-neuro-cyan/30">
                    <div className="flex items-center gap-2 mb-1">
                      <span className="text-xs font-bold text-neuro-cyan">YOU</span>
                      <span className="text-white/40 text-xs ml-auto">{msg.timestamp}</span>
                    </div>
                    <p className="text-sm text-neuro-text whitespace-pre-wrap">{msg.userContent}</p>
                  </div>
                </div>
              )}
              
              {msg.type === 'dual' && msg.dualResponse && (
                <DualResponseCard response={msg.dualResponse} />
              )}
              
              {msg.type === 'single' && (
                <div className="flex justify-start">
                  <div className={`max-w-[85%] p-3 rounded-lg border-l-4 ${
                    msg.source === 'student' ? 'bg-neuro-cyan/10 border border-neuro-cyan/30 border-l-neuro-cyan' :
                    msg.source === 'teacher' ? 'bg-neuro-magenta/10 border border-neuro-magenta/30 border-l-neuro-magenta' :
                    msg.source === 'autonomous' ? 'bg-purple-500/10 border border-purple-500/30 border-l-purple-500' :
                    'bg-white/5 border border-white/20 border-l-white/30'
                  }`}>
                    <div className="flex items-center gap-2 mb-1">
                      <span className="text-xs font-bold text-neuro-magenta">NEURO</span>
                      {msg.source && (
                        <span className={`source-badge ${msg.source}`}>
                          {msg.source.toUpperCase()}
                        </span>
                      )}
                      {msg.studentConfidence !== undefined && (
                        <span className="bg-white/10 px-1.5 py-0.5 rounded text-[10px] text-white/70">
                          {Math.round(msg.studentConfidence * 100)}%
                        </span>
                      )}
                      <span className="text-white/40 text-xs ml-auto">{msg.timestamp}</span>
                    </div>
                    <p className="text-sm text-neuro-text whitespace-pre-wrap">{msg.content}</p>
                  </div>
                </div>
              )}
            </div>
          ))}
          <div ref={messagesEndRef} />
        </div>

        {/* Input */}
        <div className="flex gap-3 p-4 border-t border-neuro-border">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && handleSend()}
            placeholder="Talk to NEURO-MAC..."
            className="cyber-input flex-1"
            disabled={loading}
          />
          <button onClick={handleSend} disabled={loading} className="cyber-button">
            {loading ? '...' : 'SEND'}
          </button>
        </div>
      </div>

      {/* Status Panel */}
      <div className="cyber-panel flex flex-col">
        <h3 className="text-xs tracking-widest px-4 py-3 bg-white/5 border-b border-neuro-border text-neuro-cyan">
          🧠 AGENT STATUS
        </h3>
        <div className="p-4 space-y-3 text-sm flex-1">
          <div className="flex justify-between border-b border-white/5 pb-2">
            <span>STATE:</span>
            <span className={telemetry.is_learning ? 'text-neuro-magenta' : 'text-neuro-cyan'}>
              {telemetry.is_learning ? 'LEARNING' : 'OBSERVING'}
            </span>
          </div>
          <div className="flex justify-between border-b border-white/5 pb-2">
            <span>TEACHER (LLM):</span>
            <span className={telemetry.teacher_available ? 'text-green-400' : 'text-red-400'}>
              {telemetry.teacher_available ? 'ONLINE' : 'OFFLINE'}
            </span>
          </div>
          <div className="flex justify-between border-b border-white/5 pb-2">
            <span>TEACHER CALLS:</span>
            <span>{telemetry.teacher_calls}</span>
          </div>
          <div className="flex justify-between border-b border-white/5 pb-2">
            <span>STUDENT CONF:</span>
            <span className={
              confPercent > 60 ? 'text-neuro-cyan' :
              confPercent > 30 ? 'text-yellow-400' : 'text-red-400'
            }>
              {confPercent}%
            </span>
          </div>
          <div className="flex justify-between border-b border-white/5 pb-2">
            <span>MEMORIES:</span>
            <span>{telemetry.memories_stored}</span>
          </div>
          
          {/* Audio status */}
          <div className="flex justify-between border-b border-white/5 pb-2">
            <span>AUDIO:</span>
            <span className={telemetry.audio_is_active ? 'text-neuro-magenta animate-pulse' : 'text-white/40'}>
              {telemetry.audio_is_active ? '🔊 ACTIVE' : '🔇 SILENT'}
            </span>
          </div>
        </div>

        {/* Confidence Meter */}
        <div className="p-4 border-t border-neuro-border">
          <div className="text-xs text-white/60 mb-2">Student vs Teacher</div>
          <div className="flex h-5 rounded overflow-hidden bg-black/50">
            <div 
              className="bg-neuro-cyan shadow-[0_0_10px_theme(colors.neuro-cyan)] transition-all"
              style={{ width: `${confPercent}%` }}
            />
            <div 
              className="bg-neuro-magenta shadow-[0_0_10px_theme(colors.neuro-magenta)] transition-all"
              style={{ width: `${100 - confPercent}%` }}
            />
          </div>
          <div className="flex justify-between mt-1 text-[10px] tracking-wider">
            <span className="text-neuro-cyan">STUDENT</span>
            <span className="text-neuro-magenta">TEACHER</span>
          </div>
        </div>
      </div>
    </div>
  );
}
