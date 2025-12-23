import { useState, useEffect, useRef } from 'react';
import { sendMessage, getChatHistory } from '../api';
import { DualResponseCard } from './DualResponseCard';
import type { ChatMessage, DualResponse, TelemetryData } from '../types';

interface ChatTabProps {
  telemetry: TelemetryData;
}

export function ChatTab({ telemetry }: ChatTabProps) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState('');
  const [dualMode, setDualMode] = useState(true);
  const [pendingDual, setPendingDual] = useState<DualResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  // Load chat history on mount
  useEffect(() => {
    getChatHistory().then(setMessages).catch(console.error);
  }, []);

  // Scroll to bottom on new messages
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, pendingDual]);

  const handleSend = async () => {
    if (!input.trim() || loading) return;

    const userMessage = input.trim();
    setInput('');
    setLoading(true);

    // Add user message immediately
    const newUserMsg: ChatMessage = {
      role: 'user',
      content: userMessage,
      timestamp: new Date().toLocaleTimeString(),
    };
    setMessages(prev => [...prev, newUserMsg]);

    try {
      const response = await sendMessage(userMessage);
      
      if (dualMode && response.used_teacher) {
        // Show dual response
        setPendingDual(response);
        // Also add to regular messages for history
        const assistantMsg: ChatMessage = {
          role: 'assistant',
          content: response.teacher_response,
          timestamp: response.timestamp,
          source: 'dual',
          student_confidence: response.student_confidence,
        };
        setMessages(prev => [...prev, assistantMsg]);
      } else {
        // Show single response
        const content = response.used_teacher ? response.teacher_response : response.student_response;
        const assistantMsg: ChatMessage = {
          role: 'assistant',
          content,
          timestamp: response.timestamp,
          source: response.used_teacher ? 'teacher' : 'student',
          student_confidence: response.student_confidence,
        };
        setMessages(prev => [...prev, assistantMsg]);
        setPendingDual(null);
      }
    } catch (e) {
      console.error('Send failed:', e);
      const errorMsg: ChatMessage = {
        role: 'assistant',
        content: `Error: ${e}`,
        timestamp: new Date().toLocaleTimeString(),
        source: 'system',
      };
      setMessages(prev => [...prev, errorMsg]);
    }

    setLoading(false);
  };

  const confPercent = Math.round((telemetry.precision[telemetry.precision.length - 1] || 0.5) * 100);

  return (
    <div className="grid grid-cols-[2fr_1fr] gap-4 h-full">
      {/* Chat Panel */}
      <div className="cyber-panel flex flex-col">
        <h3 className="text-xs tracking-widest px-4 py-3 bg-white/5 border-b border-neuro-border text-neuro-cyan">
          💬 NEURAL INTERFACE
        </h3>

        {/* Dual mode toggle */}
        <div className="px-4 py-2 border-b border-neuro-border">
          <label className="flex items-center gap-2 cursor-pointer text-xs text-white/60">
            <input
              type="checkbox"
              checked={dualMode}
              onChange={(e) => setDualMode(e.target.checked)}
              className="w-4 h-4 accent-neuro-cyan"
            />
            <span className={dualMode ? 'text-neuro-cyan' : ''}>
              DUAL VIEW (Student + Teacher)
            </span>
          </label>
        </div>

        {/* Messages */}
        <div className="flex-1 overflow-y-auto p-4 space-y-4 min-h-0">
          {messages.map((msg, i) => (
            <div key={i} className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
              {msg.source === 'dual' && dualMode && pendingDual ? (
                <DualResponseCard response={pendingDual} />
              ) : (
                <div className={`max-w-[85%] p-3 rounded-lg ${
                  msg.role === 'user'
                    ? 'bg-neuro-cyan/15 border border-neuro-cyan/30'
                    : 'bg-neuro-magenta/10 border border-neuro-magenta/30'
                } ${msg.source ? `border-l-4 ${
                  msg.source === 'student' ? 'border-l-neuro-cyan' :
                  msg.source === 'teacher' ? 'border-l-neuro-magenta' :
                  'border-l-white/30'
                }` : ''}`}>
                  <div className="flex items-center gap-2 mb-1">
                    <span className={`text-xs font-bold ${
                      msg.role === 'user' ? 'text-neuro-cyan' : 'text-neuro-magenta'
                    }`}>
                      {msg.role === 'user' ? 'YOU' : 'NEURO'}
                    </span>
                    {msg.source && (
                      <span className={`source-badge ${msg.source}`}>
                        {msg.source.toUpperCase()}
                      </span>
                    )}
                    {msg.student_confidence !== undefined && (
                      <span className="bg-white/10 px-1.5 py-0.5 rounded text-[10px] text-white/70">
                        {Math.round(msg.student_confidence * 100)}%
                      </span>
                    )}
                    <span className="text-white/40 text-xs ml-auto">{msg.timestamp}</span>
                  </div>
                  <p className="text-sm text-neuro-text whitespace-pre-wrap">{msg.content}</p>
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
      <div className="cyber-panel">
        <h3 className="text-xs tracking-widest px-4 py-3 bg-white/5 border-b border-neuro-border text-neuro-cyan">
          🧠 AGENT STATUS
        </h3>
        <div className="p-4 space-y-3 text-sm">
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

