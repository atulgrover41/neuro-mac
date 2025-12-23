import { useState, useEffect } from 'react';
import { runCargoTests, exportBrain, getTrainingLog } from '../api';
import type { TelemetryData, TeacherLog } from '../types';

interface LabTabProps {
  telemetry: TelemetryData;
}

export function LabTab({ telemetry }: LabTabProps) {
  const [testResults, setTestResults] = useState<string>('Click to run neuro_core tests...');
  const [testRunning, setTestRunning] = useState(false);
  const [exportStatus, setExportStatus] = useState('Ready to export.');
  const [trainingLog, setTrainingLog] = useState<TeacherLog[]>([]);
  const [confidenceHistory, setConfidenceHistory] = useState<number[]>([]);

  // Fetch training log periodically
  useEffect(() => {
    const fetchLog = async () => {
      try {
        const log = await getTrainingLog();
        setTrainingLog(log);
        // Extract confidence history
        setConfidenceHistory(log.slice(-100).map(l => l.student_confidence));
      } catch (e) {
        console.log('Could not fetch training log:', e);
      }
    };
    fetchLog();
    const interval = setInterval(fetchLog, 5000);
    return () => clearInterval(interval);
  }, []);

  const handleRunTests = async () => {
    setTestRunning(true);
    setTestResults('Running tests...');
    try {
      const result = await runCargoTests();
      setTestResults(result);
    } catch (e) {
      setTestResults(`Error: ${e}`);
    }
    setTestRunning(false);
  };

  const handleExport = async () => {
    setExportStatus('Exporting...');
    try {
      const result = await exportBrain();
      setExportStatus(result);
    } catch (e) {
      setExportStatus(`Error: ${e}`);
    }
  };

  const avgConfidence = confidenceHistory.length > 0
    ? confidenceHistory.reduce((a, b) => a + b, 0) / confidenceHistory.length
    : 0;
  const autonomousRate = confidenceHistory.length > 0
    ? (confidenceHistory.filter(c => c > 0.6).length / confidenceHistory.length) * 100
    : 0;

  return (
    <div className="grid grid-cols-2 gap-4 h-full">
      {/* Test Battery */}
      <div className="cyber-panel">
        <h3 className="text-xs tracking-widest px-4 py-3 bg-white/5 border-b border-neuro-border text-neuro-cyan">
          🧪 TEST BATTERY
        </h3>
        <div className="p-4 flex flex-col gap-4">
          <button 
            onClick={handleRunTests} 
            disabled={testRunning}
            className="cyber-button"
          >
            {testRunning ? 'RUNNING...' : 'RUN CARGO TESTS'}
          </button>
          <pre className={`flex-1 bg-black/30 rounded p-3 text-xs font-mono overflow-auto max-h-48 ${
            testResults.includes('passed') ? 'text-green-400' :
            testResults.includes('Error') || testResults.includes('failed') ? 'text-red-400' :
            testRunning ? 'text-neuro-cyan animate-pulse' : 'text-white/40'
          }`}>
            {testResults}
          </pre>
        </div>
      </div>

      {/* Learning Validation */}
      <div className="cyber-panel">
        <h3 className="text-xs tracking-widest px-4 py-3 bg-white/5 border-b border-neuro-border text-neuro-cyan">
          📊 LEARNING VALIDATION
        </h3>
        <div className="p-4 space-y-3 text-sm">
          <Stat label="STUDENT CONFIDENCE (AVG)" value={`${Math.round(avgConfidence * 100)}%`} />
          <Stat label="TEACHER INTERVENTIONS" value={telemetry.teacher_calls.toString()} />
          <Stat label="AUTONOMOUS RATE" value={`${Math.round(autonomousRate)}%`} />

          <div className="h-24 bg-white/5 rounded relative mt-4">
            {/* Mini confidence chart would go here */}
            <div className="absolute inset-0 flex items-center justify-center text-white/30 text-xs">
              Confidence Over Time
            </div>
          </div>
        </div>
      </div>

      {/* Brain Portability */}
      <div className="cyber-panel">
        <h3 className="text-xs tracking-widest px-4 py-3 bg-white/5 border-b border-neuro-border text-neuro-cyan">
          📦 BRAIN PORTABILITY
        </h3>
        <div className="p-4 space-y-4">
          <div className="flex gap-3">
            <button onClick={handleExport} className="cyber-button flex-1">
              EXPORT BRAIN
            </button>
            <button className="cyber-button flex-1 opacity-50" disabled>
              IMPORT BRAIN
            </button>
          </div>
          <div className="bg-black/30 rounded p-3 text-xs text-white/60">
            {exportStatus}
          </div>
          <div className="space-y-2 text-sm">
            <Stat label="EXPERTS PERSISTED" value={telemetry.persisted_experts.toString()} />
            <Stat label="MEMORIES" value={telemetry.memories_stored.toString()} />
            <Stat label="CONFIG" value="neuro_config.toml" />
          </div>
        </div>
      </div>

      {/* Training Log */}
      <div className="cyber-panel">
        <h3 className="text-xs tracking-widest px-4 py-3 bg-white/5 border-b border-neuro-border text-neuro-cyan">
          📜 TRAINING LOG
        </h3>
        <div className="p-4 overflow-y-auto max-h-64 space-y-3 font-mono text-xs">
          {trainingLog.length === 0 ? (
            <div className="text-white/40 italic">Training log will appear here...</div>
          ) : (
            trainingLog.slice(-10).reverse().map((log, i) => (
              <div key={i} className="bg-black/30 rounded p-2 border-l-2 border-neuro-magenta">
                <div className="text-white/40 text-[10px]">{log.timestamp}</div>
                <div className="text-neuro-cyan truncate">User: {log.user_input.slice(0, 50)}</div>
                <div className="text-neuro-text truncate">Response: {log.teacher_response.slice(0, 80)}</div>
                <div className="text-neuro-cyan text-[10px]">Confidence: {Math.round(log.student_confidence * 100)}%</div>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex justify-between border-b border-white/5 pb-2">
      <span className="text-white/60">{label}:</span>
      <span className="text-neuro-text">{value}</span>
    </div>
  );
}

