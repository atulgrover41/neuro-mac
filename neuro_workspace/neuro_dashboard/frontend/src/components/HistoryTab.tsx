import { useState } from 'react';
import { checkpoint, launchDemo } from '../api';
import type { TelemetryData } from '../types';

interface HistoryTabProps {
  telemetry: TelemetryData;
}

export function HistoryTab({ telemetry }: HistoryTabProps) {
  const [checkpointStatus, setCheckpointStatus] = useState('');

  const handleCheckpoint = async () => {
    try {
      const result = await checkpoint();
      setCheckpointStatus(result);
    } catch (e) {
      setCheckpointStatus(`Error: ${e}`);
    }
  };

  const handleDemo = async (demo: string) => {
    try {
      await launchDemo(demo);
    } catch (e) {
      console.error('Demo launch failed:', e);
    }
  };

  // Draw chart
  const chartPoints = telemetry.precision.slice(-100);
  const chartPath = chartPoints.length > 1
    ? `M 0 ${100 - chartPoints[0] * 100} ` + 
      chartPoints.map((p, i) => `L ${(i / (chartPoints.length - 1)) * 100}% ${100 - p * 100}`).join(' ')
    : '';

  return (
    <div className="grid grid-cols-2 gap-4 h-full">
      {/* Learning Progression */}
      <div className="cyber-panel">
        <h3 className="text-xs tracking-widest px-4 py-3 bg-white/5 border-b border-neuro-border text-neuro-cyan">
          📈 LEARNING PROGRESSION
        </h3>
        <div className="p-4 flex-1 flex flex-col">
          <div className="flex-1 bg-white/5 rounded relative min-h-[150px]">
            <svg width="100%" height="100%" preserveAspectRatio="none" className="absolute inset-0">
              <path d={chartPath} fill="none" stroke="#00f2ff" strokeWidth="2" />
            </svg>
          </div>
          <div className="flex items-center gap-4 mt-4 pt-3 border-t border-neuro-border">
            <button onClick={handleCheckpoint} className="cyber-button text-sm">
              💾 CHECKPOINT
            </button>
            <span className="text-sm text-white/60">
              {checkpointStatus || `Saved: ${telemetry.checkpoints_saved}`}
            </span>
          </div>
        </div>
      </div>

      {/* Validation Tools */}
      <div className="cyber-panel">
        <h3 className="text-xs tracking-widest px-4 py-3 bg-white/5 border-b border-neuro-border text-neuro-cyan">
          🛠️ VALIDATION TOOLS
        </h3>
        <div className="p-4">
          <div className="grid grid-cols-2 gap-3">
            {['vision_demo', 'hive_demo', 'motor_demo', 'voice_demo'].map(demo => (
              <button
                key={demo}
                onClick={() => handleDemo(demo)}
                className="bg-white/5 border border-neuro-cyan/30 text-neuro-cyan px-3 py-2 text-xs tracking-wider hover:bg-neuro-cyan hover:text-black transition-all"
              >
                {demo.split('_')[0].toUpperCase()}
              </button>
            ))}
          </div>
          <p className="text-xs text-white/40 text-center mt-3 italic">
            Output directed to terminal.
          </p>
        </div>
      </div>

      {/* Action Log */}
      <div className="cyber-panel col-span-2">
        <h3 className="text-xs tracking-widest px-4 py-3 bg-white/5 border-b border-neuro-border text-neuro-cyan">
          ⚡ ACTION LOG
        </h3>
        <div className="p-4 max-h-48 overflow-y-auto space-y-2 font-mono text-sm">
          {telemetry.action_history.slice(-20).reverse().map((action, i) => (
            <div key={i} className="px-2 py-1 bg-white/5 border-l-2 border-neuro-cyan">
              [{new Date().toLocaleTimeString()}] {action}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

