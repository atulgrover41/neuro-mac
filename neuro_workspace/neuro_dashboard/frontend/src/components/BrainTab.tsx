import type { TelemetryData } from '../types';

interface BrainTabProps {
  telemetry: TelemetryData;
}

export function BrainTab({ telemetry }: BrainTabProps) {
  // Generate expert grid activity based on surprise and brain energy
  const activeCount = Math.floor(telemetry.surprise * 100);
  
  return (
    <div className="grid grid-cols-[2fr_1fr] gap-4 h-full">
      {/* Brain Monitor */}
      <div className="cyber-panel">
        <h3 className="text-xs tracking-widest px-4 py-3 bg-white/5 border-b border-neuro-border text-neuro-cyan">
          🧠 BRAIN SCAN (H-LMoE)
        </h3>
        <div className="p-4 flex-1 overflow-auto">
          <div className="grid grid-cols-[repeat(40,1fr)] gap-0.5">
            {Array.from({ length: 1000 }, (_, i) => (
              <div
                key={i}
                className={`expert-dot ${
                  i < activeCount || Math.random() < telemetry.brain_energy * 0.1 
                    ? 'active' 
                    : ''
                }`}
              />
            ))}
          </div>
        </div>
      </div>

      {/* Telemetry */}
      <div className="cyber-panel">
        <h3 className="text-xs tracking-widest px-4 py-3 bg-white/5 border-b border-neuro-border text-neuro-cyan">
          📊 TELEMETRY
        </h3>
        <div className="p-4 space-y-3 text-sm">
          <Stat label="NOVELTY" value={telemetry.surprise.toFixed(3)} />
          <Stat label="BRAIN ENERGY" value={telemetry.brain_energy.toFixed(3)} />
          <Stat 
            label="PRED. ERROR" 
            value={telemetry.prediction_error.toFixed(4)}
            color={
              telemetry.prediction_error > 0.5 ? 'text-red-400' :
              telemetry.prediction_error < 0.1 ? 'text-green-400' : 'text-neuro-cyan'
            }
          />
          <Stat label="TICKS" value={telemetry.tick_count.toString()} />
          <Stat label="MEMORIES" value={telemetry.memories_stored.toString()} />
          <Stat 
            label="POLICY" 
            value={telemetry.active_policy}
            color="text-neuro-magenta"
          />
        </div>
      </div>
    </div>
  );
}

function Stat({ label, value, color = 'text-neuro-text' }: { 
  label: string; 
  value: string; 
  color?: string;
}) {
  return (
    <div className="flex justify-between border-b border-white/5 pb-2">
      <span className="text-white/60">{label}:</span>
      <span className={color}>{value}</span>
    </div>
  );
}

