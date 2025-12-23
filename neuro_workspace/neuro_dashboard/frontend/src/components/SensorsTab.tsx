import type { TelemetryData } from '../types';

interface SensorsTabProps {
  telemetry: TelemetryData;
}

export function SensorsTab({ telemetry }: SensorsTabProps) {
  const learningProgress = Math.max(0, 1 - telemetry.prediction_error) * 100;

  return (
    <div className="grid grid-cols-2 gap-4 h-full">
      {/* Visual Cortex */}
      <div className="cyber-panel">
        <h3 className="text-xs tracking-widest px-4 py-3 bg-white/5 border-b border-neuro-border text-neuro-cyan">
          👁️ VISUAL CORTEX
        </h3>
        <div className="p-4 flex-1 flex items-center justify-center">
          <div 
            className="w-full aspect-video bg-black rounded border border-white/10 relative overflow-hidden flex items-center justify-center"
            style={telemetry.latest_frame ? {
              backgroundImage: `url(data:image/jpeg;base64,${telemetry.latest_frame})`,
              backgroundSize: 'cover',
              backgroundPosition: 'center',
            } : {}}
          >
            {/* Scan line */}
            <div className="absolute inset-x-0 h-0.5 bg-neuro-cyan/50 shadow-[0_0_10px_theme(colors.neuro-cyan)] animate-scan" />
            
            {/* Tags overlay */}
            <div className="bg-black/60 px-3 py-2 rounded border border-neuro-cyan font-mono text-sm text-neuro-cyan">
              {telemetry.latest_tags.length > 0 
                ? telemetry.latest_tags.map((tag, i) => <div key={i}># {tag}</div>)
                : 'Waiting for vision...'
              }
            </div>
          </div>
        </div>
      </div>

      {/* Learning Status */}
      <div className="cyber-panel">
        <h3 className="text-xs tracking-widest px-4 py-3 bg-white/5 border-b border-neuro-border text-neuro-cyan">
          📊 LEARNING STATUS
        </h3>
        <div className="p-4 space-y-4">
          <Stat label="NOVELTY" value={telemetry.surprise.toFixed(3)} />
          <Stat label="PRED ERROR" value={telemetry.prediction_error.toFixed(4)} />
          <Stat 
            label="LEARNING" 
            value={telemetry.is_learning ? 'YES' : 'NO'}
            color={telemetry.is_learning ? 'text-neuro-magenta' : 'text-white/40'}
          />

          {/* Learning bar */}
          <div className="space-y-2">
            <div className="text-xs text-white/60">Learning Progress</div>
            <div className="h-5 bg-black/50 border border-neuro-cyan rounded overflow-hidden">
              <div 
                className="h-full bg-gradient-to-r from-neuro-cyan to-neuro-magenta shadow-[0_0_10px_theme(colors.neuro-cyan)] transition-all"
                style={{ width: `${learningProgress}%` }}
              />
            </div>
          </div>
        </div>
      </div>

      {/* Motor Proprioception */}
      <div className="cyber-panel col-span-2">
        <h3 className="text-xs tracking-widest px-4 py-3 bg-white/5 border-b border-neuro-border text-neuro-cyan">
          🎮 MOTOR PROPRIOCEPTION
        </h3>
        <div className="p-4 grid grid-cols-4 gap-4 text-sm">
          <div className="space-y-2">
            <div className="text-white/60 text-xs">Mouse Position</div>
            <div className="font-mono text-neuro-cyan">Tracking...</div>
          </div>
          <div className="space-y-2">
            <div className="text-white/60 text-xs">Last Key</div>
            <div className="font-mono text-neuro-cyan">-</div>
          </div>
          <div className="space-y-2">
            <div className="text-white/60 text-xs">Active Window</div>
            <div className="font-mono text-neuro-cyan truncate">{telemetry.active_policy}</div>
          </div>
          <div className="space-y-2">
            <div className="text-white/60 text-xs">Motion Delta</div>
            <div className="font-mono text-neuro-cyan">Δx: 0, Δy: 0</div>
          </div>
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
    <div className="flex justify-between border-b border-white/5 pb-2 text-sm">
      <span className="text-white/60">{label}:</span>
      <span className={color}>{value}</span>
    </div>
  );
}

