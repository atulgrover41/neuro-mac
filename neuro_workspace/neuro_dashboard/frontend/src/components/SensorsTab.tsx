import type { TelemetryData } from '../types';

interface SensorsTabProps {
  telemetry: TelemetryData;
}

export function SensorsTab({ telemetry }: SensorsTabProps) {
  const learningProgress = Math.max(0, 1 - telemetry.prediction_error) * 100;
  const audioEnergyPercent = Math.min(100, telemetry.audio_energy * 100);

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

      {/* Audio Cortex */}
      <div className="cyber-panel">
        <h3 className="text-xs tracking-widest px-4 py-3 bg-white/5 border-b border-neuro-border text-neuro-magenta">
          🎤 AUDIO CORTEX
        </h3>
        <div className="p-4 space-y-4">
          {/* Voice activity indicator */}
          <div className="flex items-center justify-between">
            <span className="text-white/60 text-sm">Voice Activity:</span>
            <span className={`px-3 py-1 rounded text-xs font-bold ${
              telemetry.audio_is_active 
                ? 'bg-neuro-magenta/30 text-neuro-magenta animate-pulse' 
                : 'bg-white/10 text-white/40'
            }`}>
              {telemetry.audio_is_active ? '🔊 ACTIVE' : '🔇 SILENT'}
            </span>
          </div>

          {/* Energy meter */}
          <div className="space-y-2">
            <div className="flex justify-between text-xs text-white/60">
              <span>Audio Energy</span>
              <span className="text-neuro-magenta">{audioEnergyPercent.toFixed(1)}%</span>
            </div>
            <div className="h-6 bg-black/50 rounded overflow-hidden relative">
              <div 
                className="h-full bg-gradient-to-r from-neuro-cyan via-neuro-magenta to-red-500 transition-all duration-100"
                style={{ width: `${audioEnergyPercent}%` }}
              />
              {/* Peak markers */}
              <div className="absolute inset-0 flex items-center">
                {[25, 50, 75].map(mark => (
                  <div key={mark} className="absolute h-full w-px bg-white/20" style={{ left: `${mark}%` }} />
                ))}
              </div>
            </div>
          </div>

          {/* FFT Features visualization */}
          <div className="space-y-2">
            <div className="text-xs text-white/60">FFT Features (32-band)</div>
            <div className="h-16 bg-black/30 rounded flex items-end gap-px p-1">
              {(telemetry.audio_features.length > 0 ? telemetry.audio_features : Array(32).fill(0)).map((v, i) => (
                <div 
                  key={i}
                  className="flex-1 bg-gradient-to-t from-neuro-cyan to-neuro-magenta rounded-t transition-all duration-100"
                  style={{ height: `${Math.abs(v) * 100}%`, minHeight: '2px' }}
                />
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Motor Proprioception */}
      <div className="cyber-panel">
        <h3 className="text-xs tracking-widest px-4 py-3 bg-white/5 border-b border-neuro-border text-neuro-cyan">
          🎮 MOTOR PROPRIOCEPTION
        </h3>
        <div className="p-4 space-y-4">
          {/* Mouse position visualization */}
          <div className="flex gap-4">
            <div className="flex-1 space-y-2">
              <div className="text-xs text-white/60">Mouse Position</div>
              <div className="aspect-square bg-black/30 rounded border border-white/10 relative">
                {/* Grid lines */}
                <div className="absolute inset-0 grid grid-cols-4 grid-rows-4">
                  {Array(16).fill(0).map((_, i) => (
                    <div key={i} className="border border-white/5" />
                  ))}
                </div>
                {/* Mouse cursor indicator */}
                <div 
                  className="absolute w-3 h-3 bg-neuro-cyan rounded-full shadow-[0_0_10px_theme(colors.neuro-cyan)] transform -translate-x-1/2 -translate-y-1/2 transition-all duration-100"
                  style={{ 
                    left: `${telemetry.mouse_position[0] * 100}%`, 
                    top: `${telemetry.mouse_position[1] * 100}%` 
                  }}
                />
              </div>
            </div>
            <div className="flex-1 space-y-3">
              <div>
                <div className="text-xs text-white/60">Position</div>
                <div className="font-mono text-neuro-cyan">
                  X: {(telemetry.mouse_position[0] * 100).toFixed(1)}%
                  <br />
                  Y: {(telemetry.mouse_position[1] * 100).toFixed(1)}%
                </div>
              </div>
              <div>
                <div className="text-xs text-white/60">Delta (Δ)</div>
                <div className="font-mono text-neuro-magenta">
                  ΔX: {telemetry.mouse_delta[0].toFixed(3)}
                  <br />
                  ΔY: {telemetry.mouse_delta[1].toFixed(3)}
                </div>
              </div>
              <div>
                <div className="text-xs text-white/60">Last Key</div>
                <div className="font-mono text-neuro-text">
                  {telemetry.last_key || '-'}
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Learning Status + Motor Actions */}
      <div className="cyber-panel">
        <h3 className="text-xs tracking-widest px-4 py-3 bg-white/5 border-b border-neuro-border text-neuro-cyan">
          ⚡ MOTOR OUTPUT LOG
        </h3>
        <div className="p-4 space-y-4">
          {/* Learning bar */}
          <div className="space-y-2">
            <div className="flex justify-between text-xs">
              <span className="text-white/60">Learning Progress</span>
              <span className={telemetry.is_learning ? 'text-neuro-magenta' : 'text-neuro-cyan'}>
                {telemetry.is_learning ? '🔄 LEARNING' : '👁️ OBSERVING'}
              </span>
            </div>
            <div className="h-3 bg-black/50 border border-neuro-cyan rounded overflow-hidden">
              <div 
                className="h-full bg-gradient-to-r from-neuro-cyan to-neuro-magenta shadow-[0_0_10px_theme(colors.neuro-cyan)] transition-all"
                style={{ width: `${learningProgress}%` }}
              />
            </div>
          </div>

          {/* Motor action log */}
          <div className="space-y-2">
            <div className="text-xs text-white/60">Recent Motor Actions</div>
            <div className="bg-black/30 rounded border border-white/10 max-h-32 overflow-y-auto font-mono text-xs">
              {telemetry.motor_actions.length > 0 ? (
                telemetry.motor_actions.slice(-10).reverse().map((action, i) => (
                  <div key={i} className={`px-2 py-1 border-b border-white/5 ${
                    action.includes('CLICK') ? 'text-neuro-magenta' :
                    action.includes('TYPE') ? 'text-neuro-cyan' :
                    action.includes('MOVE') ? 'text-yellow-400' :
                    'text-white/60'
                  }`}>
                    → {action}
                  </div>
                ))
              ) : (
                <div className="px-2 py-3 text-center text-white/30 italic">
                  No motor actions yet...
                </div>
              )}
            </div>
          </div>

          {/* Stats */}
          <div className="grid grid-cols-2 gap-2 text-xs">
            <div className="bg-black/30 rounded p-2">
              <div className="text-white/40">Pred Error</div>
              <div className="text-neuro-cyan font-mono">{telemetry.prediction_error.toFixed(4)}</div>
            </div>
            <div className="bg-black/30 rounded p-2">
              <div className="text-white/40">Surprise</div>
              <div className="text-neuro-magenta font-mono">{telemetry.surprise.toFixed(3)}</div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
