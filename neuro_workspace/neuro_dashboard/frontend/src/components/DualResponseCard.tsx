import type { DualResponse } from '../types';

interface DualResponseCardProps {
  response: DualResponse;
}

export function DualResponseCard({ response }: DualResponseCardProps) {
  const confPercent = Math.round(response.student_confidence * 100);

  return (
    <div className="bg-white/5 border border-white/20 rounded-lg p-4 max-w-[95%]">
      {/* Header */}
      <div className="flex items-center gap-2 mb-3">
        <span className="text-neuro-magenta text-xs font-bold">NEURO</span>
        <span className="source-badge dual">DUAL VIEW</span>
        <span className="text-white/40 text-xs ml-auto">{response.timestamp}</span>
      </div>

      {/* Dual panels */}
      <div className="grid grid-cols-2 gap-4">
        {/* Student Panel */}
        <div className="bg-black/30 rounded-lg p-3 border border-neuro-cyan/30">
          <div className="flex justify-between items-center mb-2 pb-2 border-b border-white/10">
            <span className="text-neuro-cyan text-xs font-bold tracking-wider">
              STUDENT (Liquid Core)
            </span>
            <span className="bg-white/10 px-2 py-0.5 rounded text-xs text-white/70">
              {confPercent}%
            </span>
          </div>
          <p className="text-sm text-neuro-text whitespace-pre-wrap leading-relaxed">
            {response.student_response}
          </p>
        </div>

        {/* Teacher Panel */}
        <div className="bg-black/30 rounded-lg p-3 border border-neuro-magenta/30">
          <div className="flex justify-between items-center mb-2 pb-2 border-b border-white/10">
            <span className="text-neuro-magenta text-xs font-bold tracking-wider">
              TEACHER (LLM)
            </span>
            <span className={`px-2 py-0.5 rounded text-xs ${
              response.used_teacher 
                ? 'bg-neuro-magenta/20 text-neuro-magenta' 
                : 'bg-white/10 text-white/50'
            }`}>
              {response.used_teacher ? 'ACTIVE' : 'FALLBACK'}
            </span>
          </div>
          <p className="text-sm text-neuro-text whitespace-pre-wrap leading-relaxed">
            {response.teacher_response}
          </p>
        </div>
      </div>

      {/* Confidence bar */}
      <div className="mt-3 h-1 bg-black/50 rounded overflow-hidden">
        <div 
          className="h-full bg-gradient-to-r from-neuro-cyan to-neuro-magenta transition-all duration-300"
          style={{ width: `${confPercent}%` }}
        />
      </div>
    </div>
  );
}

