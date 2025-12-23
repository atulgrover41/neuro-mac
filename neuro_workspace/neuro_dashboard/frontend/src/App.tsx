import { useState } from 'react';
import { useTelemetry } from './hooks/useTelemetry';
import { Header } from './components/Header';
import { BrainTab } from './components/BrainTab';
import { SensorsTab } from './components/SensorsTab';
import { HistoryTab } from './components/HistoryTab';
import { ChatTab } from './components/ChatTab';
import { LabTab } from './components/LabTab';
import type { TabId } from './types';

function App() {
  const { telemetry } = useTelemetry(200);
  const [currentTab, setCurrentTab] = useState<TabId>('chat');
  const [isRunning, setIsRunning] = useState(false);

  // Sync running state with telemetry
  if (telemetry.is_running !== isRunning) {
    setIsRunning(telemetry.is_running);
  }

  const renderTab = () => {
    switch (currentTab) {
      case 'brain':
        return <BrainTab telemetry={telemetry} />;
      case 'sensors':
        return <SensorsTab telemetry={telemetry} />;
      case 'history':
        return <HistoryTab telemetry={telemetry} />;
      case 'chat':
        return <ChatTab telemetry={telemetry} />;
      case 'lab':
        return <LabTab telemetry={telemetry} />;
    }
  };

  return (
    <div className="flex flex-col h-screen bg-neuro-dark overflow-hidden">
      {/* Background grid */}
      <div 
        className="fixed inset-0 pointer-events-none opacity-5"
        style={{
          backgroundImage: `
            linear-gradient(rgba(0,242,255,.1) 1px, transparent 1px),
            linear-gradient(90deg, rgba(0,242,255,.1) 1px, transparent 1px)
          `,
          backgroundSize: '50px 50px',
        }}
      />

      <Header
        isRunning={isRunning}
        currentTab={currentTab}
        onTabChange={setCurrentTab}
        onToggle={setIsRunning}
      />

      <main className="flex-1 p-4 overflow-hidden relative z-10">
        {renderTab()}
      </main>

      {/* Footer status bar */}
      <footer className="bg-black/50 border-t border-neuro-border px-4 py-2 flex justify-between items-center text-xs">
        <div className="flex items-center gap-4 text-white/50">
          <span>TICK: <span className="text-neuro-cyan">{telemetry.tick_count}</span></span>
          <span>SURPRISE: <span className="text-neuro-magenta">{telemetry.surprise.toFixed(3)}</span></span>
          <span>POLICY: <span className="text-neuro-text">{telemetry.active_policy}</span></span>
        </div>
        <div className="flex items-center gap-3 text-white/40">
          <span>💾 {telemetry.checkpoints_saved}</span>
          <span>🧠 {telemetry.memories_stored}</span>
          <span className={telemetry.teacher_available ? 'text-green-400' : 'text-red-400'}>
            {telemetry.teacher_available ? '✓ TEACHER' : '✗ TEACHER'}
          </span>
        </div>
      </footer>
    </div>
  );
}

export default App;
