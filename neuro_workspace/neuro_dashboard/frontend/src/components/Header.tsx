import { useState } from 'react';
import { toggleAgent } from '../api';
import type { TabId } from '../types';

interface HeaderProps {
  isRunning: boolean;
  currentTab: TabId;
  onTabChange: (tab: TabId) => void;
  onToggle: (running: boolean) => void;
}

const tabs: { id: TabId; label: string }[] = [
  { id: 'brain', label: 'BRAIN' },
  { id: 'sensors', label: 'SENSORS' },
  { id: 'history', label: 'HISTORY' },
  { id: 'chat', label: 'CHAT' },
  { id: 'lab', label: 'LAB' },
];

export function Header({ isRunning, currentTab, onTabChange, onToggle }: HeaderProps) {
  const [loading, setLoading] = useState(false);

  const handleToggle = async () => {
    setLoading(true);
    try {
      await toggleAgent(!isRunning);
      onToggle(!isRunning);
    } catch (e) {
      console.error('Toggle failed:', e);
    }
    setLoading(false);
  };

  return (
    <header className="flex justify-between items-center px-5 py-3 cyber-panel">
      {/* Logo */}
      <div className="flex items-center gap-3">
        <span className="glitch-text text-xl">NEURO-MAC</span>
        <span className={`text-xs font-bold tracking-wider px-2 py-1 rounded border ${
          isRunning 
            ? 'bg-neuro-magenta/20 border-neuro-magenta text-neuro-magenta' 
            : 'bg-neuro-cyan/20 border-neuro-cyan text-neuro-cyan'
        }`}>
          {isRunning ? 'ACTIVE' : 'IDLE'}
        </span>
      </div>

      {/* Navigation */}
      <nav className="flex gap-2">
        {tabs.map(tab => (
          <button
            key={tab.id}
            onClick={() => onTabChange(tab.id)}
            className={`px-3 py-1 text-sm font-bold tracking-wider border-b-2 transition-colors ${
              currentTab === tab.id
                ? 'text-neuro-cyan border-neuro-cyan'
                : 'text-white/40 border-transparent hover:text-neuro-cyan'
            }`}
          >
            {tab.label}
          </button>
        ))}
      </nav>

      {/* Controls */}
      <button
        onClick={handleToggle}
        disabled={loading}
        className={`cyber-button ${isRunning ? 'running' : ''}`}
      >
        {loading ? '...' : isRunning ? 'STOP AGENT' : 'START AGENT'}
      </button>
    </header>
  );
}

