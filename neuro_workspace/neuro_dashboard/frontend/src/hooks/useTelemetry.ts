import { useState, useEffect, useCallback } from 'react';
import { getTelemetry } from '../api';
import type { TelemetryData } from '../types';

const defaultTelemetry: TelemetryData = {
  active_experts: [],
  surprise: 0.5,
  precision: [0.5],
  action_history: ['System initialized'],
  is_running: false,
  latest_tags: ['Waiting...'],
  latest_frame: null,
  chat_history: [],
  checkpoints_saved: 0,
  persisted_experts: 0,
  tick_count: 0,
  brain_energy: 0,
  prediction_error: 0,
  memories_stored: 0,
  active_policy: 'Observe',
  policy_queue_len: 0,
  is_learning: false,
  teacher_available: false,
  teacher_calls: 0,
  // Audio
  audio_energy: 0,
  audio_is_active: false,
  audio_features: [],
  // Motor
  motor_actions: [],
  mouse_position: [0.5, 0.5],
  mouse_delta: [0, 0],
  last_key: '',
};

export function useTelemetry(pollInterval = 200) {
  const [telemetry, setTelemetry] = useState<TelemetryData>(defaultTelemetry);
  const [error, setError] = useState<string | null>(null);

  const fetchTelemetry = useCallback(async () => {
    try {
      const data = await getTelemetry();
      setTelemetry(data);
      setError(null);
    } catch (e) {
      setError(String(e));
    }
  }, []);

  useEffect(() => {
    fetchTelemetry();
    const interval = setInterval(fetchTelemetry, pollInterval);
    return () => clearInterval(interval);
  }, [fetchTelemetry, pollInterval]);

  return { telemetry, error, refetch: fetchTelemetry };
}

