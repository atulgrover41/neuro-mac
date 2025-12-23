// Types matching Rust backend structs

export interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
  timestamp: string;
  source?: 'student' | 'teacher' | 'system' | 'dual';
  student_confidence?: number;
}

export interface DualResponse {
  student_response: string;
  teacher_response: string;
  student_confidence: number;
  used_teacher: boolean;
  timestamp: string;
}

export interface TelemetryData {
  active_experts: number[];
  surprise: number;
  precision: number[];
  action_history: string[];
  is_running: boolean;
  latest_tags: string[];
  latest_frame: string | null;
  chat_history: ChatMessage[];
  checkpoints_saved: number;
  persisted_experts: number;
  tick_count: number;
  brain_energy: number;
  prediction_error: number;
  memories_stored: number;
  active_policy: string;
  policy_queue_len: number;
  is_learning: boolean;
  teacher_available: boolean;
  teacher_calls: number;
  // Audio telemetry
  audio_energy: number;
  audio_is_active: boolean;
  audio_features: number[];
  // Motor telemetry
  motor_actions: string[];
  mouse_position: [number, number];
  mouse_delta: [number, number];
  last_key: string;
}

export interface TeacherLog {
  timestamp: string;
  user_input: string;
  teacher_response: string;
  actions_taken: string[];
  student_confidence: number;
}

export interface MotorState {
  mouse_x: number;
  mouse_y: number;
  delta_x: number;
  delta_y: number;
  last_key: number;
  active_window: string;
}

export type TabId = 'brain' | 'sensors' | 'history' | 'chat' | 'lab';

