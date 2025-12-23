import { invoke } from '@tauri-apps/api/core';
import type { TelemetryData, DualResponse, ChatMessage, TeacherLog } from './types';

// API wrapper for Tauri commands

export async function getTelemetry(): Promise<TelemetryData> {
  return await invoke('get_telemetry');
}

export async function toggleAgent(run: boolean): Promise<string> {
  return await invoke('toggle_agent', { run });
}

export async function sendMessage(message: string): Promise<DualResponse> {
  return await invoke('send_message', { message });
}

export async function getDualResponse(message: string): Promise<DualResponse> {
  return await invoke('get_dual_response', { message });
}

export async function getChatHistory(): Promise<ChatMessage[]> {
  return await invoke('get_chat_history');
}

export async function checkpoint(): Promise<string> {
  return await invoke('checkpoint');
}

export async function launchDemo(demo: string): Promise<string> {
  return await invoke('launch_demo', { demo });
}

export async function runCargoTests(): Promise<string> {
  return await invoke('run_cargo_tests');
}

export async function exportBrain(): Promise<string> {
  return await invoke('export_brain');
}

export async function getTrainingLog(): Promise<TeacherLog[]> {
  return await invoke('get_training_log');
}

export async function startAutonomousMode(): Promise<string> {
  return await invoke('start_autonomous_mode');
}

export async function stopAutonomousMode(): Promise<string> {
  return await invoke('stop_autonomous_mode');
}

export async function setVoiceThreshold(threshold: number): Promise<string> {
  return await invoke('set_voice_threshold', { threshold });
}

export async function checkVoiceActivity(): Promise<string | null> {
  return await invoke('check_voice_activity');
}

export async function executeMotorAction(action: string): Promise<string> {
  return await invoke('execute_motor_action', { action });
}

