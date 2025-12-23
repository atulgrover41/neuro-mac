pub mod reservoir;
pub mod plasticity;
pub mod hive;
pub mod mind;
pub mod policy;
pub mod memory;
pub mod general;
pub mod soldier;
pub mod teacher;
pub mod config;
pub mod dream;

// Re-export main types for convenience
pub use reservoir::{Reservoir, ReservoirConfig};
pub use plasticity::BlockDiagonalRLS;
pub use hive::{LiquidHive, NeuroConfig, LiquidExpert, DiskExpert};
pub use mind::{Mind, Goal, MotorGoal, Context};
pub use policy::{Policy, PolicyStep, PolicyManager};
pub use memory::{Hippocampus, MemoryRecord};
pub use general::{General, GeneralContext, GeneralRequest, GeneralResponse};
pub use soldier::{Soldier, SoldierConfig, SoldierTelemetry};
pub use teacher::{Teacher, TeacherConfig, TeacherLog};
pub use config::NeuroMacConfig;
pub use dream::{DreamEngine, DreamConfig, DreamRecord};

use std::sync::Arc;
use std::path::PathBuf;

/// The unified NeuroMAC system - General + Soldier architecture
pub struct NeuroMAC {
    pub soldier: Soldier,
    pub general: General,
    pub policy_manager: Arc<PolicyManager>,
}

impl NeuroMAC {
    /// Create a new NeuroMAC system
    pub fn new(device: &candle_core::Device) -> anyhow::Result<Self> {
        let config = SoldierConfig::default();
        let policy_manager = Arc::new(PolicyManager::new());
        let soldier = Soldier::new(config, device, policy_manager.clone())?;
        let general = General::new(policy_manager.clone());
        
        Ok(Self {
            soldier,
            general,
            policy_manager,
        })
    }
    
    /// Create with custom config
    pub fn with_config(config: SoldierConfig, device: &candle_core::Device) -> anyhow::Result<Self> {
        let policy_manager = Arc::new(PolicyManager::new());
        let soldier = Soldier::new(config, device, policy_manager.clone())?;
        let general = General::new(policy_manager.clone());
        
        Ok(Self {
            soldier,
            general,
            policy_manager,
        })
    }
    
    /// Send a command to the General (async processing)
    pub fn command(&self, command: String, context: GeneralContext) {
        let memories = self.soldier.recent_memories(5);
        self.general.command_sync(command, context, memories);
    }
    
    /// Run one tick of the Soldier
    pub fn tick(
        &mut self,
        input: &candle_core::Tensor,
        context: &str,
    ) -> anyhow::Result<Option<PolicyStep>> {
        self.soldier.tick(input, context)
    }
    
    /// Get telemetry
    pub fn get_telemetry(&self) -> SoldierTelemetry {
        self.soldier.get_telemetry().read().unwrap().clone()
    }
    
    /// Checkpoint
    pub fn checkpoint(&mut self) -> anyhow::Result<()> {
        self.soldier.checkpoint()
    }
}
