from dataclasses import dataclass

@dataclass
class TransformerTrainingConfig:
    # Training hyperparameters
    batch_size: int = 128
    num_epochs: int = 1000
    max_len: int = 100
    lambda_l2: float = 0
    
    # Scheduler configuration
    scheduler_name: str = 'Noam'
    warmup_steps: int = 1000
    lr_scale: float = 0.5
    
    # Model paths
    save_model_path: str = 'a'

    def __post_init__(self):
        """Input validation (not exhaustive)."""
        
        if self.scheduler_name not in ['Noam', 'Cos']:
            raise ValueError(...)
        
    # def get_scheduler_config(self):
    #     if self.scheduler_name == 'Noam':
    #         return NoamSchedulerConfig(...)
    #     elif self.scheduler_name == 'Cos':
    #         return CosineSchedulerConfig(...)