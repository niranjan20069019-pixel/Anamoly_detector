import json
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any

@dataclass
class RFModelConfig:
    # Model Hyperparameters
    n_estimators: int = 200
    max_depth: int = 20
    min_samples_split: int = 5
    min_samples_leaf: int = 2
    max_features: str = 'sqrt'
    class_weight: str = 'balanced'
    random_state: int = 42
    n_jobs: int = -1
    
    # Dataset & Feature columns
    timestamp_col: str = 'timestamp'
    label_col: str = 'label'
    sensor_features: List[str] = field(default_factory=lambda: [
        'Temperature', 'Pressure', 'Flow', 'Vibration', 'Voltage', 'Current'
    ])
    
    # Feature Engineering options
    enable_feature_engineering: bool = True
    lag_steps: int = 3
    rolling_window: int = 5
    
    # General config
    classification_threshold: float = 0.5
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
        
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'RFModelConfig':
        return cls(**data)

print('config.py written successfully.')
