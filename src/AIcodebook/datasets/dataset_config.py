# src/AIcodebook/config.py
from pathlib import Path

class DatasetConfig:
    # 프로젝트 루트 자동 탐지
    DATA_ROOT = Path(__file__).parent / 'data'
    
    @staticmethod
    def get_data_file(filename: str) -> Path:
        """Return the data file path"""
        path = DatasetConfig.DATA_ROOT / filename
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path.absolute()}")
        return path