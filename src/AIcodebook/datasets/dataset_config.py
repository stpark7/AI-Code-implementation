# src/AIcodebook/config.py
from pathlib import Path

class DatasetConfig:
    # 프로젝트 루트 자동 탐지
    DATA_ROOT = Path(__file__).parent / 'data'
    
    @staticmethod
    def get_data_file(filename: str) -> Path:
        """데이터 파일 경로 반환"""
        path = DatasetConfig.DATA_ROOT / filename
        if not path.exists():
            raise FileNotFoundError(f"파일을 찾을 수 없습니다: {path.absolute()}")
        return path