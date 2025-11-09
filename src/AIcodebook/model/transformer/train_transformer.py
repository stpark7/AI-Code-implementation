import torch
import pandas as pd
from pathlib import Path

from AIcodebook.datasets.dataset_config import DatasetConfig
from AIcodebook.datasets.ko2en_transition_dataset import ko2enTransitionDataset
from AIcodebook.model.transformer.configuration_transformer import TransformerTrainingConfig

cfg = TransformerTrainingConfig

# * ======================================== 1. Prepare Dataset and Dataloader ========================================
# TODO : remove hardcode
data_path = DatasetConfig().get_data_file('ko2en_translation_dataset.xlsx')

if not data_path.exists():
    raise FileNotFoundError(f"파일을 찾을 수 없습니다: {data_path.absolute()}")

try:
    data = pd.read_excel(data_path)
    print(f"데이터 로드 성공: {len(data)}개 행")
except PermissionError:
    raise PermissionError(f"파일 접근 권한이 없습니다: {data_path}")
except Exception as e:
    raise Exception(f"파일 읽기 중 오류 발생: {str(e)}")
ko2en_dataset = ko2enTransitionDataset(data)

train_DS, val_DS, test_DS = torch.utils.data.random_split(ko2en_dataset, [94000, 4000, 2000])

train_DL = torch.utils.data.DataLoader(train_DS, batch_size=cfg.batch_size, shuffle=True)
val_DL = torch.utils.data.DataLoader(val_DS, batch_size=cfg.batch_size, shuffle=True)
test_DL = torch.utils.data.DataLoader(test_DS, batch_size=cfg.batch_size, shuffle=True)

# train_DL 테스트
for src_texts, trg_texts in train_DL:

    print(src_texts)
    print(trg_texts)
    print(len(src_texts))
    print(len(trg_texts))
    break


# * ======================================== 1. Prepare Dataset and Dataloader ========================================