import torch
import pandas as pd
import time
import random
from pathlib import Path

from AIcodebook.datasets.dataset_config import DatasetConfig
from AIcodebook.model.transformer.util.dataset import ko2enTransitionDataset
from AIcodebook.model.transformer.configuration_transformer import (
    TransformerTrainingConfig,
)
from AIcodebook.model.transformer.modeling_transformer import Transformer
from AIcodebook.model.transformer.util.scheduler import NoamScheduler
from AIcodebook.model.transformer.util.util import count_parameters


# * ======================================== 0. Setting ========================================
cfg = TransformerTrainingConfig

random_seed = 0
torch.manual_seed(random_seed)
torch.cuda.manual_seed(random_seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
random.seed(random_seed)

# * ======================================== 1. Prepare Dataset and Dataloader ========================================
data_path = DatasetConfig().get_data_file("ko2en_translation_dataset.xlsx")

data = pd.read_excel(data_path)
print(f"데이터 로드 성공: {len(data)}개 행")

ko2en_dataset = ko2enTransitionDataset(data)

train_DS = torch.utils.data.Subset(ko2en_dataset, range(0, 94000))
val_DS = torch.utils.data.Subset(ko2en_dataset, range(94000, 98000))

train_dataloader = torch.utils.data.DataLoader(
    train_DS, batch_size=cfg.batch_size, shuffle=True
)
val_dataloader = torch.utils.data.DataLoader(
    val_DS, batch_size=cfg.batch_size, shuffle=False
)

# * ======================================== 2. Load Model ========================================

# model = Transformer()
# print(f"The model has {count_parameters(model):,} trainable parameters")

# def train(model, train_dataloader, criterion, optimizer, scheduler=None):
#     model.train()
#     loss = 0
#     for i, batch in enumerate(train_dataloader):

#         y_hat = model(batch.src, batch.trg[:, :-1])[0]  # ? 왜 0 이 붙지?


# def evaluate(model, val_dataloader, criterion):
#     model.eval()
#     epoch_loss = 0
#     batch_bleu = []

#     with torch.no_grad():
#         for i, (src_texts, trg_texts) in enumerate(val_dataloader):

#             y_hat = model(src, trg[:, :-1])[0]


# def run(total_epoch, best_loss):
#     train_losses, val_losses, bleus = [], [], []
#     for step in range(cfg.num_epochs):
#         start_time = time.time()
#         train_loss = train(model, train_datalodaer, optimizer, criterion, clip)
#         val_loss, bleu = evaluate(model, val_dataloader, criterion)
#         end_time = time.time()


# if __name__ == "__main__":
#     run(total_epoch, best_loss)
