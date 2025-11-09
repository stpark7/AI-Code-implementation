import torch
import pandas as pd
import time
from pathlib import Path

from transformers import MarianTokenizer
from AIcodebook.datasets.dataset_config import DatasetConfig
from AIcodebook.datasets.ko2en_transition_dataset import ko2enTransitionDataset
from AIcodebook.model.transformer.configuration_transformer import TransformerTrainingConfig
from AIcodebook.model.transformer.modeling_transformer import Transformer
from AIcodebook.model.transformer.util import NoamScheduler, count_parameters

cfg = TransformerTrainingConfig

# * ======================================== 1. Prepare Dataset and Dataloader ========================================
# TODO : remove hardcode
data_path = DatasetConfig().get_data_file('ko2en_translation_dataset.xlsx')


data = pd.read_excel(data_path)
print(f"데이터 로드 성공: {len(data)}개 행")

ko2en_dataset = ko2enTransitionDataset(data)

train_DS, val_DS, test_DS = torch.utils.data.random_split(ko2en_dataset, [94000, 4000, 2000]) # ! test데이터 안섞이도록 수정해야함.

train_dataloader = torch.utils.data.DataLoader(train_DS, batch_size=cfg.batch_size, shuffle=True)
val_dataloader = torch.utils.data.DataLoader(val_DS, batch_size=cfg.batch_size, shuffle=True)

# * ======================================== 2. Load Model ========================================

model = Transformer()
print(f'The model has {count_parameters(model):,} trainable parameters')

tokenizer = MarianTokenizer.from_pretrained('Helsinki-NLP/opus-mt-ko-en')

def train(model, train_dataloader, criterion, optimizer, scheduler = None):
    model.train()
    loss = 0
    for i, (src_texts, trg_texts) in enumerate(train_dataloader):
        # tokenizing raw data
        src = tokenizer(src_texts, padding=True, truncation=True, max_length=cfg.max_len, return_tensors='pt', add_special_tokens = False).input_ids
        trg_texts = ['</s> ' + s for s in trg_texts]
        trg = tokenizer(trg_texts, padding=True, truncation=True, max_length = cfg.max_len, return_tensors='pt', add_special_tokens = True).input_ids

        y_hat = model(src, trg[:,:-1])[0] # ? 왜 0 이 붙지?

        
def evaluate(model, val_dataloader, criterion):
    model.eval()
    epoch_loss = 0
    batch_bleu = []
    
    with torch.no_grad():
        for i, (src_texts, trg_texts) in enumerate(val_dataloader):
            
        # tokenizing raw data
        src = tokenizer(src_texts, padding=True, truncation=True, max_length=cfg.max_len, return_tensors='pt', add_special_tokens = False).input_ids
        trg_texts = ['</s> ' + s for s in trg_texts]
        trg = tokenizer(trg_texts, padding=True, truncation=True, max_length = cfg.max_len, return_tensors='pt', add_special_tokens = True).input_ids
        
        y_hat = model(src, trg[:,:-1])[0]

            
        
def run(total_epoch, best_loss):
    train_losses, val_losses, bleus = [], [], []
    for step in range(cfg.num_epochs):
        start_time = time.time()
        train_loss = train(model, train_datalodaer, optimizer, criterion, clip)
        val_loss, bleu = evaluate(model, val_dataloader, criterion)
        end_time = time.time()

if __name__ == "__main__":
    run(total_epoch, best_loss)