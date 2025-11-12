import torch
from transformers import MarianTokenizer

class ko2enTransitionDataset(torch.utils.data.Dataset):
    def __init__(self, data, max_len=512):
        self.max_len = max_len
        self.tokenizer = MarianTokenizer.from_pretrained('Helsinki-NLP/opus-mt-ko-en')
        
        # 전체 데이터를 한 번에 토크나이징
        src_texts = data['원문'].tolist()
        trg_texts = ["</s> " + text for text in data['번역문'].tolist()]
        
        self.src = self.tokenizer(
            src_texts,
            padding='max_length',
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
            add_special_tokens=False,
        ).input_ids  # (num_samples, seq_len)
        
        self.trg = self.tokenizer(
            trg_texts,
            padding='max_length',
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
            add_special_tokens=True,
        ).input_ids  # (num_samples, seq_len)
    
    def __len__(self):
        return self.src.shape[0]
    
    def __getitem__(self, idx):
        return self.src[idx], self.trg[idx]