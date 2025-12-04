# ppo_dataloader.py

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from typing import List, Dict
import random
import numpy as np
import torch.distributed as dist

class PPODataset(Dataset):
    def __init__(self, text_prompts: List[str], tokenizer: AutoTokenizer, max_len: int):
        self.prompts = text_prompts
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        prompt_text = self.prompts[idx]
        tokenized = self.tokenizer(
            prompt_text,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        # 返回的張量應該是1D的
        return {
            "input_ids": tokenized["input_ids"].squeeze(0),
            "attention_mask": tokenized["attention_mask"].squeeze(0)
        }

def prepare_ppo_data(config: Dict, rank: int, world_size: int) -> DataLoader:
    """
    為 PPO 訓練準備數據，並確保在分佈式環境下正確工作。
    """
    
    # 只有主進程（rank 0）負責創建數據
    if rank == 0:
        print("[INFO] 主進程 (rank 0) 正在創建並處理模擬的敗血症文本提示...")
        # 在真實應用中，這裡會是您從 MIMIC-III NOTEEVENTS.csv 中提取和處理的邏輯
        mock_prompts = [
            f"Patient {i}: Critical vitals. HR>120, MAP<65, Lactate>4. Suggest immediate sepsis protocol action." 
            for i in range(8000) # 創建足夠多的數據以進行分佈式訓練
        ]
        print(f"[SUCCESS] 主進程成功生成 {len(mock_prompts)} 條訓練數據。")
    else:
        # 其他進程創建一個空列表
        mock_prompts = []

    # 使用 dist.broadcast_object_list 將 rank 0 的數據廣播給所有其他進程
    dist.broadcast_object_list(mock_prompts, src=0)

    # 現在，所有進程都擁有了一份完全相同的 mock_prompts 數據
    
    tokenizer = AutoTokenizer.from_pretrained(config['model_id'])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = PPODataset(mock_prompts, tokenizer, config['max_len'])
    
    # FSDP 需要 DistributedSampler
    sampler = torch.utils.data.distributed.DistributedSampler(
        dataset,
        rank=rank,
        num_replicas=world_size,
        shuffle=True,
        seed=42
    )
    
    # 核心修正：num_workers 必須設置為 0，以避免嵌套多進程
    loader = DataLoader(
        dataset, 
        batch_size=config['batch_size'], 
        sampler=sampler,
        num_workers=0, # <-- 絕對關鍵的修正
        pin_memory=True
    )
    
    if rank == 0:
        print(f"[INFO] 所有進程的 DataLoader 均已準備就緒。")
        
    return loader