# utils.py

import numpy as np
import random
from typing import List, Dict

def split_episodes(episodes: List[Dict], train_ratio: float, val_ratio: float, seed: int) -> Dict[str, List[Dict]]:
    """將 RL Episodes 劃分為訓練、驗證和測試集。"""
    random.seed(seed)
    np.random.seed(seed)
    
    if not episodes:
        return {'train': [], 'val': [], 'test': []}
        
    indices = np.arange(len(episodes))
    np.random.shuffle(indices)
    
    train_end = int(train_ratio * len(episodes))
    val_end = train_end + int(val_ratio * len(episodes))
    
    return {
        'train': [episodes[i] for i in indices[:train_end]],
        'val': [episodes[i] for i in indices[train_end:val_end]],
        'test': [episodes[i] for i in indices[val_end:]]
    }
