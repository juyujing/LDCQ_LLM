# split.py

import numpy as np
from typing import List, Dict, Tuple
import random

def split_episodes(episodes: List[Dict], train_ratio: float, val_ratio: float, seed: int = 42) -> Dict[str, List[Dict]]:
    """
    將 RL Episodes 劃分為訓練、驗證和測試集。
    """
    random.seed(seed)
    np.random.seed(seed)
    
    n = len(episodes)
    test_ratio = 1.0 - train_ratio - val_ratio
    
    if test_ratio < 0:
        raise ValueError("Train and validation ratios exceed 1.0")

    indices = np.arange(n)
    np.random.shuffle(indices)
    
    train_end = int(train_ratio * n)
    val_end = int((train_ratio + val_ratio) * n)
    
    train_eps = [episodes[i] for i in indices[:train_end]]
    val_eps = [episodes[i] for i in indices[train_end:val_end]]
    test_eps = [episodes[i] for i in indices[val_end:]]
    
    return {
        'train': train_eps,
        'val': val_eps,
        'test': test_eps
    }