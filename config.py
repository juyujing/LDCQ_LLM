# config.py

import torch
import numpy as np
import random
import pandas as pd
from datetime import datetime, timedelta

# --- 核心配置 ---
RL_CONFIG = {
    'llama_model_id': "meta-llama/Meta-Llama-3.1-70B-Instruct",
    'state_dim': 47,
    'a_dim': 5,
    'z_dim': 32,
    'h_dim': 512,
    'horizon': 10,
    'n_diffusion_steps': 200,
    'n_q_samples': 500,
    'gamma': 0.99,
    'beta': 0.05,
    'guide_w': 1.0,
    'learning_rate_vae': 1e-4,
    'learning_rate_q': 1e-4,
    'learning_rate_diff': 5e-5,
    'batch_size': 32,
    'train_steps': 100, # 測試時的訓練步數
    'seed': 42
}

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# --- Mock Data Generation Helper ---
def mock_raw_dataframe(num_hadms: int, time_points: int) -> pd.DataFrame:
    """生成 Mock 原始數據框，結構類似於 MIMIC-III Lab Events"""
    data = {
        'hadm_id': np.repeat(np.arange(1000, 1000 + num_hadms), time_points),
        'charttime': [datetime.now() + timedelta(hours=h) for _ in range(num_hadms) for h in range(time_points)],
        'itemid': np.random.choice(np.arange(50900, 50950), num_hadms * time_points), 
        'valuenum': np.random.randn(num_hadms * time_points) * 10 + 70,
        'valueuom': 'mg/dL'
    }
    return pd.DataFrame(data)

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(RL_CONFIG['seed'])