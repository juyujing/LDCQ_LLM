# dataloader.py
import random
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.distributed as dist
from typing import Dict, List, Tuple
from sklearn.preprocessing import StandardScaler

class DTDataset(Dataset):
    """
    Decision Transformer 樣式的數據集，用於切分軌跡片段。
    """
    def __init__(self, trajectories: List[Dict], config: Dict):
        self.trajectories = trajectories
        self.config = config
        self.max_len = config['max_len']

    def __len__(self):
        return len(self.trajectories)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        traj = self.trajectories[idx]
        traj_len = traj['states'].shape[0]
        
        # 確保 traj_len > self.max_len，如果不是，則取整個軌跡
        if traj_len < self.max_len:
            # 填充到 max_len (但由於 process_mimic_for_dt 已經保證了長度，這裡主要是安全檢查)
            pad_len = self.max_len - traj_len
            
            states = np.pad(traj['states'], ((0, pad_len), (0, 0)), 'constant')
            actions = np.pad(traj['actions'], ((0, pad_len), (0, 0)), 'constant')
            returns_to_go = np.pad(traj['returns_to_go'], (0, pad_len), 'constant')
            timesteps = np.arange(0, self.max_len, dtype=np.int64)
            start_idx = 0 # 其實不重要
            
        else:
            # 隨機選擇一個 max_len 長度的片段
            start_idx = random.randint(0, traj_len - self.max_len)
            
            states = traj['states'][start_idx : start_idx + self.max_len]
            actions = traj['actions'][start_idx : start_idx + self.max_len]
            returns_to_go = traj['returns_to_go'][start_idx : start_idx + self.max_len]
            timesteps = np.arange(start_idx, start_idx + self.max_len, dtype=np.int64)

        return {
            'states': torch.from_numpy(states).float(), 
            'actions': torch.from_numpy(actions).float(),
            'returns_to_go': torch.from_numpy(returns_to_go).float().unsqueeze(-1), 
            'timesteps': torch.from_numpy(timesteps).long()
        }

# --- 2. 數據處理與模擬 ---
def process_mimic_for_dt(config: Dict) -> Tuple[List[Dict], Dict]:
    """
    模擬 MIMIC 敗血症軌跡數據，並執行標準化。
    """
    print("[INFO] 敗血症のシミュレーションデータを作成して処理しています...")
    # 增加患者數目以獲得足夠的訓練數據
    num_patients, max_traj_len = 5000, 72 
    state_dim, action_dim = config['state_dim'], config['a_dim']
    all_trajectories = []

    for i in range(num_patients):
        traj_len = random.randint(config['max_len'], max_traj_len) 
        
        states = np.random.normal(loc=10, scale=5, size=(traj_len, state_dim))
        actions = np.random.randint(0, 5, size=(traj_len, action_dim)).astype(float)
        
        is_death = random.random() < 0.2
        rewards = np.full(traj_len, -0.1) 
        rewards[-1] = -100 if is_death else 100 

        returns_to_go = np.zeros_like(rewards, dtype=float)
        running_return = 0
        for t in reversed(range(traj_len)):
            running_return = running_return * config['gamma'] + rewards[t]
            returns_to_go[t] = running_return
            
        all_trajectories.append({
            'states': states, 'actions': actions, 'rewards': rewards,
            'returns_to_go': returns_to_go
        })
        
    print(f"[SUCCESS] {len(all_trajectories)} 個の軌跡データの生成に成功しました。")

    all_states = np.concatenate([traj['states'] for traj in all_trajectories])
    all_actions = np.concatenate([traj['actions'] for traj in all_trajectories])
    
    state_scaler = StandardScaler()
    action_scaler = StandardScaler()
    
    state_scaler.fit(all_states)
    action_scaler.fit(all_actions)
    
    for traj in all_trajectories:
        traj['states'] = state_scaler.transform(traj['states'])
        traj['actions'] = action_scaler.transform(traj['actions'])

    scalers = {'state': state_scaler, 'action': action_scaler}
    return all_trajectories, scalers

# --- 3. 數據加載器準備 ---
def prepare_dt_data(config: Dict) -> Tuple[DataLoader, DataLoader, Dict]:
    """
    データローダのトレーニングと検証を準備し、分散サンプリングを処理します。
    """
    trajectories, scalers = process_mimic_for_dt(config)
    num_train = int(len(trajectories) * 0.9)
    train_trajs, val_trajs = trajectories[:num_train], trajectories[num_train:]
    
    train_dataset = DTDataset(train_trajs, config)
    val_dataset = DTDataset(val_trajs, config)
    
    # 設置 DistributedSampler
    if dist.is_initialized():
        print("[INFO] 分散環境を検出し、DistributedSamplerを使います。")
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, shuffle=True)
        shuffle = False
    else:
        print("[INFO] 単体モードで動作し、通常のDataLoaderを使います。")
        train_sampler = None
        shuffle = True
        
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config['batch_size'], 
        sampler=train_sampler, 
        shuffle=shuffle, 
        num_workers=2,
        pin_memory=True
    )
    # Val Loader にはつうじょう通常 Sampler必要ありません
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config['batch_size'], 
        shuffle=False, 
        num_workers=2, 
        pin_memory=True
    )
    
    return train_loader, val_loader, scalers