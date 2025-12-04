# main.py

import os
import torch
import torch.optim as optim
import torch.distributed as dist
import torch.multiprocessing as mp
import random
import numpy as np
from typing import Dict
from functools import partial

# FSDP and Transformers imports
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import StateDictType, FullStateDictConfig
from torch.distributed.fsdp import ShardingStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers.models.llama.modeling_llama import LlamaDecoderLayer

# Local imports
from dataloader import prepare_dt_data 
from model import LDCQ_LLM_Model, LDCQ_LLM_Loss

# ==============================================================================
# CONFIGURATION
# ==============================================================================
TRAIN_CONFIG = {
    # INPUT: The base model to start fine-tuning from
    'model_id': "meta-llama/Meta-Llama-3.1-70B-Instruct", 
    
    # OUTPUT: Where to save the fine-tuned model
    'output_dir': "./llama_dt_sepsis_policy_70b_bf16",

    # Training Hyperparameters
    'num_epochs': 3, 
    'batch_size': 4,
    'learning_rate': 1e-6, 
    'log_interval': 1,
    
    # Data Parameters
    'max_len': 64,         
    
    # Model Parameters (LDCQ)
    'horizon': 8,          
    'state_dim': 15,       
    'a_dim': 5,            
    'z_dim': 32,           
    'h_dim': 512,          
    'n_q_samples': 10,     
    'gamma': 0.99,         
    'beta': 0.05,          
}

# Set seeds
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

# ==============================================================================
# INFRASTRUCTURE
# ==============================================================================
def setup(rank: int, world_size: int):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def cleanup():
    dist.destroy_process_group()

def save_checkpoint(model, rank, output_dir):
    """
    Saves the FSDP model to the specified output directory.
    Uses FULL_STATE_DICT to gather parameters to rank 0 for saving.
    """
    if rank == 0:
        print(f"Saving model to {output_dir}...")
        os.makedirs(output_dir, exist_ok=True)

    # Configuration to offload state dict to CPU to avoid OOM
    save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_policy):
        cpu_state = model.state_dict()
    
    if rank == 0:
        # Save the model weights
        torch.save(cpu_state, os.path.join(output_dir, "pytorch_model.bin"))
        print("Model weights saved successfully.")
        
        # Note: You should also save the tokenizer in the main process if possible
        # but since the tokenizer is inside the model class, we assume standard loading

# ==============================================================================
# TRAIN LOOP
# ==============================================================================
def train_epoch(rank: int, model: FSDP, loader: torch.utils.data.DataLoader, optimizer: optim.Optimizer, epoch: int):
    model.train()
    
    if isinstance(loader.sampler, torch.utils.data.distributed.DistributedSampler):
        loader.sampler.set_epoch(epoch)

    for step, batch in enumerate(loader):
        optimizer.zero_grad()
        
        try:
            # Calculate Loss using the static method in model.py
            # This handles slicing max_len into horizon internally
            losses = LDCQ_LLM_Loss.compute_all_losses(model, batch)
            
            total_loss = losses['q_loss'] + losses['policy_loss'] + losses['diffusion_loss']
            
            total_loss.backward()
            optimizer.step()

            if rank == 0 and step % TRAIN_CONFIG['log_interval'] == 0:
                print(f"[Epoch {epoch+1}][Step {step}/{len(loader)}] "
                      f"Total: {total_loss.item():.4f} | "
                      f"Policy: {losses['policy_loss'].item():.4f} | "
                      f"Q: {losses['q_loss'].item():.4f} | "
                      f"Diff: {losses['diffusion_loss'].item():.4f}")
        
        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"[Rank {rank}] WARNING: OOM at step {step}. Skipping batch.")
                if hasattr(torch.cuda, 'empty_cache'):
                    torch.cuda.empty_cache()
            else:
                raise e

# ==============================================================================
# MAIN WORKER
# ==============================================================================
def main_worker(rank: int, world_size: int, config: Dict):
    try:
        setup(rank, world_size)
        dist.barrier()

        # 1. Prepare Data
        if rank == 0: print("Loading data...")
        train_loader, _, _ = prepare_dt_data(config)
        
        # 2. FSDP Wrapping Policy
        llama_auto_wrap_policy = partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls={LlamaDecoderLayer},
        )

        # 3. Initialize Model on CPU (Base Model)
        if rank == 0: print(f"Initializing base model: {config['model_id']}")
        base_model = LDCQ_LLM_Model(config, config['model_id'])
        
        # 4. Wrap with FSDP
        # This moves shards to GPU
        model = FSDP(
            base_model,
            auto_wrap_policy=llama_auto_wrap_policy,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            device_id=rank,
            use_orig_params=True 
        )
        if rank == 0: print("FSDP Initialization Complete.")

        # 5. Optimizer
        optimizer = optim.AdamW(model.parameters(), lr=config['learning_rate'])

        # 6. Train
        if rank == 0: print("Starting fine-tuning...")
        for epoch in range(config['num_epochs']):
            train_epoch(rank, model, train_loader, optimizer, epoch)
            dist.barrier()

        # 7. Save the Fine-Tuned Model
        if rank == 0: print("Training complete. Saving model...")
        save_checkpoint(model, rank, config['output_dir'])

    finally:
        cleanup()

if __name__ == '__main__':
    # Set visible GPUs
    os.environ['CUDA_VISIBLE_DEVICES'] = "0,1,2,5"
    
    WORLD_SIZE = torch.cuda.device_count()
    if WORLD_SIZE < 2:
        print("Error: FSDP requires at least 2 GPUs.")
        exit(1)
        
    print(f"Detected {WORLD_SIZE} GPUs. Starting training...")
    mp.spawn(main_worker, args=(WORLD_SIZE, TRAIN_CONFIG), nprocs=WORLD_SIZE, join=True)