# model.py

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Dict, List, Tuple
import os
from peft import LoraConfig, get_peft_model

# --- 1. Llama-based Policy Model ---
class LlamaDTPolicy(nn.Module):
    """
    使用 Llama 模型作為策略網絡，將 DT 數據轉換為文本提示。
    """
    def __init__(self, config: Dict, scalers: Dict):
        super().__init__()
        self.config = config
        self.scalers = scalers
        self.model_id = config.get("model_id", "meta-llama/Meta-Llama-3.1-70B-Instruct") 
        self.state_dim = config['state_dim']
        
        print(f"[INFO] 正在以 bfloat16 精度加載 Llama 模型: {self.model_id}...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, use_fast=True)
        if self.tokenizer.pad_token is None:
             self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            dtype=torch.bfloat16, 
            device_map="auto",  
            trust_remote_code=True,
            
            # --- 關鍵修正 ---
            # 移除 "flash_attention_2"
            # 使用 "sdpa" (PyTorch 2.0+ 內置的高性能注意力，無需額外安裝)
            attn_implementation="sdpa", 
        )
        
        # 啟用梯度檢查點以節省 VRAM
        self.model.gradient_checkpointing_enable()

        # 應用 LoRA/PEFT (非 QLoRA)
        peft_config = LoraConfig(
            r=16, 
            lora_alpha=32, 
            lora_dropout=0.05, 
            bias="none", 
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        )
        self.model = get_peft_model(self.model, peft_config)
        self.model.print_trainable_parameters() 


    def _create_prompt(self, state: torch.Tensor, returns_to_go: torch.Tensor, timestep: torch.Tensor) -> str:
        """
        將標準化後的 DT 數據轉換為 Llama 可處理的文本輸入。
        """
        
        state_scaler = self.scalers['state']
        state_np = state.squeeze(0).cpu().numpy()
        original_state_np = state_scaler.inverse_transform(state_np.reshape(1, -1)).flatten()
        
        sbp = original_state_np[0] if len(original_state_np) > 0 else 120.0
        hr = original_state_np[1] if len(original_state_np) > 1 else 80.0
        
        rtg_str = f"{returns_to_go.item():.2f}"
        
        prompt = (
            f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            f"You are an expert in critical care. Please recommend the best treatment strategy for the next hour based on the patient's current condition and expected total return (RTG). Your response should include specific medications or intervention measures**。\n\n"
            f"<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
            f"Time step: {timestep.item()}。Target RTG (Expected discounted total return): {rtg_str}。\n"
            f"Key physiological parameters: SBP (Systolic Blood Pressure)={sbp:.1f} mmHg, HR (Heart Rate)={hr:.1f} bpm。\n"
            f"Please provide the next action:\n\n"
            f"<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        )
        return prompt