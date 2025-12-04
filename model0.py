# model.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from typing import Optional, Dict, Tuple, List
import time
import traceback

class GRUEncoder(nn.Module):
    def __init__(self, state_dim, a_dim, z_dim, h_dim, n_gru_layers=2, **kwargs):
        super().__init__(); self.rnn = nn.GRU(input_size=state_dim + a_dim, hidden_size=h_dim, num_layers=n_gru_layers, batch_first=True, bidirectional=True); self.fc_mean = nn.Linear(h_dim * 2, z_dim); self.fc_std = nn.Linear(h_dim * 2, z_dim)
    def forward(self, states, actions):
        output, h_n = self.rnn(torch.cat([states, actions], dim=-1)); last_step_output = output[:, -1, :]; z_mean = self.fc_mean(last_step_output).unsqueeze(1); z_sig = F.softplus(self.fc_std(last_step_output)).unsqueeze(1); return z_mean, z_sig
class MLP_Q(nn.Module):
    def __init__(self, state_dim, z_dim, h_dim): super().__init__(); self.net = nn.Sequential(nn.Linear(state_dim + z_dim, h_dim), nn.ReLU(), nn.Linear(h_dim, 1))
    def forward(self, s, z): return self.net(torch.cat([s, z], dim=-1))
class Model_mlp_for_diffusion(nn.Module):
    def __init__(self, x_dim, h_dim, y_dim, **kwargs): super().__init__(); self.net = nn.Sequential(nn.Linear(x_dim, h_dim), nn.ReLU(), nn.Linear(h_dim, y_dim))
    def forward(self, y, x, t, context_mask): return self.net(x)
    def prior(self, s_t): z = self.net(s_t); return z, torch.ones_like(z)
class Model_Cond_Diffusion(nn.Module):
    def __init__(self, nn_model, **kwargs): super().__init__(); self.nn_model = nn_model
    def loss_on_batch(self, s_t, z_sampled, **kwargs): predicted_z_from_s = self.nn_model(None, s_t, None, None); return F.mse_loss(predicted_z_from_s, z_sampled)
    def sample(self, s_repeated, **kwargs): return self.nn_model(None, s_repeated, None, None)

# --- LDCQ-LLM ---
class LDCQ_LLM_Model(nn.Module):
    def __init__(self, rl_config: Dict, llama_model_id: str, **kwargs):
        super(LDCQ_LLM_Model, self).__init__(); self.rl_config, self.mixed_precision_dtype = rl_config, torch.bfloat16
        
        print(f"\n[INFO] Load Llama 3.1: {llama_model_id} with mixed precision: {self.mixed_precision_dtype} ...")
        start_time = time.time(); self.tokenizer = AutoTokenizer.from_pretrained(llama_model_id, use_fast=True)
        if self.tokenizer.pad_token is None: self.tokenizer.pad_token = self.tokenizer.eos_token
        try:
            self.llama_model = AutoModelForCausalLM.from_pretrained(
                llama_model_id, 
                torch_dtype=self.mixed_precision_dtype,
                device_map=None,
                low_cpu_mem_usage=True,
                use_cache=False
            )
            self.llama_dim = self.llama_model.config.hidden_size
            print(f"[SUCCESS] {time.time() - start_time:.2f} seconds.")
        except Exception as e:
            print(f"Warning! {type(e).__name__}: {e}")
            class MockConfig: hidden_size = 128
            self.llama_model = nn.Linear(10, 10); self.llama_model.config = MockConfig()
            self.llama_dim = self.llama_model.config.hidden_size

        state_dim, a_dim, z_dim, h_dim, horizon = rl_config['state_dim'], rl_config['a_dim'], rl_config['z_dim'], rl_config['h_dim'], rl_config['horizon']
        self.encoder = GRUEncoder(state_dim, a_dim, z_dim, h_dim)
        self.policy_head = nn.Linear(self.llama_dim, horizon * a_dim)
        nn_model_for_diffusion = Model_mlp_for_diffusion(state_dim, h_dim, z_dim)
        self.diffusion_prior = Model_Cond_Diffusion(nn_model_for_diffusion, **rl_config)
        self.q_net1, self.q_net2 = MLP_Q(state_dim, z_dim, h_dim), MLP_Q(state_dim, z_dim, h_dim)
        self.target_q_net1, self.target_q_net2 = MLP_Q(state_dim, z_dim, h_dim), MLP_Q(state_dim, z_dim, h_dim)
        
        for module in [self.encoder, self.policy_head, self.diffusion_prior, self.q_net1, self.q_net2, self.target_q_net1, self.target_q_net2]:
            module.to(dtype=self.mixed_precision_dtype)
            
        self.target_q_net1.load_state_dict(self.q_net1.state_dict()); self.target_q_net2.load_state_dict(self.q_net2.state_dict())
    
    def encode_to_llama_input(self, s, z, text_prompt): s_list = [f"{v:.2f}" for v in s.detach().cpu().to(torch.float32).numpy()]; z_list = [f"{v:.2f}" for v in z.detach().cpu().to(torch.float32).numpy()]; s_text, z_text = f"Patient State Vector: [{', '.join(s_list)}]", f"High-Level Plan Vector Z: [{', '.join(z_list)}]"; return [{"role": "system", "content": "You are a clinical decision support agent..."}, {"role": "user", "content": f"CURRENT STATE:\n{s_text}\n\nTREATMENT GOAL (Z):\n{z_text}\n\nTASK: {text_prompt}"}]
    
    def forward_policy(self, s, z, actions_H=None): 
        device = s.device 
        
        B, H = s.shape[0], self.rl_config['horizon']
        
        llama_inputs = [self.encode_to_llama_input(s[i], z[i], "Determine optimal actions.") for i in range(B)]
        prompt_texts = [self.tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) for msg in llama_inputs]
        
        encoded = self.tokenizer(prompt_texts, return_tensors="pt", padding=True, truncation=True).to(device)
        
        output = self.llama_model(**encoded, output_hidden_states=True)
        
        last_hidden_state = output.hidden_states[-1][:, -1, :]
        
        a_mean = self.policy_head(last_hidden_state).view(B, H, self.rl_config['a_dim'])
        
        policy_loss = F.mse_loss(a_mean, actions_H) if actions_H is not None else torch.tensor(0.0, device=device)
        return a_mean, policy_loss
    
    def sample_diffusion_z(self, s_batch, n_samples): s_repeated = s_batch.repeat_interleave(n_samples, dim=0); z_sampled_flat = self.diffusion_prior.sample(s_repeated); return z_sampled_flat.view(s_batch.shape[0], n_samples, self.rl_config['z_dim'])
    def update_target_networks(self, rho):
        for net, target_net in [(self.q_net1, self.target_q_net1), (self.q_net2, self.target_q_net2)]:
            for param, target_param in zip(net.parameters(), target_net.parameters()): target_param.data.copy_(rho * param.data + (1 - rho) * target_param.data)
    @torch.no_grad()
    def get_validation_q_values(self, batch): s_t = batch['s_t'].to(next(self.parameters()).device, dtype=self.mixed_precision_dtype); z_sampled = self.sample_diffusion_z(s_t, n_samples=1).squeeze(1); q1, q2 = self.q_net1(s_t, z_sampled), self.q_net2(s_t, z_sampled); return torch.min(q1, q2).mean()


class LDCQ_LLM_Loss:
    @staticmethod
    def adapt_batch(batch: Dict, config: Dict, device: torch.device, dtype: torch.dtype) -> Dict:
        if 's_t_plus_H' in batch:

            return {k: v.to(device, dtype=dtype) if torch.is_tensor(v) else v for k, v in batch.items()}

        H = config['horizon']
        gamma = config['gamma']
        
        states = batch['states'].to(device, dtype=dtype)
        actions = batch['actions'].to(device, dtype=dtype)
        rtg = batch['returns_to_go'].to(device, dtype=dtype) # Shape: [B, Max_Len, 1]
        
        B, Max_Len, _ = states.shape
        if Max_Len <= H:
            raise ValueError(f"錯誤：DataLoader 的 max_len ({Max_Len}) 必須大於模型的 horizon ({H})")

        s_t = states[:, 0, :]
        
        s_t_plus_H = states[:, H, :]
        
        states_H = states[:, :H, :]
        
        actions_H = actions[:, :H, :]
        
        rtg_0 = rtg[:, 0, 0]
        rtg_H = rtg[:, H, 0]
        R_H = rtg_0 - (gamma ** H) * rtg_H
        
        return {
            's_t': s_t,
            's_t_plus_H': s_t_plus_H,
            'states_H': states_H,
            'actions_H': actions_H,
            'R_H': R_H
        }

    @staticmethod
    def compute_all_losses(model: torch.nn.Module, batch: Dict) -> Dict:
        if hasattr(model, 'module'):
            real_model = model.module
        else:
            real_model = model
            
        device = next(real_model.parameters()).device
        dtype = real_model.mixed_precision_dtype
        config = real_model.rl_config
        
        processed_batch = LDCQ_LLM_Loss.adapt_batch(batch, config, device, dtype)
        
        s_t = processed_batch['s_t']
        s_t_plus_H = processed_batch['s_t_plus_H']
        R_H = processed_batch['R_H']
        states_H = processed_batch['states_H']
        actions_H = processed_batch['actions_H']
        
        B = s_t.shape[0]
        H, S, A = config['horizon'], config['state_dim'], config['a_dim']
        
        # 3. Encoder
        z_post_means, z_post_sigs = real_model.encoder(states_H, actions_H)
        z_sampled = torch.normal(z_post_means, z_post_sigs).squeeze(1) # [B, z_dim]
        
        # 4. Q-Learning (Target Q)
        with torch.no_grad():
            z_candidates = real_model.sample_diffusion_z(s_t_plus_H, config['n_q_samples'])
            
            s_repeated = s_t_plus_H.repeat_interleave(config['n_q_samples'], dim=0)
            z_flat = z_candidates.reshape(-1, config['z_dim'])
            
            q_target_min = torch.min(
                real_model.target_q_net1(s_repeated, z_flat), 
                real_model.target_q_net2(s_repeated, z_flat)
            ).view(B, config['n_q_samples'])
            
            max_q_target, _ = torch.max(q_target_min, dim=1)
            
            # Bellman 方程更新目標
            y_target = R_H + (config['gamma'] ** H) * max_q_target
        
        # 5. Q Loss calculation
        q1_sz = real_model.q_net1(s_t, z_sampled.detach()).squeeze(-1)
        q2_sz = real_model.q_net2(s_t, z_sampled.detach()).squeeze(-1)
        q_loss = F.mse_loss(q1_sz, y_target) + F.mse_loss(q2_sz, y_target)
        
        # 6. Policy Loss (LLM)
        _, llama_sl_loss = real_model.forward_policy(s_t, z_sampled, actions_H)
        
        # 7. Value Guidance Loss
        q1_for_guidance = real_model.q_net1(s_t, z_sampled).squeeze(-1)
        value_guidance_loss = -q1_for_guidance.mean()
        
        # 8. Diffusion Loss & KL Divergence
        diffusion_loss = real_model.diffusion_prior.loss_on_batch(s_t, z_sampled)
        
        z_prior_means, z_prior_sigs = real_model.diffusion_prior.nn_model.prior(s_t)
        z_post_dist = torch.distributions.Normal(z_post_means.squeeze(1), z_post_sigs.squeeze(1))
        z_prior_dist = torch.distributions.Normal(z_prior_means.squeeze(1), z_prior_sigs.squeeze(1))
        kl_loss = torch.mean(torch.distributions.kl.kl_divergence(z_post_dist, z_prior_dist))
        
        return {
            'q_loss': q_loss, 
            'policy_loss': llama_sl_loss + value_guidance_loss, 
            'diffusion_loss': diffusion_loss + config['beta'] * kl_loss
        }