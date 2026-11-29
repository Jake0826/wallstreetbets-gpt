import math 
import yaml
import numpy as np
import torch 
import torch.nn as nn 
import torch.nn.functional as F

class Expert(nn.Module):
    def __init__(self, cfg):
        super().__init__() 
        self.d_model = cfg['d_model'] 
        self.dropout = cfg['dropout'] 
        self.net = nn.Sequential(
            nn.Linear(cfg['d_model'] , 4 * cfg['d_model'] ),
            nn.GELU(),
            nn.Linear(4 * cfg['d_model'] , cfg['d_model'] ),
            nn.Dropout(cfg['dropout'])
        )
    def forward(self, x):
        return self.net(x)

class NoisyTopkRouter(nn.Module):
    def __init__(self, cfg):
        super().__init__() 
        self.d_model = cfg['d_model']
        self.num_experts = cfg['num_experts']
        self.top_k = cfg['top_k_moe']
        self.topkrouter_linear = nn.Linear(cfg['d_model'], cfg['num_experts'])
        self.noise_linear = nn.Linear(cfg['d_model'], cfg['num_experts'])

    def forward(self, x):
        logits = self.topkrouter_linear(x)

        noise_logits = self.noise_linear(x)
        noise = torch.rand_like(logits) * F.softplus(noise_logits)
        noisy_logits = logits + noise

        top_k_logits, indicies = noisy_logits.topk(self.top_k, dim=-1)
        zeros = torch.full_like(noisy_logits, float('-inf'))
        sparse_logits = zeros.scatter(-1, indicies, top_k_logits)
        router_output = F.softmax(sparse_logits, dim=-1)
        return router_output, indicies    

class SparseMoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.router = NoisyTopkRouter(cfg)
        self.experts = nn.ModuleList([Expert(cfg) for _ in range(cfg['num_experts'])])
        self.top_k = cfg['top_k_moe'] 
    
    def forward(self, x):
        gating_output, indices = self.router(x)
        final_output = torch.zeros_like(x)

        #reshape for batching processing 
        flat_x = x.view(-1, x.size(-1))
        flat_gating_output = gating_output.view(-1, gating_output.size(-1))

        for i, expert in enumerate(self.experts):
            expert_mask = (indices == i).any(dim=-1)
            flat_mask = expert_mask.view(-1)

            if flat_mask.any():
                expert_input = flat_x[flat_mask]
                expert_output = expert(expert_input)

                gating_scores = flat_gating_output[flat_mask, i].unsqueeze(1)
                weighted_output = expert_output * gating_scores 

                final_output.view(-1, x.size(-1))[flat_mask] += weighted_output
        return final_output
    