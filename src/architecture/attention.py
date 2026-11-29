
import math 
import yaml
import numpy as np
import torch 
import torch.nn as nn 
import torch.nn.functional as F

class MultiHeadAttention(nn.Module): 
    def __init__(self, cfg):
        super().__init__()
        self.d_model = cfg['d_model']
        self.num_heads = cfg['num_heads']
        assert cfg['d_model'] % cfg['num_heads'] == 0, 'd_model % num_heads != 0'
        self.d_head = cfg['d_model'] // cfg['num_heads']
        self.sqrt_d_head = math.sqrt(self.d_head)
        self.context_length = cfg['context_length']

        self.W_q = nn.Linear(cfg['d_model'], cfg['d_model'])
        self.W_k = nn.Linear(cfg['d_model'], cfg['d_model'])
        self.W_v = nn.Linear(cfg['d_model'], cfg['d_model'])

        self.register_buffer('mask_bool', torch.triu(torch.ones(cfg['context_length'], cfg['context_length']), diagonal=1).bool())

        self.rope = RotaryPositionalEmbeddings(cfg)
        self.out_proj = nn.Linear(cfg['d_model'], cfg['d_model'])

        self.attn_dropout = nn.Dropout(cfg['dropout'])
        self.resid_dropout = nn.Dropout(cfg['dropout'])
    
    # x-> (B, tokens, d_model)
    def forward(self, x): 
        B, num_tokens, d_model = x.shape 
        assert d_model == self.d_model, 'invalid shape for x'

        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        Q = Q.view(B, num_tokens, self.num_heads, self.d_head).transpose(1, 2)
        K = K.view(B, num_tokens, self.num_heads, self.d_head).transpose(1, 2)
        V = V.view(B, num_tokens, self.num_heads, self.d_head).transpose(1, 2)

        Q = self.rope(Q)
        K = self.rope(K)
        

        attn_scores = Q @ K.transpose(2, 3) / self.sqrt_d_head
        attn_scores.masked_fill_(self.mask_bool[:num_tokens, :num_tokens], -torch.inf)  # type: ignore

        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        context_vectors = attn_weights @ V 
        context_vectors = context_vectors.transpose(1, 2)
        context_vectors = context_vectors.contiguous().view(B, num_tokens, d_model)

        return self.resid_dropout(self.out_proj(context_vectors))

class RotaryPositionalEmbeddings(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__() 
        self.d_head = cfg['d_model'] // cfg['num_heads']
        self.context_length = cfg['context_length']
        w = 10_000 ** (-torch.arange(0, self.d_head, 2) / self.d_head).unsqueeze(0)
        p = torch.arange(cfg['context_length']).unsqueeze(1)
        theta = w * p
        self.register_buffer('theta', torch.polar(torch.ones_like(theta), theta))

    # x: (B, num_heads, tokens, d_head)
    def forward(self, x):
        B, num_heads, tokens, d_head = x.shape

        x_complex = x.float().reshape(*x.shape[:-1], -1, 2)
        x_complex = torch.view_as_complex(x_complex)

        freqs_cis = self.theta[:tokens, :].unsqueeze(0).unsqueeze(0) # type: ignore
        x_rotated = x_complex * freqs_cis 
        x_rotated = torch.view_as_real(x_rotated)
        x_rotated = x_rotated.flatten(3)
        return x_rotated