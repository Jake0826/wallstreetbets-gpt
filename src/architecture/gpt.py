import math 
import yaml
import numpy as np
import torch 
import torch.nn as nn 
import torch.nn.functional as F
from src.architecture.transformer import TransformerBlock
from src.architecture.norm import RMSNorm

class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg 

        self.embedding_layer = nn.Embedding(cfg['vocab_size'], cfg['d_model'])
        self.emb_dropout = nn.Dropout(cfg['dropout'])
        self.transformer_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg['num_layers'])]
        )
        self.final_rms_norm = RMSNorm(cfg)
        self.linear_output_layer = nn.Linear(cfg['d_model'], cfg['vocab_size']) 

    def forward(self, x):
        B, tokens = x.shape 
        x = self.embedding_layer(x)
        x = self.emb_dropout(x)
        x = self.transformer_blocks(x)
        x = self.final_rms_norm(x)
        x = self.linear_output_layer(x)
        return x