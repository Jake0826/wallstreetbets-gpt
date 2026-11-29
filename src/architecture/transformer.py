import math 
import yaml
import numpy as np
import torch 
import torch.nn as nn 
import torch.nn.functional as F
from src.architecture.attention import MultiHeadAttention
from src.architecture.moe import SparseMoE, Expert
from src.architecture.norm import RMSNorm

class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.RMSNorm_1 = RMSNorm(cfg)
        self.MultiHeadAttention = MultiHeadAttention(cfg)
        self.RMSNorm_2 = RMSNorm(cfg)
        self.MOE = Expert(cfg)

    
    def forward(self, x):
        x = x + self.MultiHeadAttention(self.RMSNorm_1(x))
        x = x + self.MOE(self.RMSNorm_2(x))
        return x 