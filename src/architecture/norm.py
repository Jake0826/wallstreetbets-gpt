import math 
import yaml
import numpy as np
import torch 
import torch.nn as nn 
import torch.nn.functional as F

class RMSNorm(nn.Module): 
    def __init__(self, cfg):
        super().__init__()
        self.d_model = cfg['d_model'] 
        self.eps = cfg['eps'] 
        self.gamma = nn.Parameter(torch.ones(cfg['d_model']))
    
    def forward(self, x): 
        rms = torch.sqrt(torch.mean(torch.square(x), dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.gamma