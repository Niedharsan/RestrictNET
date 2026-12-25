"""Original M2 network and N1 convolutional backbone, with no trained parameters."""
import torch
from torch import nn
from torch.nn import functional as F


def encoder():
    return nn.Sequential(nn.LayerNorm(64),nn.Linear(64,96),nn.GELU(),nn.Linear(96,21))

class Interaction(nn.Module):
    def __init__(self,flat=False):
        super().__init__()
        self.flat=flat
        if flat:
            self.network=nn.Sequential(nn.Linear(33,48),nn.GELU(),nn.Linear(48,32),nn.GELU(),nn.Linear(32,5))
        else:
            self.token=nn.Sequential(nn.Linear(11,32),nn.GELU(),nn.Linear(32,24),nn.GELU())
            self.out=nn.Sequential(nn.Linear(24,32),nn.GELU(),nn.Linear(32,5))

    def forward(self,sensitivity,overlap,activity):
        x=torch.cat([sensitivity,overlap.float().unsqueeze(-1),
                     F.one_hot(activity.long(),3).float()],dim=-1)
        if self.flat:
            return self.network(x.flatten(1))
        return self.out(self.token(x).sum(1))

class M2(nn.Module):
    def __init__(self,codes,flat=False):
        super().__init__()
        self.register_buffer('codes',codes.clone())
        self.encoder=encoder()
        self.head=Interaction(flat)

    def inputs(self,ids):
        return self.encoder(self.codes[ids]).reshape(-1,3,7).softmax(-1)

    def forward(self,ids,overlap,activity):
        return self.head(self.inputs(ids),overlap,activity)


def n1_backbone():
    return nn.Sequential(nn.Conv1d(4,48,7,padding=3),nn.GELU(),
                                            nn.Conv1d(48,48,7,padding=3),nn.GELU())
