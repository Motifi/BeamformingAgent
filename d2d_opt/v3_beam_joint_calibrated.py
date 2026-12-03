"""Low-capacity empirical field calibration with a bounded spatial correction."""
import torch
from torch import nn
from .v3_beam_joint_model import PosteriorStep


class GroupedContext(nn.Module):
    def forward(self,x):
        grouped=x.reshape(*x.shape[:-1],32,32)
        return grouped.mean(-1)/(grouped.square().mean(-1)+1e-6).sqrt()


class BoundedOutput(nn.Module):
    def __init__(self,inputs,size,nout,bound):
        super().__init__()
        self.layer=nn.Sequential(nn.Linear(inputs,size),nn.SiLU(),nn.Linear(size,nout))
        self.bound=bound
        nn.init.zeros_(self.layer[-1].weight);nn.init.zeros_(self.layer[-1].bias)

    def forward(self,x):
        return self.bound*self.layer(x).tanh()


class CalibratedStep(PosteriorStep):
    def __init__(self):
        super().__init__()
        self.context=GroupedContext()
        self.link=nn.Sequential(nn.Linear(67,24),nn.LayerNorm(24),nn.SiLU(),nn.Linear(24,64),nn.SiLU())
        self.field=BoundedOutput(144,24,28,.17)
        self.scale=BoundedOutput(64,12,1,.6)
        self.schedule=BoundedOutput(64,12,18,.7)
        self.rank=BoundedOutput(73,24,1,.35)
