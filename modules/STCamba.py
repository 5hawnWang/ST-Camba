import math
from dataclasses import dataclass
from typing import Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from modules.pscan import pscan
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn          

@dataclass
class CambaConfig:
    num_nodes: int # number of graph nodes (i.e. M)
    seq_len: int # sequense length (i.e. L)
    d_model: int # feature dim (i.e. N, must = in_dim + tod_emb_d + dow_emb_d)
    n_layers: int

    in_dim: int
    ada_emb_d: int
    steps_per_day: int
    tod_emb_d: int
    days_per_week: int
    dow_emb_d: int

    dt_rank: Union[int, str] = 'auto' # delta, dt
    d_state: int = 16 # i.e. N
    expand_factor: int = 2
    d_conv: int = 4 # 1d-conv kernel size

    dt_min: float = 0.001
    dt_max: float = 0.1
    dt_init: str = "random" # "random" or "constant"
    dt_scale: float = 1.0
    dt_init_floor = 1e-4

    adj: torch.Tensor = None
    use_spetral: bool = True # use SpetralCNN or GCN-based version
    eigenvectors: torch.Tensor = None
    eigenvalues: torch.Tensor = None
    norm_lap: torch.Tensor = None

    rms_norm_eps: float = 1e-5
    base_std: float = 0.02

    bias: bool = False
    conv_bias: bool = True
    inner_layernorms: bool = False # apply layernorms to internal activations

    num_heads: int = 1 # attn activator #(head) to split
    dropout: float = 0.1

    def __post_init__(self):
        self.d_inner = self.expand_factor * self.d_model

        if self.dt_rank == 'auto':
            self.dt_rank = math.ceil(self.d_model / 16)

class CambaBlock(nn.Module):
    def __init__(self, config: CambaConfig):
        super().__init__()

        self.config = config
		
        # projects block input from D to 2*ED (two branches)
        self.in_proj = nn.Linear(config.d_model, 2 * config.d_inner, bias=config.bias)

        self.conv1d = nn.Conv1d(in_channels=config.d_inner, out_channels=config.d_inner, 
                              kernel_size=config.d_conv, bias=config.conv_bias, 
                              groups=config.d_inner,
                              padding=config.d_conv - 1)
        
        # projects x to input-dependent delta, B, C
        self.x_proj = nn.Linear(config.d_inner, config.dt_rank + 2 * config.d_state, bias=False)

        # projects delta from dt_rank to d_inner
        self.dt_proj = nn.Linear(config.dt_rank, config.d_inner, bias=True)

        # dt initialization
        dt_init_std = config.dt_rank**-0.5 * config.dt_scale
        if config.dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif config.dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError
        
        # delta bias
        dt = torch.exp(
            torch.rand(config.d_inner) * (math.log(config.dt_max) - math.log(config.dt_min)) + math.log(config.dt_min)
        ).clamp(min=config.dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt)) # inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        
        # enhanced structural A
        m_hippo = torch.arange(1, config.d_state + 1, dtype=torch.float32).repeat(config.d_inner, 1)
        A = m_hippo # plus m_act will be complemented after
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True
        self.gamma = nn.Parameter(torch.zeros(1)+1e-6)

        self.D = nn.Parameter(torch.ones(config.d_inner))
        self.D._no_weight_decay = True

        # convolutional state bias
        self.s_proj = nn.Linear(config.d_state, config.d_state)
        
        # Lerp-based gated unit
        self.shift_scalar = nn.Parameter(torch.rand(1))
        self.gate = nn.Sequential(
            nn.Linear(config.d_inner, config.d_inner),
            nn.Sigmoid()
        )

        self.out_proj = nn.Linear(config.d_inner, config.d_model, bias=config.bias)

        self.selective_scan_cuda = selective_scan_fn    

    
    def forward(self, x, s, m_act):

        B, L, D = x.shape

        xz = self.in_proj(x) # (B, L, D) => (B, L, 2*ED)
        x, z = xz.chunk(2, dim=-1) # (B, L, ED), (B, L, ED)

        x = x.transpose(1, 2) # (B, ED, L)
        x = self.conv1d(x)[:, :, :L] # depthwise convolution over time, with a short filter
        x = x.transpose(1, 2) # (B, L, ED)

        x = F.silu(x)
        y = self.cssm(x, s, z, m_act)

        # Lerp-based gated unit
        gate = self.gate(self.shift_scalar * z + (1-self.shift_scalar) * y)
        y = gate * y
        output = self.out_proj(y) # (B, L, ED) => (B, L, M*D)

        return output

    def cssm(self, x, s, z, m_act):
        # x : (B, L, ED)
        # s : (B, L, N)
        # m_act : (B, L, N)

        
        A = -torch.exp(self.A_log.float())
        D = self.D.float()

        # delta, B, C
        deltaBC = self.x_proj(x) # (B, L, dt_rank+2*N)
        delta, B, C = torch.split(deltaBC, [self.config.dt_rank, self.config.d_state, self.config.d_state], dim=-1) # (B, L, dt_rank), (B, L, N), (B, L, N)
        delta = self.dt_proj.weight @ delta.transpose(1, 2) # (ED, dt_rank) @ (B, L, dt_rank) -> (B, ED, L)
        # here we just apply the matrix mul operation of delta = softplus(dt_proj(delta))
        # the rest will be applied later (fused if using cuda)

        # conv expanded S
        # S = self.s_conv(s).transpose(1, 2) # (B, L, MD) => (B, MD, L) => (B, L, N) 
        S = self.s_proj(s + B)


        # # self implementation version
        delta = delta.transpose(1, 2)
        delta = F.softplus(delta + self.dt_proj.bias)
        y = self.selective_scan(x, delta, A, S, C, D, m_act)

        return y  # (B, L, ED)   
    
    def selective_scan(self, x, delta, A, S, C, D, m_act):
        # x : (B, L, ED)
        # Δ : (B, L, ED)
        # A : (ED, N)
        # S : (B, L, N)
        # C : (B, L, N)
        # D : (ED)
        # m_act : (B, L, N)
        # y : (B, L, ED)

        ga = torch.exp(-torch.square(self.gamma))
        m_act = -torch.abs(m_act).repeat(1, self.config.num_nodes, 1)
        A = ga * m_act.unsqueeze(-2) + (1 - ga) * A  # (B, L, ED, N)
        deltaA = torch.exp(delta.unsqueeze(-1) * A) # (B, L, ED, N)
        deltaS = delta.unsqueeze(-1) * S.unsqueeze(2) # (B, L, ED, N)

        SX = deltaS * (x.unsqueeze(-1)) # (B, L, ED, N)
        
        hs = pscan(deltaA, SX)

        y = (hs @ C.unsqueeze(-1)).squeeze(3) # (B, L, ED, N) @ (B, L, N, 1) -> (B, L, ED, 1)

        y = y + D * x

        return y

class SpectralConv(nn.Module):
    def __init__(self, in_features, out_features, eigenvectors, dropout=0.1):
        super(SpectralConv, self).__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        num_nodes = eigenvectors.shape[0]  # M
        
        self.register_buffer('eigenvectors', eigenvectors)  # (M, M)
        self.bn = nn.BatchNorm1d(num_nodes)
        self.dropout = nn.Dropout(p=dropout)
        self.weight = nn.Parameter(
            torch.Tensor(in_features, out_features, num_nodes)
        )
        self.bias = nn.Parameter(torch.Tensor(out_features))
        
        self.reset_parameters()
        
    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / math.sqrt(fan_in)
        nn.init.uniform_(self.bias, -bound, bound)
    
    def forward(self, x):
        # x: (B, M, C)  C is number of in Channels
        # output: (B, M, F) F is number of out Channels
        # x = self.bn(x)
        x = self.dropout(x)
        x = torch.matmul(self.eigenvectors.t(), x)  # (B, M, C)

        weight = self.weight.permute(2, 0, 1)  # (M, C, F)
        x = torch.matmul(x.unsqueeze(-2), weight)  # (B, M, 1, F)
        
        out = torch.matmul(self.eigenvectors, x.squeeze())  # (B, M, F)
        
        out = out + self.bias.view(1, 1, -1)
        out = F.relu(out)
        return out

class GCNLayer(nn.Module):
    def __init__(self, in_features, out_features, normalized_laplacian, dropout=0.1):
        super(GCNLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        self.register_buffer('normalized_laplacian', normalized_laplacian)

        self.dropout = nn.Dropout(p=dropout)
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x):
        # x: (B, M, C)  C is number of in Channels
        # output: (B, M, F) F is number of out Channels

        x = self.dropout(x)
        out = self.normalized_laplacian @ x @ self.weight

        return out


class AttnActivator(nn.Module):
    def __init__(self, config: CambaConfig):
        super().__init__()

        self.config = config
        self.ln = nn.LayerNorm(config.d_model)
        self.attention = nn.MultiheadAttention(
            embed_dim=config.d_model,
            num_heads=config.num_heads,
            # dropout=config.dropout,
            batch_first=True,
        )

    def forward(self, x):
        # x : (BL, M, D)
        # adj : (M, M)

        # create attention mask: 0/1 matrix => True/False mask
        attention_mask = (self.config.adj == 0)
        h, attention_weights = self.attention(
            query=x,
            key=x,
            value=x,
            attn_mask=attention_mask,
            average_attn_weights=True,
            need_weights=True
        )
        x = self.ln(x + h)
        return x, attention_weights

class ResidualBlock(nn.Module):
    def __init__(self, config: CambaConfig):
        super().__init__()

        self.config = config
        self.activator = AttnActivator(config)
        self.spectral = SpectralConv(config.d_model, config.d_state, config.eigenvectors, dropout=config.dropout)
        self.gcn_p = GCNLayer(config.d_model, config.d_inner, config.norm_lap, dropout=config.dropout)
        self.gcn_n = GCNLayer(config.d_inner, config.d_state, config.norm_lap, dropout=config.dropout)
        self.cm_layers = nn.ModuleList([CambaBlock(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.d_model, config.rms_norm_eps)
        

    def forward(self, x):
        B, L, M, D = x.shape

        x = rearrange(x, 'b l m d -> (b l) m d', l=L, d=D) # (BL, M, D)
        x, attn_weight = self.activator(x) # attn_weight: (BL, M, M)

        # orignal version:
        # U, m_act, V = torch.svd_lowrank(attn_weight, q=self.config.d_state)
        # optimized version:
        m_act = torch.diagonal(attn_weight, dim1=1, dim2=2)
        m_act = m_act[:,:self.config.d_state].view(B,L,-1)    # (B, L, N)     


        if self.config.use_spetral == True:
            s = self.spectral(x) # (BL, M, N)
        else:
            s = self.gcn_p(x)
            s = F.relu(s)
            s = self.gcn_n(s) # (BL, M, N)

        s = rearrange(s, '(b l) m n -> b (l m) n', l=L, m=M) # (B, LM, N)
        x = rearrange(x, '(b l) m d -> b (l m) d', l=L, m=M) # (B, LM, D)
        for mixer in self.cm_layers:
            h = mixer(
                x, 
                s,
                m_act.detach() # o/w version: torch.zeros(self.config.d_state, device=x.device)
            )
            x = self.norm(h + x)
            # x = self.norm(x)


        return rearrange(x, 'b (l m) d -> b l m d', l=L, m=M) # (B, L, M, D)

class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()

        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        output = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return output * self.weight
        
class PerioEmb(nn.Module):
    def __init__(self, config: CambaConfig):
        super().__init__()

        self.config = config
        self.in_embedding = nn.Linear(1, config.in_dim)
        if self.config.tod_emb_d > 0:
            self.tod_embedding = nn.Embedding(config.steps_per_day, config.tod_emb_d)
        if self.config.dow_emb_d > 0:
            self.dow_embedding = nn.Embedding(config.days_per_week, config.dow_emb_d)
        if self.config.ada_emb_d > 0:
            self.adaptive_embedding = nn.init.xavier_uniform_(
                    nn.Parameter(torch.empty(config.seq_len, config.num_nodes, config.ada_emb_d))
                )
            
        
    def forward(self, x):
        tod = x[..., 1]
        dow = x[..., 2]
        x = x[..., :1]
        x = self.in_embedding(x)
        emb = [x]
        # emb = x
        if self.config.tod_emb_d > 0:
            tod_emb = self.tod_embedding(
                (tod * self.config.steps_per_day).long()
            )
            emb.append(tod_emb)
            # emb = emb + tod_emb
        if self.config.dow_emb_d > 0:
            dow_emb = self.dow_embedding(
                dow.long()
            )
            emb.append(dow_emb)
            # emb = emb + dow_emb
        emb = torch.cat(emb, dim=-1)
        
        if self.config.ada_emb_d > 0:
            ada_emb = self.adaptive_embedding.expand(
                size=(x.shape[0], *self.adaptive_embedding.shape)
            )
            # emb.append(ada_emb)
            emb = emb + ada_emb
        # emb = torch.cat(emb, dim=-1)
        return emb
        

class STCamba(nn.Module):
    def __init__(self, config: CambaConfig):
        super().__init__()

        self.config = config
        self.embedding = PerioEmb(config)
        self.mainet = ResidualBlock(config)
        self.out_proj = nn.Sequential(
            nn.Linear(config.d_model * config.seq_len, config.d_model * config.seq_len),
            nn.GELU(),
            nn.Linear(config.d_model * config.seq_len, 1 * config.seq_len)
        )

    def forward(self, x):
        '''
            x : (B, L, M, D_in=3)
            Gdata : Graph structure data
                adj : (M, M) Graph adjective Matrix (num_nodes, num_nodes)
                norm_lap : (M, M) Graph Laplacian Matrix (num_nodes, num_nodes)
                eigenvectors : (M, M) the Eigen Vectors from decomposed Gdata.L
        '''

        # assert self.config.d_model == (self.config.in_dim + \
        #                                self.config.tod_emb_d + \
        #                                self.config.dow_emb_d), \
        #                                "Dimension is NOT matched."

        self.config.adj = self.config.adj.to(x.device)
        self.config.eigenvectors = self.config.eigenvectors.to(x.device)
        self.config.eigenvalues = self.config.eigenvalues.to(x.device)
        self.config.norm_lap = self.config.norm_lap.to(x.device)

        
        x = self.embedding(x) # (B, L, M, D_in=3) => (B, L, M, D)
        x = self.mainet(x)

        x = self.out_proj(
            rearrange(x, 'b l m d -> b m (l d)')
        ) # (B, M, L)
        return x.transpose(1, 2).unsqueeze(-1) # (B, L, M, 1)
    