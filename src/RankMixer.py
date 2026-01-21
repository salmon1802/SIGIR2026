import torch
from torch import nn
import torch.nn.functional as F
from fuxictr.pytorch.models import BaseModel
from fuxictr.pytorch.layers import FeatureEmbedding


class RankMixer(BaseModel):
    def __init__(self,
                 feature_map,
                 model_id="RankMixer",
                 gpu=-1,
                 learning_rate=1e-3,
                 embedding_dim=16,
                 num_layers=3,
                 expansion_factor=3,
                 net_dropout=0,
                 num_experts=4,
                 embedding_regularizer=None,
                 net_regularizer=None,
                 **kwargs):
        super(RankMixer, self).__init__(feature_map,
                                        model_id=model_id,
                                        gpu=gpu,
                                        embedding_regularizer=embedding_regularizer,
                                        net_regularizer=net_regularizer,
                                        **kwargs)
        self.num_tokens = feature_map.get_num_fields()
        input_dim = self.num_tokens * embedding_dim
        self.embedding_layer = FeatureEmbedding(feature_map, input_dim)
        self.rank_mixer = RankMixerBlock(input_dim=input_dim,
                                         num_tokens=self.num_tokens,
                                         num_layers=num_layers,
                                         expand=expansion_factor,
                                         num_experts=num_experts,
                                         net_dropout=net_dropout)
        self.fc = nn.Linear(input_dim, 1)
        self.reset_parameters()
        self.model_to_device()
        self.compile(kwargs["loss"], learning_rate)

    def forward(self, inputs):
        X = self.get_inputs(inputs)                 
        feature_emb = self.embedding_layer(X)
        feature_emb = torch.chunk(feature_emb, dim=-1, chunks=self.num_tokens)
        feature_emb = torch.stack(feature_emb, dim=1).flatten(start_dim=2) # [B,T,D]
        x = self.rank_mixer(feature_emb)       # [B,T,D], scalar
        logit = self.fc(x.mean(dim=1))                   # [B,1]
        y = self.output_activation(logit)
        return {"y_pred": y}

class MultiHeadTokenMixing(nn.Module):
    def __init__(self, input_dim, num_tokens):
        super(MultiHeadTokenMixing, self).__init__()
        self.T = num_tokens
        self.D = input_dim
        self.num_heads = self.T  # H = T
        self.head_dim = self.D // self.num_heads
        self.layer_norm = nn.LayerNorm(self.D)

    def forward(self, x):  # x: [B, T, D]
        B, T, D = x.shape
        heads = torch.tensor_split(x, self.num_heads, dim=-1)  # list(H) of [B, T, Dh]
        mixed = torch.stack(heads, dim=1)                      # [B, H, T, Dh]
        mixed = mixed.flatten(start_dim=2)                     # [B, H, T*Dh]，当 H=T, T*Dh=D -> [B,T,D]
        out = self.layer_norm(mixed + x)                       # [B, T, D]
        return out


class RankMixerBlock(nn.Module):
    def __init__(self,
                 input_dim,
                 num_tokens,
                 num_layers,
                 expand=2,
                 num_experts=4,
                 net_dropout=0.0):
        super(RankMixerBlock, self).__init__()
        self.num_layers = num_layers
        self.mixer_layers = nn.ModuleList([
            MultiHeadTokenMixing(input_dim=input_dim, num_tokens=num_tokens)
            for _ in range(num_layers)
        ])
        self.smoe_layers = nn.ModuleList([
            SparseMoELayer(input_dim=input_dim,
                           num_tokens=num_tokens,
                           expand=expand,
                           num_experts=num_experts,
                           net_dropout=net_dropout)
            for _ in range(num_layers)
        ])

    def forward(self, x: torch.Tensor):
        for i in range(self.num_layers):
            x = self.mixer_layers[i](x)
            x = self.smoe_layers[i](x)
        return x

class SparseMoELayer(nn.Module):
    def __init__(self,
                 input_dim,
                 num_tokens,
                 expand=2,
                 num_experts=4,
                 net_dropout=0.0):
        super(SparseMoELayer, self).__init__()
        self.input_dim = input_dim          # D
        self.num_tokens = num_tokens        # T
        self.hidden_dim = expand * input_dim  # kD
        self.num_experts = num_experts      # E

        self.dropout = nn.Dropout(net_dropout) if net_dropout and net_dropout > 0 else nn.Identity()
        self.layer_norm = nn.LayerNorm(input_dim)

        self.W1 = nn.Parameter(torch.empty(self.num_tokens, self.num_experts, self.input_dim, self.hidden_dim))
        self.b1 = nn.Parameter(torch.zeros(self.num_tokens, self.num_experts, self.hidden_dim))
        self.W2 = nn.Parameter(torch.empty(self.num_tokens, self.num_experts, self.hidden_dim, self.input_dim))
        self.b2 = nn.Parameter(torch.zeros(self.num_tokens, self.num_experts, self.input_dim))

        self.hidden_act = nn.GELU()

        self.router = nn.Parameter(torch.empty(self.num_tokens, self.num_experts, self.input_dim))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W1)
        nn.init.xavier_uniform_(self.W2)
        nn.init.zeros_(self.b1)
        nn.init.zeros_(self.b2)
        nn.init.xavier_uniform_(self.router)

    def _ffn_all_experts(self, x: torch.Tensor):
        """
        x: [B, T, D] -> expert_out: [B, T, E, D]
        """
        h = torch.einsum("btd,tedk->btek", x, self.W1) + self.b1  # [B, T, E, kD]
        h = self.hidden_act(h)
        h = self.dropout(h)
        expert_out = torch.einsum("btek,tekd->bted", h, self.W2) + self.b2  # [B, T, E, D]
        return expert_out

    def forward(self, x: torch.Tensor):
        B, T, D = x.shape
        assert T == self.num_tokens and D == self.input_dim, "SparseMoELayer input shape mismatch."

        expert_out = self._ffn_all_experts(x)                         # [B,T,E,D]
        gates = F.relu(torch.einsum("btd,ted->bte", x, self.router))  # [B,T,E]
        mixed = torch.sum(gates.unsqueeze(-1) * expert_out, dim=2)    # [B,T,D]
        out = self.layer_norm(mixed + x)                              # [B,T,D]
        return out


class PerTokenFeedForward(nn.Module):
    def __init__(self,
                 input_dim,
                 num_tokens,
                 expand=2,
                 net_dropout=0.1):
        super(PerTokenFeedForward, self).__init__()
        self.input_dim = input_dim
        self.num_tokens = num_tokens
        self.hidden_dim = expand * input_dim
        self.W1 = nn.Parameter(torch.empty(self.num_tokens, self.input_dim, self.hidden_dim))
        self.b1 = nn.Parameter(torch.zeros(self.num_tokens, self.hidden_dim))
        self.W2 = nn.Parameter(torch.empty(self.num_tokens, self.hidden_dim, self.input_dim))
        self.b2 = nn.Parameter(torch.zeros(self.num_tokens, self.input_dim))
        self.act = nn.GELU()
        self.dropout = nn.Dropout(net_dropout) if net_dropout and net_dropout > 0 else nn.Identity()
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W1)
        nn.init.xavier_uniform_(self.W2)
        nn.init.zeros_(self.b1)
        nn.init.zeros_(self.b2)

    def forward(self, x: torch.Tensor):  # x: [B, T, D]
        h = torch.einsum("btd,tdk->btk", x, self.W1) + self.b1
        h = self.act(h)
        h = self.dropout(h)
        y = torch.einsum("btk,tkd->btd", h, self.W2) + self.b2 + x
        return y
