import torch
from torch import nn
import torch.nn.functional as F
from fuxictr.pytorch.models import BaseModel
from fuxictr.pytorch.layers import FeatureEmbedding
from einops import einsum

class TQD(BaseModel):
    def __init__(self,
                 feature_map,
                 model_id="TQD",
                 gpu=-1,
                 learning_rate=1e-3,
                 num_tokens=16,
                 num_layers=3,
                 num_rows=4,
                 num_fusions=2,
                 norm_type=None,
                 embedding_regularizer=None,
                 net_regularizer=None,
                 **kwargs):
        super(TQD, self).__init__(feature_map,
                                  model_id=model_id,
                                  gpu=gpu,
                                  embedding_regularizer=embedding_regularizer,
                                  net_regularizer=net_regularizer,
                                  **kwargs)
        # H: number of feature fields
        token_dim = feature_map.get_num_fields()
        # Tokenizer produces [B, T, H], where T=num_tokens, H=#fields
        self.token_layer = Tokenizer(feature_map, num_tokens, norm_type)
        self.TQD = QuadraticNeuralNetworks(token_dim=token_dim,
                                        num_tokens=num_tokens,
                                        num_layers=num_layers,
                                        num_rows=num_rows,
                                        norm_type=norm_type,
                                        num_fusions=num_fusions)
        self.fc = nn.Linear(self.TQD.final_H, 1)
        self.reset_parameters()
        self.model_to_device()
        self.compile(kwargs["loss"], learning_rate)

    def forward(self, inputs):
        X = self.get_inputs(inputs)
        token_emb = self.token_layer(X)  # [B, T, H]
        token_emb = self.TQD(token_emb)
        y_pred = self.fc(token_emb.mean(dim=1))
        return_dict = {"y_pred": self.output_activation(y_pred)}
        return return_dict

    def add_loss(self, inputs):
        return_dict = self.forward(inputs)
        y_true = self.get_labels(inputs)
        loss = self.loss_fn(return_dict["y_pred"], y_true, reduction='mean')
        return loss

class Tokenizer(nn.Module):
    def __init__(self, feature_map, num_token, norm_type=None):
        super(Tokenizer, self).__init__()
        # FeatureEmbedding(feature_map, embedding_dim)
        self.embedding_layer = FeatureEmbedding(feature_map, num_token)
        token_dim = feature_map.get_num_fields()
        self.norm = init_norm(token_dim, norm_type)

    def forward(self, X):  # F: feature field == H : token dim; D: embedding dim == T: token num
        feature_emb = self.embedding_layer(X)  # [B, F, D] = [B, H, T]
        token_emb = feature_emb.transpose(-1, -2).contiguous()  # [B, T, H]
        token_emb = self.norm(token_emb)
        return token_emb


class QuadraticNeuralNetworks(nn.Module):
    def __init__(self,
                 token_dim,
                 num_tokens,
                 num_layers,
                 num_rows=4,
                 norm_type=None,
                 num_fusions=2):
        super().__init__()
        assert isinstance(num_fusions, int) and num_fusions >= 1
        self.num_fusions = num_fusions
        self.splits = []                
        self.interaction_layers = nn.ModuleList()
        cur_T, cur_H = num_tokens, token_dim
        for _ in range(num_layers):
            do_split = (self.num_fusions > 1) and (cur_T % self.num_fusions == 0)
            next_T = cur_T // self.num_fusions if do_split else cur_T
            next_H = cur_H * self.num_fusions if do_split else cur_H

            self.splits.append(do_split)
            self.interaction_layers.append(
                KhatriRaoProduct(
                    token_dim=next_H,
                    num_tokens=next_T,
                    num_rows=num_rows,
                    norm_type=norm_type
                )
            )
            cur_T, cur_H = next_T, next_H
        self.final_H = cur_H

    def forward(self, x):  # x: [B, T, H]
        for do_split, layer in zip(self.splits, self.interaction_layers):
            if do_split:
                x = torch.cat(x.chunk(self.num_fusions, dim=1), dim=-1)  # [B, T/f, fH]
            x = layer(x)
        return x


class KhatriRaoProduct(nn.Module):
    def __init__(self,
                 token_dim: int,
                 num_tokens: int,
                 num_rows: int = 4,
                 norm_type: str = None):
        super(KhatriRaoProduct, self).__init__()
        self.token_dim = token_dim  
        self.num_tokens = num_tokens  
        self.num_rows = num_rows 
        self.W = nn.Parameter(torch.empty(self.num_tokens, self.num_rows, self.token_dim, self.token_dim))
        self.W_router = nn.Parameter(torch.empty(self.num_tokens, self.num_rows, self.token_dim))
        self.norm = init_norm(token_dim, norm_type=norm_type)
        self.sigmoid = nn.Sigmoid()
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W)
        nn.init.xavier_uniform_(self.W_router)

    def _router_forward(self, x):
        router_gates = 2 * self.sigmoid(torch.einsum("BTH,TEH->BTE", x, self.W_router))
        return router_gates

    def _fi_encoder(self, x: torch.Tensor):  # x: [B, T_i, H_i]
        router_gates = self._router_forward(x)
        W_x = torch.einsum("BTH,TEHK->BTEK", x, self.W)
        W_x = torch.einsum("BTE,BTEK->BTK", router_gates, W_x)
        x_prime = W_x * x
        return self.norm(x_prime) + x

    def forward(self, x):
        return self._fi_encoder(x)


def init_norm(input_dim, norm_type=None):
    if norm_type == 'layer':
        norm = nn.LayerNorm(input_dim)
    elif norm_type == 'rms':
        norm = RMSNorm(input_dim)
    elif norm_type == 'batch':
        norm = nn.BatchNorm1d(input_dim)
    elif norm_type == 'none':
        norm = nn.Identity()
    else:
        raise ValueError(f"Unsupported norm_type: {norm_type}")
    return norm

class RMSNorm(nn.Module):
    def __init__(self, d, p=-1., eps=1e-8, bias=True):
        super(RMSNorm, self).__init__()
        self.eps = eps
        self.d = d
        self.p = p
        self.bias = bias
        self.scale = nn.Parameter(torch.ones(d))
        self.register_parameter("scale", self.scale)
        if self.bias:
            self.offset = nn.Parameter(torch.zeros(d))
            self.register_parameter("offset", self.offset)

    def forward(self, x):
        if self.p < 0. or self.p > 1.:
            norm_x = x.norm(2, dim=-1, keepdim=True)
            d_x = self.d
        else:
            partial_size = int(self.d * self.p)
            partial_x, _ = torch.split(x, [partial_size, self.d - partial_size], dim=-1)

            norm_x = partial_x.norm(2, dim=-1, keepdim=True)
            d_x = partial_size
        rms_x = norm_x * d_x ** (-1. / 2)
        x_normed = x / (rms_x + self.eps)
        if self.bias:
            return self.scale * x_normed + self.offset

        return self.scale * x_normed

