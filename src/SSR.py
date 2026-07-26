# =========================================================================
# Copyright (C) 2026. UniRank Authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =========================================================================

import torch
from torch import nn
import torch.nn.functional as F

from fuxictr.pytorch.layers import FeatureEmbedding
from fuxictr.pytorch.models import BaseModel


class SSR(BaseModel):
    """SSR-D: Explicit Sparsity for Scalable Recommendation.

    This single-task FuxiCTR variant applies multi-view sparse filtering to
    the flattened field embeddings and predicts one binary CTR label.
    """

    def __init__(self,
                 feature_map,
                 model_id="SSR",
                 gpu=-1,
                 learning_rate=1e-3,
                 embedding_dim=16,
                 num_layers=3,
                 num_iters=5,
                 init_alpha=0.1,
                 token_dim=256,
                 num_ns_token=4,
                 net_dropout=0,
                 embedding_regularizer=None,
                 net_regularizer=None,
                 **kwargs):
        super(SSR, self).__init__(feature_map,
                                  model_id=model_id,
                                  gpu=gpu,
                                  embedding_regularizer=embedding_regularizer,
                                  net_regularizer=net_regularizer,
                                  **kwargs)
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1.")
        if num_iters < 0:
            raise ValueError("num_iters must be non-negative.")
        if token_dim < 1 or num_ns_token < 1:
            raise ValueError("token_dim and num_ns_token must be positive.")

        self.embedding_layer = FeatureEmbedding(feature_map, embedding_dim)
        input_dim = feature_map.sum_emb_out_dim()
        self.ssr_backbone = SSRBackbone(input_dim=input_dim,
                                        num_ns_token=num_ns_token,
                                        token_dim=token_dim,
                                        num_layers=num_layers,
                                        num_iters=num_iters,
                                        init_alpha=init_alpha,
                                        net_dropout=net_dropout)
        self.fc = nn.Linear(token_dim, 1)
        self.reset_parameters()
        self.model_to_device()
        self.compile(kwargs["loss"], learning_rate)

    def forward(self, inputs):
        X = self.get_inputs(inputs)
        feature_emb = self.embedding_layer(X, flatten_emb=True)
        sparse_representation = self.ssr_backbone(feature_emb)
        logit = self.fc(sparse_representation)
        return {"y_pred": self.output_activation(logit)}


class SSRBackbone(nn.Module):
    """Stacked SSR blocks with concatenation followed by final mean pooling."""

    def __init__(self,
                 input_dim,
                 num_ns_token,
                 token_dim,
                 num_layers=3,
                 num_iters=5,
                 init_alpha=0.1,
                 net_dropout=0.0):
        super(SSRBackbone, self).__init__()
        self.blocks = nn.ModuleList()
        for layer_idx in range(num_layers):
            self.blocks.append(SSRBlock(
                input_dim=input_dim if layer_idx == 0 else num_ns_token * token_dim,
                num_ns_token=num_ns_token,
                token_dim=token_dim,
                num_iters=num_iters,
                init_alpha=init_alpha,
                is_last=layer_idx == num_layers - 1,
                net_dropout=net_dropout,
            ))

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class SSRBlock(nn.Module):
    """Multi-view projection, iterative sparse filtering, and dense fusion."""

    def __init__(self,
                 input_dim,
                 num_ns_token,
                 token_dim,
                 num_iters=5,
                 init_alpha=0.1,
                 is_last=False,
                 net_dropout=0.0):
        super(SSRBlock, self).__init__()
        self.num_ns_token = num_ns_token
        self.is_last = is_last
        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, token_dim),
                nn.LayerNorm(token_dim),
                nn.SiLU(),
            )
            for _ in range(num_ns_token)
        ])
        self.filters = nn.ModuleList([
            IterativeCompetitiveSparse(token_dim,
                                       num_iters=num_iters,
                                       init_alpha=init_alpha)
            for _ in range(num_ns_token)
        ])
        self.fusions = nn.ModuleList([
            nn.Linear(token_dim, token_dim)
            for _ in range(num_ns_token)
        ])
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(net_dropout) if net_dropout > 0 else nn.Identity()
        self.output_norm = nn.LayerNorm(token_dim)

    def forward(self, x):
        view_outputs = []
        for projection, sparse_filter, fusion in zip(
                self.projections, self.filters, self.fusions):
            projected = projection(x)
            filtered = sparse_filter(projected)
            output = self.dropout(self.activation(fusion(filtered)))
            view_outputs.append(self.output_norm(output))

        if self.is_last:
            return torch.stack(view_outputs, dim=1).mean(dim=1)
        return torch.cat(view_outputs, dim=-1)


class IterativeCompetitiveSparse(nn.Module):
    """Iterative Competitive Sparse (ICS) operator used by SSR-D."""

    def __init__(self, dim, num_iters=5, init_alpha=0.1):
        super(IterativeCompetitiveSparse, self).__init__()
        self.num_iters = num_iters
        self.alpha = nn.Parameter(torch.full((num_iters,), float(init_alpha)))
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, z):
        x = F.relu(z)
        for iteration in range(self.num_iters):
            mean_activation = x.mean(dim=-1, keepdim=True)
            x = F.relu(x - self.alpha[iteration] * mean_activation)
        return self.gamma * x
