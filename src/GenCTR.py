import torch
from torch import nn
from fuxictr.pytorch.models import BaseModel
from fuxictr.pytorch.layers import FeatureEmbedding, MLP_Block


class GenCTR(BaseModel):
    def __init__(self,
                 feature_map,
                 model_id="GenCTR",
                 gpu=-1,
                 learning_rate=1e-3,
                 embedding_dim=16,
                 hidden_units=[400],
                 num_cross_layers=3,
                 net_dropout=0,
                 embedding_regularizer=None,
                 net_regularizer=None,
                 **kwargs):
        super(GenCTR, self).__init__(feature_map,
                                         model_id=model_id,
                                         gpu=gpu,
                                         embedding_regularizer=embedding_regularizer,
                                         net_regularizer=net_regularizer,
                                         **kwargs)
        self.embedding_layer = FeatureEmbedding(feature_map, embedding_dim)
        input_dim = feature_map.sum_emb_out_dim()
        self.CNv2 = GenCrossNetV2(input_dim=input_dim,
                               num_layers=num_cross_layers)
        self.MLP = MLP_Block(input_dim=input_dim,
                             hidden_units=hidden_units,
                             hidden_activations='ReLU',
                             dropout_rates=net_dropout)
        self.fc = nn.Linear(input_dim + hidden_units[-1], 1)
        self.reset_parameters()
        self.model_to_device()
        self.compile(kwargs["loss"], learning_rate)

    def forward(self, inputs):
        X = self.get_inputs(inputs)
        feature_emb = self.embedding_layer(X, flatten_emb=True)
        CN_out = self.CNv2(feature_emb)
        DNN_out = self.MLP(feature_emb)
        y_pred = self.fc(torch.cat((CN_out, DNN_out), -1))
        y_pred = self.output_activation(y_pred)
        return_dict = {"y_pred": y_pred}
        return return_dict

class GenCrossNetV2(nn.Module):
    def __init__(self, input_dim, num_layers):
        super(GenCrossNetV2, self).__init__()
        self.num_layers = num_layers
        self.cross_layers = nn.ModuleList(nn.Linear(input_dim, input_dim)
                                          for _ in range(self.num_layers))
        self.gen_layers = nn.ModuleList(nn.Sequential(nn.Linear(input_dim, input_dim),
                                                      nn.ReLU(),
                                                      nn.Linear(input_dim, input_dim))
                                          for _ in range(self.num_layers))


    def forward(self, X_i):
        X_0 = X_i
        for i in range(self.num_layers):
            X_gen = self.gen_layers[i](X_0)
            X_i = X_i + X_gen * self.cross_layers[i](X_i)
        return X_i
