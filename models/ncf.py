"""NCF: kết hợp GMF + MLP."""

import torch
import torch.nn as nn


class NCFModel(nn.Module):
    def __init__(
        self,
        num_users: int,
        num_items: int,
        gmf_dim: int = 32,
        mlp_dims=(64, 32, 16),
        dropout: float = 0.0,
    ):
        super().__init__()
        # GMF
        self.gmf_user_emb = nn.Embedding(num_users, gmf_dim)
        self.gmf_item_emb = nn.Embedding(num_items, gmf_dim)

        # MLP
        self.mlp_emb_dim = mlp_dims[0] // 2
        self.mlp_user_emb = nn.Embedding(num_users, self.mlp_emb_dim)
        self.mlp_item_emb = nn.Embedding(num_items, self.mlp_emb_dim)

        layers, in_dim = [], mlp_dims[0]
        for out_dim in mlp_dims[1:]:
            layers += [nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = out_dim
        self.mlp = nn.Sequential(*layers)

        self.final = nn.Linear(gmf_dim + mlp_dims[-1], 1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def load_pretrained(self, gmf_model, mlp_model, alpha=0.5):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1.")
        if (
            self.gmf_user_emb.weight.shape != gmf_model.user_emb.weight.shape
            or self.gmf_item_emb.weight.shape != gmf_model.item_emb.weight.shape
            or self.mlp_user_emb.weight.shape != mlp_model.user_emb.weight.shape
            or self.mlp_item_emb.weight.shape != mlp_model.item_emb.weight.shape
            or self.gmf_user_emb.embedding_dim != gmf_model.output.in_features
            or self.final.in_features - self.gmf_user_emb.embedding_dim
            != mlp_model.output.in_features
            or self.mlp.state_dict().keys() != mlp_model.mlp.state_dict().keys()
            or any(
                self.mlp.state_dict()[key].shape
                != mlp_model.mlp.state_dict()[key].shape
                for key in self.mlp.state_dict()
            )
        ):
            raise ValueError("Pretrained model dimensions do not match NeuMF.")

        with torch.no_grad():
            self.gmf_user_emb.weight.copy_(gmf_model.user_emb.weight)
            self.gmf_item_emb.weight.copy_(gmf_model.item_emb.weight)
            self.mlp_user_emb.weight.copy_(mlp_model.user_emb.weight)
            self.mlp_item_emb.weight.copy_(mlp_model.item_emb.weight)
            self.mlp.load_state_dict(mlp_model.mlp.state_dict())
            self.final.weight.copy_(
                torch.cat(
                    (
                        alpha * gmf_model.output.weight,
                        (1.0 - alpha) * mlp_model.output.weight,
                    ),
                    dim=1,
                )
            )
            self.final.bias.copy_(
                alpha * gmf_model.output.bias
                + (1.0 - alpha) * mlp_model.output.bias
            )

    def forward(self, user, item):
        gmf_out = self.gmf_user_emb(user) * self.gmf_item_emb(item)
        mlp_in = torch.cat([self.mlp_user_emb(user), self.mlp_item_emb(item)], dim=-1)
        mlp_out = self.mlp(mlp_in)
        out = self.final(torch.cat([gmf_out, mlp_out], dim=-1)).squeeze(-1)
        return out


class GMFModel(nn.Module):
    def __init__(self, num_users, num_items, gmf_dim):
        super().__init__()
        self.user_emb = nn.Embedding(num_users, gmf_dim)
        self.item_emb = nn.Embedding(num_items, gmf_dim)
        self.output = nn.Linear(gmf_dim, 1)
        NCFModel._init_weights(self)

    def forward(self, user, item):
        return self.output(self.user_emb(user) * self.item_emb(item)).squeeze(-1)


class MLPModel(nn.Module):
    def __init__(self, num_users, num_items, mlp_dims, dropout=0.0):
        super().__init__()
        self.emb_dim = mlp_dims[0] // 2
        self.user_emb = nn.Embedding(num_users, self.emb_dim)
        self.item_emb = nn.Embedding(num_items, self.emb_dim)
        layers, in_dim = [], mlp_dims[0]
        for out_dim in mlp_dims[1:]:
            layers += [nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = out_dim
        self.mlp = nn.Sequential(*layers)
        self.output = nn.Linear(mlp_dims[-1], 1)
        NCFModel._init_weights(self)

    def forward(self, user, item):
        mlp_in = torch.cat([self.user_emb(user), self.item_emb(item)], dim=-1)
        return self.output(self.mlp(mlp_in)).squeeze(-1)
