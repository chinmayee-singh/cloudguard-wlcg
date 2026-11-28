import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphSAGELayer(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.lin_self = nn.Linear(in_features, out_features)
        self.lin_neigh = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        neigh_agg = torch.matmul(adj_norm, x)
        return F.relu(self.lin_self(x) + self.lin_neigh(neigh_agg))


class WLCGFaultGNN(nn.Module):
    def __init__(self, in_features: int = 5, hidden_dim: int = 32):
        super().__init__()
        self.sage1 = GraphSAGELayer(in_features, hidden_dim)
        self.dropout = nn.Dropout(0.2)
        self.sage2 = GraphSAGELayer(hidden_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        h = self.sage1(x, adj_norm)
        h = self.dropout(h)
        h = self.sage2(h, adj_norm)
        return self.classifier(h).squeeze(-1)