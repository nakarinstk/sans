import torch
from torch import nn


class MF(nn.Module):
    def __init__(self, n_users, n_items, dim):
        super().__init__()
        self.sizes = [n_users, n_items]
        self.embedding = nn.Embedding(n_users + n_items, dim)
        nn.init.normal_(self.embedding.weight, std=0.1)

    def forward(self, graph=None):
        return self.embedding.weight.split(self.sizes)


class LightGCN(MF):
    def __init__(self, n_users, n_items, dim, n_layers):
        super().__init__(n_users, n_items, dim)
        self.n_layers = n_layers

    def forward(self, graph):
        x = total = self.embedding.weight
        for _ in range(self.n_layers):
            x = torch.sparse.mm(graph, x)
            total = total + x
        return (total / (self.n_layers + 1)).split(self.sizes)


def build_model(name, n_users, n_items, dim, n_layers):
    if name == "mf":
        return MF(n_users, n_items, dim)
    return LightGCN(n_users, n_items, dim, n_layers)


def build_graph(train, n_users, n_items):
    users = torch.as_tensor(train["user"].to_numpy())
    items = torch.as_tensor(train["item"].to_numpy()) + n_users
    n_nodes = n_users + n_items
    edges = torch.stack([torch.cat([users, items]), torch.cat([items, users])])
    degree = torch.bincount(edges[0], minlength=n_nodes).float()
    weights = (degree[edges[0]] * degree[edges[1]]).rsqrt()
    return torch.sparse_coo_tensor(edges, weights, (n_nodes, n_nodes)).coalesce()
