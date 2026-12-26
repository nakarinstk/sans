import math

import torch
from torch import nn
from torch.nn import functional as F


def nearest(points, centers):
    distances = (points.square().sum(1, keepdim=True) + centers.square().sum(1).unsqueeze(0)
                 - 2 * points @ centers.T)
    return distances.argmin(1)


@torch.no_grad()
def kmeans(points, k, iterations, generator, batch_size=4096):
    centers = points[torch.randperm(len(points), generator=generator)[:k].to(points.device)].clone()
    for _ in range(iterations):
        sums = torch.zeros_like(centers)
        counts = torch.zeros(k, device=points.device)
        for batch in points.split(batch_size):
            ids = nearest(batch, centers)
            sums.index_add_(0, ids, batch)
            counts += torch.bincount(ids, minlength=k)
        used = counts > 0
        centers[used] = sums[used] / counts[used, None]
        n_empty = int((~used).sum())
        if n_empty:
            rows = torch.randint(len(points), (n_empty,), generator=generator)
            centers[~used] = points[rows.to(points.device)]
    return centers


class EMACodebook(nn.Module):
    def __init__(self, size, dim, decay=0.99, dead_threshold=0.5, patience=100):
        super().__init__()
        self.size, self.decay = size, decay
        self.dead_threshold, self.patience = dead_threshold, patience
        self.register_buffer("weight", torch.randn(size, dim) * 0.02)
        self.register_buffer("ema_count", torch.ones(size))
        self.register_buffer("ema_sum", self.weight.clone())
        self.register_buffer("inactive_steps", torch.zeros(size, dtype=torch.long))

    @torch.no_grad()
    def initialize(self, centers, counts, batch_size):
        self.weight.copy_(centers)
        self.ema_count.copy_((counts.float() / counts.sum() * batch_size).clamp_min(1.0))
        self.ema_sum.copy_(centers * self.ema_count[:, None])

    @torch.no_grad()
    def update(self, vectors, ids):
        counts = torch.bincount(ids, minlength=self.size).to(vectors.dtype)
        sums = torch.zeros_like(self.ema_sum).index_add_(0, ids, vectors)
        self.ema_count.mul_(self.decay).add_(counts, alpha=1 - self.decay)
        self.ema_sum.mul_(self.decay).add_(sums, alpha=1 - self.decay)
        total = self.ema_count.sum()
        smoothed = (self.ema_count + 1e-5) / (total + self.size * 1e-5) * total
        self.weight.copy_(self.ema_sum / smoothed[:, None].clamp_min(1e-8))

        self.inactive_steps.add_(1)
        self.inactive_steps[counts > 0] = 0
        dead = (self.ema_count < self.dead_threshold) & (self.inactive_steps >= self.patience)
        n_dead = int(dead.sum())
        if n_dead:
            fresh = vectors[torch.randint(len(vectors), (n_dead,), device=vectors.device)].clone()
            noise = 0.01 * vectors.square().mean().sqrt().clamp_min(1e-4)
            fresh += torch.randn_like(fresh) * noise
            count = max(1.0, 2 * self.dead_threshold)
            self.weight[dead] = fresh
            self.ema_count[dead] = count
            self.ema_sum[dead] = fresh * count
            self.inactive_steps[dead] = 0

    def forward(self, vectors):
        ids = nearest(vectors.detach(), self.weight)
        quantized = self.weight[ids]
        if self.training:
            self.update(vectors.detach(), ids)
        return quantized, ids


def mlp(sizes):
    layers = []
    for source, target in zip(sizes, sizes[1:]):
        layers += [nn.Linear(source, target), nn.ReLU()]
    return nn.Sequential(*layers[:-1])


class RQVAE(nn.Module):
    def __init__(self, input_dim, codebook_sizes, latent_dim=128, hidden_dims=(512, 256), commitment=0.25):
        super().__init__()
        self.input_scale = math.sqrt(input_dim)
        self.latent_scale = math.sqrt(latent_dim)
        self.commitment = commitment
        self.encoder = mlp([input_dim, *hidden_dims, latent_dim])
        self.decoder = mlp([latent_dim, *reversed(hidden_dims), input_dim])
        self.codebooks = nn.ModuleList(EMACodebook(size, latent_dim) for size in codebook_sizes)

    def latent(self, x):
        return F.normalize(self.encoder(x * self.input_scale), dim=-1, eps=1e-6) * self.latent_scale

    def forward(self, x, quantize=True):
        z = self.latent(x)
        commitment_loss = z.new_zeros(())
        if quantize:
            residual, total, losses = z, torch.zeros_like(z), []
            for codebook in self.codebooks:
                quantized, _ = codebook(residual)
                losses.append(F.mse_loss(residual, quantized))
                total = total + quantized
                residual = residual - quantized
            z = z + (total - z).detach()
            commitment_loss = self.commitment * torch.stack(losses).mean()
        return F.mse_loss(self.decoder(z), x * self.input_scale), commitment_loss

    @torch.no_grad()
    def initialize_codebooks(self, x, iterations, seed, batch_size):
        generator = torch.Generator().manual_seed(seed)
        residual = torch.cat([self.latent(batch) for batch in x.split(batch_size)])
        for codebook in self.codebooks:
            centers = kmeans(residual, codebook.size, iterations, generator)
            ids = nearest(residual, centers)
            codebook.initialize(centers, torch.bincount(ids, minlength=codebook.size), batch_size)
            residual = residual - centers[ids]

    @torch.no_grad()
    def encode(self, x):
        residual, codes = self.latent(x), []
        for codebook in self.codebooks:
            ids = nearest(residual, codebook.weight)
            residual = residual - codebook.weight[ids]
            codes.append(ids)
        return torch.stack(codes, dim=1)
