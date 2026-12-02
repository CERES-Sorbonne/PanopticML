import numpy as np
import torch

KMEANS_NITER = 20
KMEANS_MAX_POINTS_PER_CENTROID = 256  # same training-set cap as faiss.Kmeans


def _nearest_centroids(x, centroids, max_chunk_bytes=1 << 28):
    # chunked so the (rows x k) distance block stays bounded on large projects
    c_norm = (centroids * centroids).sum(1)
    chunk = max(1, max_chunk_bytes // (4 * len(centroids)))
    distances = torch.empty(len(x), dtype=torch.float32, device=x.device)
    labels = torch.empty(len(x), dtype=torch.int64, device=x.device)
    for i in range(0, len(x), chunk):
        rows = x[i:i + chunk]
        d = (rows * rows).sum(1, keepdim=True) - 2 * rows @ centroids.T + c_norm
        distances[i:i + chunk], labels[i:i + chunk] = d.min(1)
    return distances.clamp_min_(0), labels


def kmeans_torch(vectors, k, device, niter=KMEANS_NITER,
                  max_points_per_centroid=KMEANS_MAX_POINTS_PER_CENTROID, seed=1234):
    """Lloyd k-means on a torch device, mirroring faiss.Kmeans (sampling, empty-cluster split)."""
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.from_numpy(vectors).to(device)
    train = x
    if len(x) > k * max_points_per_centroid:
        train = x[torch.randperm(len(x), generator=gen, device=device)[:k * max_points_per_centroid]]
    centroids = train[torch.randperm(len(train), generator=gen, device=device)[:k]].clone()
    rng = np.random.default_rng(seed)
    split = torch.full((vectors.shape[1],), 1 / 1024, device=device)
    split[1::2] *= -1
    for _ in range(niter):
        _, labels = _nearest_centroids(train, centroids)
        sums = torch.zeros_like(centroids).index_add_(0, labels, train)
        counts = torch.bincount(labels, minlength=k).to(train.dtype)
        filled = counts > 0
        centroids[filled] = sums[filled] / counts[filled, None]
        empty = (~filled).nonzero().flatten().tolist()
        if empty:
            # like faiss: split a cluster picked proportionally to its size
            sizes = counts.cpu().numpy()
            for e in empty:
                j = rng.choice(k, p=sizes / sizes.sum())
                centroids[e] = centroids[j] * (1 + split)
                centroids[j] *= 1 - split
                sizes[e] = sizes[j] / 2
                sizes[j] -= sizes[e]
    distances, labels = _nearest_centroids(x, centroids)
    return distances.cpu().numpy(), labels.cpu().numpy()
