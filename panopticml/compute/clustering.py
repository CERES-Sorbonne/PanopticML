import logging
import warnings

import faiss
import numpy as np
import torch

from panoptic.core.databases.media.models import Vector
from panoptic.models.action_models import ScoreList, Score, Group
from ..utils import similarity_matrix
from .kmeans_torch import kmeans_torch


def make_clusters(vectors: list[Vector], method="kmeans", **kwargs) -> (list[list[str]], list[int]):
    """method: "kmeans" (kwargs of _make_clusters_faiss) or "density" (kwargs of _make_density_clusters)."""
    data, sha1 = zip(*[(i.data, i.sha1) for i in vectors])
    sha1 = np.asarray(sha1)
    # single contiguous float32 copy (faiss-ready) instead of tuple -> asarray later
    vecs = np.ascontiguousarray(data, dtype=np.float32)

    make = _make_density_clusters if method == "density" else _make_clusters_faiss
    clusters, distances = make(vecs, **kwargs)
    clusters = clusters.astype(np.int64, copy=False)

    # Bucket points by cluster label in a single O(N log N) pass instead of one
    # O(N) boolean mask per cluster (the old loop was O(N * K), which blows up on
    # the HDBSCAN path where K can be in the thousands for large datasets).
    order = np.argsort(clusters, kind="stable")
    sorted_labels = clusters[order]
    sorted_sha1 = sha1[order]
    sorted_dist = distances[order]

    starts = np.concatenate(([0], np.flatnonzero(np.diff(sorted_labels)) + 1))
    ends = np.concatenate((starts[1:], [sorted_labels.size]))

    # per-cluster mean distance, vectorized
    means = np.add.reduceat(sorted_dist, starts) / (ends - starts)

    # sort clusters by mean distance, keeping clusters and distances aligned
    by_distance = np.argsort(means, kind="stable")
    sorted_clusters = [list(sorted_sha1[starts[i]:ends[i]]) for i in by_distance]
    sorted_distances_scaled = (means[by_distance] * 100).tolist()
    return sorted_clusters, sorted_distances_scaled


def _reduce_for_density(vectors, n_components=8, n_neighbors=15) -> np.ndarray:
    # density estimates are meaningless on raw high-dim embeddings: compare in cosine
    # space and project with UMAP (min_dist=0 keeps clusters compact) before HDBSCAN
    reduced = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    if len(reduced) <= 4 * n_neighbors or reduced.shape[1] <= n_components:
        return reduced
    import umap  # imported lazily: ~2.4s of pynndescent/numba JIT setup
    knn = (None, None, None)
    if torch.cuda.is_available():
        # exact GPU kNN skips pynndescent (and its seconds of JIT on first use)
        try:
            knn = knn_cosine_torch(reduced, n_neighbors, "cuda")
        except Exception as e:
            logging.getLogger(__name__).warning(
                "torch GPU kNN failed (%s: %s), falling back to pynndescent", type(e).__name__, e)
        finally:
            torch.cuda.empty_cache()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"precomputed_knn\[2\]")
        return umap.UMAP(n_components=n_components, n_neighbors=n_neighbors, min_dist=0.0,
                         metric="cosine", precomputed_knn=knn).fit_transform(reduced)


def knn_cosine_torch(x: np.ndarray, k: int, device, max_chunk_bytes=1 << 29):
    """Exact k nearest neighbours of unit vectors (self included), as cosine distances."""
    t = torch.from_numpy(x).to(device)
    # chunked so the (rows x n) similarity block stays bounded on large projects
    chunk = max(1, max_chunk_bytes // (4 * len(t)))
    indices = np.empty((len(t), k), dtype=np.int64)
    distances = np.empty((len(t), k), dtype=np.float32)
    for i in range(0, len(t), chunk):
        sims, idx = (t[i:i + chunk] @ t.T).topk(k, dim=1)
        indices[i:i + chunk] = idx.cpu().numpy()
        distances[i:i + chunk] = (1 - sims).clamp_min_(0).cpu().numpy()
    return indices, distances


def warmup_density() -> None:
    """Run the HDBSCAN path once on random data so its numba JIT is paid off the request path."""
    # from 4096 points UMAP's own kNN goes through pynndescent, which has its own JIT
    n = 500 if torch.cuda.is_available() else 4200
    vectors = np.random.default_rng(0).standard_normal((n, 32)).astype(np.float32)
    _make_density_clusters(vectors)


def _make_density_clusters(vectors, min_cluster_size=0, max_cluster_percent=50.0,
                           min_samples=10, assign_noise=True, reduced=None, on_reduced=None) -> (np.ndarray, np.ndarray):
    """HDBSCAN on a UMAP reduction of the vectors: reduced (a cached _reduce_for_density result),
    or a new one, handed to on_reduced so it can be cached.

    max_cluster_percent caps cluster sizes: without it the excess-of-mass selection often keeps
    one cluster holding most images (94% on a 100k paintings corpus, 86% on a 1.2k one).
    Lower caps also split well-separated large groups, hence 50%.
    """
    # imported lazily: fast_hdbscan compiles its numba code on import (~13s, not cached on disk)
    from fast_hdbscan import HDBSCAN
    vectors = np.asarray(vectors)
    n = len(vectors)
    if min_cluster_size <= 0:
        min_cluster_size = max(5, n // 1000)
    if n <= min_cluster_size:
        return np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.float32)
    max_cluster_size = np.inf
    if 0 < max_cluster_percent < 100:
        max_cluster_size = max(int(n * max_cluster_percent / 100), min_cluster_size + 1)
    if reduced is None:
        reduced = _reduce_for_density(vectors)
        if on_reduced is not None:
            on_reduced(reduced)
    clusterer = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=max(1, min(min_samples, n - 1)),
                        max_cluster_size=max_cluster_size)
    indices = clusterer.fit_predict(reduced)
    probabilities = clusterer.probabilities_
    if assign_noise:
        indices = _assign_noise(reduced, indices)
    distances = np.zeros(n, dtype=np.float32)
    # compute distances just like the one returned by kmeans to have consistent metrics
    for cluster_id in np.unique(indices):
        if cluster_id == -1:
            distances[indices == -1] = 100.0
            continue
        cluster_mask = (indices == cluster_id)
        cluster_vectors = vectors[cluster_mask]
        center_vector = cluster_vectors[np.argmax(probabilities[cluster_mask])].reshape(1, -1)
        distances[cluster_mask] = faiss.pairwise_distances(center_vector, cluster_vectors)[0]
    return indices, distances


def _assign_noise(points, labels) -> np.ndarray:
    """Give each noise point (-1) the label of its nearest clustered point."""
    clustered = labels >= 0
    if clustered.all() or not clustered.any():
        return labels
    from scipy.spatial import cKDTree
    _, nearest = cKDTree(points[clustered]).query(points[~clustered])
    labels = labels.copy()
    labels[~clustered] = labels[clustered][nearest]
    return labels


def _make_clusters_faiss(vectors, nb_clusters=6, **kwargs) -> (np.ndarray, np.ndarray):
    def _make_single_kmean(vectors, nb_clusters):
        if torch.cuda.is_available():
            try:
                return kmeans_torch(vectors, nb_clusters, "cuda")
            except Exception as e:
                logging.getLogger(__name__).warning(
                    "torch GPU k-means failed (%s: %s), falling back", type(e).__name__, e)
            finally:
                torch.cuda.empty_cache()
        # Try the GPU when faiss reports one (CUDA/ROCm, or Metal since faiss 1.15),
        # and fall back to CPU if it fails. On faiss <= 1.15.1 the Metal build reports
        # a GPU but Kmeans(gpu=True) raises NameError on the CUDA-only
        # GpuResourcesVector; fixed upstream in facebookresearch/faiss#5747.
        try:
            use_gpu = faiss.get_num_gpus() > 0
        except Exception:
            use_gpu = False
        if use_gpu:
            try:
                kmean = faiss.Kmeans(vectors.shape[1], nb_clusters, niter=20, verbose=False, gpu=True)
                kmean.train(vectors)
                return kmean.index.search(vectors, 1)
            except Exception as e:
                logging.getLogger(__name__).warning(
                    "faiss GPU k-means failed (%s: %s), falling back to CPU", type(e).__name__, e)
        kmean = faiss.Kmeans(vectors.shape[1], nb_clusters, niter=20, verbose=False, gpu=False)
        kmean.train(vectors)
        return kmean.index.search(vectors, 1)

    vectors = np.asarray(vectors)
    # faiss refuses more centroids than points (e.g. clustering a small selection)
    distances, indices = _make_single_kmean(vectors, min(nb_clusters, len(vectors)))
    return indices.flatten(), distances.flatten()


def cluster_by_text(image_vectors: list[Vector], text_vectors: list[np.array], text_labels: list[str],
                    min_similarity: float, max_text_sim: float, multiple: bool) -> list[Group]:
    vectors, sha1s = zip(*[(i.data, i.sha1) for i in image_vectors])
    sha1s_array = np.asarray(sha1s)

    if not multiple:
        similarities, closest_text_indices = similarity_matrix(vectors, text_vectors, multiple=False)
        similarities = torch.from_numpy(
            np.around(np.interp(similarities.numpy(), [0, max_text_sim], [0, 1]), decimals=2)
        )
        mask = similarities >= min_similarity
        filtered_similarities = similarities[mask]
        filtered_sha1s = sha1s_array[mask]
        filtered_indices = closest_text_indices[mask]

        clusters = []
        distances = []
        clusters_text = []
        cluster_sims = []

        for text_index in filtered_indices.unique():
            clusters_text.append(text_labels[text_index])
            cluster = filtered_sha1s[filtered_indices == text_index]

            cluster_sim = filtered_similarities[filtered_indices == text_index]
            sorted_sim = cluster_sim.sort(descending=True).values
            cluster_sims.append([round(x, 2) for x in sorted_sim.tolist()])

            sorting_index = cluster_sim.argsort(descending=True)
            sorted_cluster = cluster[sorting_index]
            if type(sorted_cluster) is not np.ndarray:
                sorted_cluster = np.array([sorted_cluster])
            clusters.append(sorted_cluster)

            distance = float((1 - torch.mean(cluster_sim)) * 100)
            distances.append(distance)

        groups = []
        for cluster, distance, name, cluster_sim in zip(clusters, distances, clusters_text, cluster_sims):
            similarities = ScoreList(min=0, max=1, max_is_best=True, values=cluster_sim)
            group = Group(score=Score(distance, min=0, max=200, max_is_best=False,
                                      description="Mean distance between the images of this cluster and the queried text"),
                          scores=similarities)
            group.sha1s = list(cluster)
            group.name = f"Cluster {name}"
            groups.append(group)

        return groups

    else:
        similarity_matrix_full = similarity_matrix(vectors, text_vectors, multiple=True)
        similarity_matrix_remapped = torch.from_numpy(
            np.around(np.interp(similarity_matrix_full.numpy(), [0, max_text_sim], [0, 1]), decimals=2)
        )

        groups = []
        for text_idx, text_label in enumerate(text_labels):
            text_similarities = similarity_matrix_remapped[:, text_idx]
            mask = text_similarities >= min_similarity

            cluster_sha1s = sha1s_array[mask]
            cluster_sims = text_similarities[mask]

            if len(cluster_sha1s) > 0:
                sorted_sim = cluster_sims.sort(descending=True).values
                sorting_index = cluster_sims.argsort(descending=True)
                sorted_cluster = np.atleast_1d(cluster_sha1s[sorting_index])

                distance = float((1 - torch.mean(cluster_sims)) * 100)

                similarities = ScoreList(min=0, max=1, max_is_best=True,
                                         values=[round(x, 2) for x in sorted_sim.tolist()])
                group = Group(score=Score(distance, min=0, max=200, max_is_best=False,
                                          description="Mean distance between the images of this cluster and the queried text"),
                              scores=similarities)
                group.sha1s = list(sorted_cluster)
                group.name = f"Cluster {text_label}"
                groups.append(group)

        return groups


def custom_range(min_i, max_i, steps, increments):
    """
    Generate a range of values from min_i to max_i with a variable increment for each step
    :param min_i: first value
    :param max_i: last value
    :param steps: values for which increment should change
    :param increments: increments values
    :return:
    """
    i = min_i
    current_step = 0
    current_incr = 1
    while i < max_i:
        yield i
        if i >= steps[current_step] and current_step < len(steps) - 1:
            current_incr = increments[current_step]
            current_step += 1
        i += current_incr
