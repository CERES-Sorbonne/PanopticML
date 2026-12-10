import numpy as np
import torch  # noqa: F401  before faiss, see panopticml/compute/__init__.py

from panopticml.compute.clustering import _make_clusters_faiss, knn_cosine_torch


def _unit(n, d, seed=0):
    x = np.random.default_rng(seed).standard_normal((n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_knn_cosine_torch_matches_brute_force():
    x = _unit(300, 16)
    # tiny chunks to cover the chunked loop
    indices, distances = knn_cosine_torch(x, 10, "cpu", max_chunk_bytes=4 * 300 * 7)
    expected = np.argsort(-(x @ x.T), axis=1)[:, :10]
    assert (indices[:, 0] == np.arange(300)).all()
    np.testing.assert_array_equal(np.sort(indices, axis=1), np.sort(expected, axis=1))
    np.testing.assert_allclose(distances, 1 - np.take_along_axis(x @ x.T, indices, axis=1), atol=1e-5)
    assert (np.diff(distances, axis=1) >= 0).all()


def test_density_clusters_find_blobs():
    rng = np.random.default_rng(0)
    centers = _unit(4, 64, seed=1) * 5
    x = np.concatenate([c + 0.05 * rng.standard_normal((150, 64)) for c in centers]).astype(np.float32)
    labels, distances = _make_clusters_faiss(x, nb_clusters=-1)
    assert len(labels) == len(distances) == len(x)
    truth = np.repeat(np.arange(4), 150)
    clustered = labels >= 0
    assert clustered.mean() > 0.9
    # each found cluster lies inside a single blob
    for c in np.unique(labels[clustered]):
        assert len(np.unique(truth[labels == c])) == 1


def test_density_warmup_starts_once_after_first_kmeans(monkeypatch):
    import threading
    from types import SimpleNamespace
    import panopticml.panoptic_ml as pml

    calls = []
    monkeypatch.setattr(pml, 'warmup_density', lambda: calls.append(1))
    x = _unit(100, 16)
    vectors = [SimpleNamespace(sha1=f'img_{i}', data=v) for i, v in enumerate(x)]
    plugin = SimpleNamespace(
        project=SimpleNamespace(get_vectors=lambda type_id, sha1s: vectors),
        _get_instances=lambda ctx: [SimpleNamespace(sha1=v.sha1) for v in vectors],
        _stopped=threading.Event(), _density_warmup_lock=threading.Lock(), _density_warmup_started=False,
    )
    plugin._warmup_density = lambda: pml.PanopticML._warmup_density(plugin)
    plugin._start_density_warmup = lambda: pml.PanopticML._start_density_warmup(plugin)
    vt = SimpleNamespace(id=1)

    pml.PanopticML.compute_clusters(plugin, None, vt, nb_clusters=-1)
    assert not plugin._density_warmup_started
    for _ in range(3):
        pml.PanopticML.compute_clusters(plugin, None, vt, nb_clusters=4)
    for t in threading.enumerate():
        if t.name == 'panopticml-density-warmup':
            t.join()
    assert calls == [1]
