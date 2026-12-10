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


def test_density_warmup_starts_once_after_first_kmeans(tmp_path, monkeypatch):
    import threading
    from types import SimpleNamespace
    import panopticml.panoptic_ml as pml

    calls = []
    monkeypatch.setattr(pml, 'warmup_density', lambda: calls.append(1))
    x = _unit(100, 16)
    vectors = [SimpleNamespace(sha1=f'img_{i}', data=v) for i, v in enumerate(x)]
    plugin = _map_plugin(tmp_path, vectors)
    plugin._density_warmup_started = False
    plugin._warmup_density = pml.PanopticML._warmup_density.__get__(plugin)
    vt = SimpleNamespace(id=1)

    pml.PanopticML.compute_clusters(plugin, None, vt, nb_clusters=-1)
    assert not plugin._density_warmup_started
    for _ in range(3):
        pml.PanopticML.compute_clusters(plugin, None, vt, nb_clusters=4)
    for t in threading.enumerate():
        if t.name == 'panopticml-density-warmup':
            t.join()
    assert calls == [1]


def _map_plugin(tmp_path, vectors):
    import threading
    from types import SimpleNamespace
    import panopticml.panoptic_ml as pml

    maps = {}

    def upsert_map(m):
        m.id = len(maps) + 1
        maps[m.id] = m
        return m

    plugin = SimpleNamespace(
        name='PanopticML', data_path=tmp_path,
        project=SimpleNamespace(
            get_vectors=lambda type_id, sha1s=None: vectors, upsert_map=upsert_map,
            get_maps=lambda id, source: [maps[i] for i in id if i in maps and maps[i].source == source]),
        _get_instances=lambda ctx: [SimpleNamespace(sha1=v.sha1) for v in vectors],
        _stopped=threading.Event(), _density_warmup_lock=threading.Lock(), _density_warmup_started=True,
        _map_index_lock=threading.Lock(),
    )
    for name in ('_load_map_index', '_remember_map', '_find_density_map', '_start_density_warmup', '_save_map'):
        setattr(plugin, name, getattr(pml.PanopticML, name).__get__(plugin))
    return plugin


def test_hdbscan_reuses_latest_covering_map_of_same_vector_type(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import panopticml.panoptic_ml as pml

    x = _unit(50, 16)
    vectors = [SimpleNamespace(sha1=f'img_{i}', data=v) for i, v in enumerate(x)]
    plugin = _map_plugin(tmp_path, vectors)
    seen = []
    monkeypatch.setattr(pml, 'make_clusters', lambda vecs, **kw: (seen.append(kw.get('density_coords')), ([], []))[1])
    vt, other_vt = SimpleNamespace(id=1, params={'model': 'm'}), SimpleNamespace(id=2, params={'model': 'm'})
    full = {v.sha1: (float(i), 0.0) for i, v in enumerate(vectors)}
    partial = dict(list(full.items())[:-1])

    def cluster():
        res = pml.PanopticML.compute_clusters(plugin, None, vt, nb_clusters=-1)
        return seen[-1], res.notifs

    assert cluster() == (None, None)
    plugin._save_map(full, vt, 'tsne', 'tsne')            # t-SNE: not reused
    plugin._save_map(full, other_vt, 'other', 'pacmap')   # other vector type
    plugin._save_map(partial, vt, 'partial', 'umap')      # misses an image
    assert cluster() == (None, None)
    plugin._save_map(full, vt, 'old', 'pacmap')
    plugin._save_map({k: (2 * a, b) for k, (a, b) in full.items()}, vt, 'new', 'umap')
    plugin._save_map(partial, vt, 'newest partial', 'pacmap')
    coords, notifs = cluster()
    assert "'new'" in notifs[0].message
    # positions follow the vectors order (normalize_positions rescales them)
    assert coords.shape == (50, 2) and (np.diff(coords[:, 0]) > 0).all()

    pml.PanopticML.compute_clusters(plugin, None, vt, nb_clusters=4)
    assert seen[-1] is None
