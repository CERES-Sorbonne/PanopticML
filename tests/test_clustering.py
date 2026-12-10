import numpy as np
import torch  # noqa: F401  before faiss, see panopticml/compute/__init__.py

from panoptic.models.action_models import ActionContext

from panopticml.compute.clustering import _make_density_clusters, knn_cosine_torch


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


def _blobs(sizes, d=64, spread=0.05, seed=0):
    rng = np.random.default_rng(seed)
    centers = _unit(len(sizes), d, seed=seed + 1) * 5
    x = np.concatenate([c + spread * rng.standard_normal((k, d)) for c, k in zip(centers, sizes)])
    return x.astype(np.float32), np.repeat(np.arange(len(sizes)), sizes)


def test_density_clusters_find_blobs():
    x, truth = _blobs([150] * 4)
    labels, distances = _make_density_clusters(x, assign_noise=False)
    assert len(labels) == len(distances) == len(x)
    clustered = labels >= 0
    assert clustered.mean() > 0.9
    # each found cluster lies inside a single blob
    for c in np.unique(labels[clustered]):
        assert len(np.unique(truth[labels == c])) == 1


def test_density_clusters_cap_size_and_assign_noise():
    # one dense blob holding 90% of the points, as on large corpora
    coords, truth = _blobs([900, 50, 50], d=2, spread=0.3)
    vectors = _unit(1000, 16)
    labels, _ = _make_density_clusters(vectors, reduced=coords, max_cluster_percent=0, assign_noise=False)
    assert np.bincount(labels[labels >= 0]).max() >= 0.8 * len(labels)
    labels, distances = _make_density_clusters(vectors, reduced=coords, max_cluster_percent=10)
    assert (labels >= 0).all() and (distances < 100).all()
    assert np.bincount(labels).max() <= 0.2 * len(labels)


def test_density_clusters_on_tiny_selections():
    for n in (1, 3, 8):
        labels, distances = _make_density_clusters(_unit(n, 16))
        assert len(labels) == len(distances) == n


def _fake_plugin(tmp_path, vectors):
    import threading
    from types import SimpleNamespace
    import panopticml.panoptic_ml as pml

    vector_reads = []

    def get_vectors(type_id, sha1s=None):
        vector_reads.append(sha1s)
        return [v for v in vectors if sha1s is None or v.sha1 in sha1s]

    plugin = SimpleNamespace(
        name='PanopticML', data_path=tmp_path, vector_reads=vector_reads,
        project=SimpleNamespace(get_vectors=get_vectors),
        _get_instances=lambda ctx: [SimpleNamespace(sha1=v.sha1) for v in vectors
                                    if not ctx.instance_ids or int(v.sha1[4:]) in ctx.instance_ids],
        _stopped=threading.Event(), _density_warmup_lock=threading.Lock(), _density_warmup_started=True,
        _density_cache_lock=threading.Lock(),
    )
    for name in ('_start_density_warmup', '_density_reduction_path', '_load_density_reduction',
                 '_save_density_reduction', '_try_save_density_reduction',
                 '_get_vectors', '_vectors_to_cluster', 'compute_density_clusters'):
        setattr(plugin, name, getattr(pml.PanopticML, name).__get__(plugin))
    plugin._cluster_groups = pml.PanopticML._cluster_groups
    return plugin


def _vectors(n):
    from types import SimpleNamespace
    return [SimpleNamespace(sha1=f'img_{i}', data=v) for i, v in enumerate(_unit(n, 16))]


def test_density_warmup_starts_once_after_first_kmeans(tmp_path, monkeypatch):
    import threading
    from types import SimpleNamespace
    import panopticml.panoptic_ml as pml

    calls = []
    monkeypatch.setattr(pml, 'warmup_density', lambda: calls.append(1))
    plugin = _fake_plugin(tmp_path, _vectors(100))
    plugin._density_warmup_started = False
    plugin._warmup_density = pml.PanopticML._warmup_density.__get__(plugin)
    vt = SimpleNamespace(id=1)

    pml.PanopticML.compute_density_clusters(plugin, ActionContext(), vt)
    pml.PanopticML.compute_clusters(plugin, ActionContext(), vt, nb_clusters=-1)
    assert not plugin._density_warmup_started
    for _ in range(3):
        pml.PanopticML.compute_clusters(plugin, ActionContext(), vt, nb_clusters=4)
    for t in threading.enumerate():
        if t.name == 'panopticml-density-warmup':
            t.join()
    assert calls == [1]


def test_whole_project_reads_vectors_unfiltered(tmp_path):
    from types import SimpleNamespace
    import panopticml.panoptic_ml as pml

    plugin = _fake_plugin(tmp_path, _vectors(30))
    vt = SimpleNamespace(id=1)
    res = pml.PanopticML.compute_clusters(plugin, ActionContext(), vt, nb_clusters=3)
    assert plugin.vector_reads[-1] is None
    assert sorted(s for g in res.groups for s in g.sha1s) == sorted(f'img_{i}' for i in range(30))
    res = pml.PanopticML.compute_clusters(plugin, ActionContext(instance_ids=[1, 2, 3, 4]), vt, nb_clusters=2)
    assert sorted(plugin.vector_reads[-1]) == ['img_1', 'img_2', 'img_3', 'img_4']
    assert sorted(s for g in res.groups for s in g.sha1s) == ['img_1', 'img_2', 'img_3', 'img_4']


def test_umap_reduction_is_cached_per_vector_type(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import panopticml.compute.clustering as cl
    import panopticml.panoptic_ml as pml

    reductions = []

    def fake_reduce(vectors):
        reductions.append(len(vectors))
        return np.ascontiguousarray(vectors[:, :8])

    monkeypatch.setattr(cl, '_reduce_for_density', fake_reduce)
    vectors = _vectors(120)
    plugin = _fake_plugin(tmp_path, vectors)
    vt = SimpleNamespace(id=1, params={'model': 'm'})

    def cluster(ctx=None, **kw):
        res = pml.PanopticML.compute_density_clusters(plugin, ctx or ActionContext(), vt, **kw)
        return sorted(sorted(g.sha1s) for g in res.groups)

    first = cluster()
    assert reductions == [120]
    assert cluster() == first and reductions == [120]                    # reused
    cluster(ActionContext(instance_ids=list(range(60))))                 # subset: rows of the cache
    assert reductions == [120]
    vectors.append(SimpleNamespace(sha1='img_120', data=_unit(1, 16, seed=7)[0]))  # new import
    cluster()
    assert reductions == [120, 121]
    # a smaller selection computed afresh does not replace the whole-project reduction
    plugin._save_density_reduction(1, ['img_0', 'img_1'], np.zeros((2, 8), np.float32))
    with np.load(plugin._density_reduction_path(1)) as cache:
        assert len(cache['sha1']) == 121
