from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import torch  # noqa: F401  before faiss, see panopticml/compute/__init__.py

from panopticml.panoptic_ml import PanopticML
from panopticml.utils import ClusterByTagsEnum

TAGS = ['a', 'b', 'c']
VT = type('VT', (), {'id': 1})()
AXIS = {t: np.eye(len(TAGS), dtype=np.float32)[i] for i, t in enumerate(TAGS)}


def _fake_plugin(cached: list[str]):
    vectors = [SimpleNamespace(sha1=f'img_{t}', data=AXIS[t]) for t in TAGS]
    project = SimpleNamespace(
        get_properties=lambda id: [SimpleNamespace(name='p', dtype='tag', tag_list_id=1)],
        get_tags=lambda list_id: [SimpleNamespace(id=i, value=t, parents=[]) for i, t in enumerate(TAGS)],
        get_vectors=lambda type_id, sha1s: vectors,
    )
    transformer = SimpleNamespace(can_handle_text=True, max_text_sim=1.0, name='fake',
                                  get_text_vectors=lambda texts: np.stack([AXIS[t] for t in texts]))
    plugin = SimpleNamespace(project=project, transformers={VT: transformer},
                             text_vectors=defaultdict(dict),
                             _get_instances=lambda ctx: [SimpleNamespace(sha1=v.sha1) for v in vectors])
    plugin.text_vectors[VT] = {t: AXIS[t] for t in cached}
    plugin._load_text_vectors = lambda vt: None
    plugin._get_vectors = lambda ctx, type_id, sha1s: vectors
    plugin._save_text_vectors = lambda texts, vecs, vt: plugin.text_vectors[vt].update(zip(texts, vecs))
    return plugin


def test_partial_text_cache_keeps_tag_order():
    plugin = _fake_plugin(cached=['b'])
    res = PanopticML.cluster_by_tags(plugin, SimpleNamespace(), tags=1, vec_type=VT,
                                     min_similarity=0.5, parent_tags=ClusterByTagsEnum.use)
    assert {g.name: list(g.sha1s) for g in res.groups} == {f'Cluster {t}': [f'img_{t}'] for t in TAGS}
