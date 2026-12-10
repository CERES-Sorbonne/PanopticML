import base64
import pickle
import threading
from collections import defaultdict
from io import BytesIO
from enum import Enum

import msgspec
import numpy as np
import requests
from PIL import Image
from pydantic import BaseModel

from panoptic.core.plugin.plugin import APlugin
from panoptic.models.action_models import (
    ActionContext, ActionResult, Group, InputFile, Notif, NotifType,
    OwnVectorType, PropertyId, Score, ScoreList,
)
from panoptic.core.databases.data.models import Instance
from panoptic.core.databases.media.models import Map, Vector, VectorType

from .compute import make_clusters
from .compute.api_embedder import DEFAULT_IMAGE_SIZE, ApiConfig, ApiError, ApiFormat, EmbeddingApi, check_api
from .compute.clustering import cluster_by_text, warmup_density
from .compute.faiss_tree import FaissTreeManager
from .compute.transformer import TransformerManager, supports_high_resolution
from .compute_vector_task import ComputeVectorsTask
from .utils import is_image_url, ClusterByTagsEnum, process_tags, normalize_positions


def group_by_sha1(instances: list[Instance]) -> dict:
    result: dict[str, list] = {}
    for instance in instances:
        if instance.sha1 not in result:
            result[instance.sha1] = []
        result[instance.sha1].append(instance)
    return result


# PaCMAP and UMAP fail below 4 points
MIN_MAP_POINTS = 4
# bump when _reduce_for_density changes, so older cached reductions are ignored
DENSITY_CACHE_VERSION = 1


class PluginParams(BaseModel):
    """
    @compute_on_import: compute the vectors of new images on import
    @save_text_searches: cache the vectors of text searches
    @neural_engine: Apple Silicon: also compute CLIP / SigLIP / EmbeddingGemma vectors on the Neural Engine, next to the GPU (~2-3x faster, slightly less precise)
    @api_enabled: compute the vectors of API vector types with the embedding API below
    @api_url: embedding server URL, e.g. http://127.0.0.1:8080 (llama.cpp, Unsloth Studio, vLLM)
    @api_key: API key, sent as a Bearer token (empty: none)
    @api_format: request format; auto detects llama.cpp, otherwise uses vLLM
    @api_batch_size: images per request (llama.cpp only, vLLM takes one)
    @api_parallel_requests: requests sent at the same time
    """
    compute_on_import: bool = True
    save_text_searches: bool = False
    neural_engine: bool = True
    api_enabled: bool = False
    api_url: str = ''
    api_key: str = ''
    api_format: ApiFormat = ApiFormat.auto
    api_batch_size: int = 16
    api_parallel_requests: int = 2


class ModelEnum(Enum):
    clip = "openai/clip-vit-base-patch32"
    mobilenet = "google/mobilenet_v2_1.0_224"
    siglip = "google/siglip2-so400m-patch16-naflex"
    dinov2 = "facebook/dinov2-base"
    dinov3 = "phunghuy159/dinov3"
    radio = "nvidia/C-RADIOv4-H"
    mobileclip_s2 = "apple/MobileCLIP2-S2"
    mobileclip_l14 = "apple/MobileCLIP2-L-14"
    embeddinggemma2 = "google/embeddinggemma-2"


def _api_disabled_result() -> ActionResult:
    return ActionResult(notifs=[Notif(
        NotifType.ERROR, name="EmbeddingApiDisabled",
        message="Enable the embedding API in the PanopticML settings first",
    )])


def vector_name(vec_type: VectorType) -> str:
    res = f"{vec_type.id}: {vec_type.source}"
    if vec_type.params:
        for k in vec_type.params:
            res += f'_{k}_{vec_type.params[k]}'
    return res


class PanopticML(APlugin):
    """
    Default Machine Learning plugin for Panoptic.
    Uses CLIP to generate vectors and FAISS for clustering / similarity functions.
    """

    def __init__(self, name: str, project, plugin_path: str):
        super().__init__(name=name, project=project, plugin_path=plugin_path)
        self.params = PluginParams()
        self.project.on_import_complete(self._on_import)
        self.project.on_folder_delete(self._on_folder_delete)
        visible_if = {'high_resolution': {'model': [ModelEnum.dinov3.value]},
                      'keep_ratio': {'model': [ModelEnum.siglip.value]}}
        try:
            self.add_action_easy(self.create_default_vector_type, ['vector_type'], visible_if=visible_if)
        except TypeError:   # Panoptic without conditional params: every option is shown
            self.add_action_easy(self.create_default_vector_type, ['vector_type'])
        self.add_action_easy(self.create_custom_vector_type, ['vector_type'])
        self.add_action_easy(self.create_api_vector_type, ['vector_type'])
        self.add_action_easy(self.test_api, ['settings'])
        self.add_action_easy(self.compute_vectors, ['vector'])
        self.add_action_easy(self.find_images, ['similar'])
        self.add_action_easy(self.find_images_from_file, ['execute'])
        self.add_action_easy(self.compute_clusters, ['group'])
        self.add_action_easy(self.compute_density_clusters, ['group'])
        self.add_action_easy(self.cluster_by_tags, ['group'])
        self.add_action_easy(self.find_duplicates, ['group'])
        self.add_action_easy(self.search_by_text, ['execute', 'text_search'])
        self.add_action_easy(self.pacmap, ['map', 'execute'])
        self.add_action_easy(self.umap, ['map', 'execute'])
        self.add_action_easy(self.tsne, ['map', 'execute'])

        self.trees = FaissTreeManager(self)
        self.transformers = TransformerManager(api_config=self._enabled_api_config)
        self.text_vectors: defaultdict = defaultdict(dict)
        self._stopped = threading.Event()
        self._density_warmup_lock = threading.Lock()
        self._density_warmup_started = False
        self._density_cache_lock = threading.Lock()

    def _start(self) -> None:
        if len(self.vector_types) == 0:
            vt = self.project.upsert_vector_type(
                VectorType(id=-1, source=self.name,
                           params={"model": ModelEnum.clip.value, "greyscale": False, "keep_ratio": True})
            )
            self.vector_types.append(vt)

        # Pre-warming (faiss tree build + model weight loading) takes seconds per
        # vector type, so it runs off the startup path. Both managers are lazy and
        # lock-protected, so an action firing before the warm-up finishes just
        # loads what it needs itself.
        threading.Thread(target=self._prewarm, name='panopticml-prewarm', daemon=True).start()

    def _prewarm(self) -> None:
        for t in list(self.vector_types):
            if self._stopped.is_set():
                return
            try:
                self.trees.get(t)
                self.transformers.get(t)
            except Exception as e:
                print(f"PanopticML: pre-warm failed for vector type {t.id}: {e}")

    def _start_density_warmup(self) -> None:
        # the HDBSCAN path pays ~15s of numba JIT on first use: start it after a first
        # k-means, in the background, rather than on every project open
        with self._density_warmup_lock:
            if self._density_warmup_started:
                return
            self._density_warmup_started = True
        threading.Thread(target=self._warmup_density, name='panopticml-density-warmup', daemon=True).start()

    def _warmup_density(self) -> None:
        if self._stopped.is_set():
            return
        try:
            warmup_density()
        except Exception as e:
            print(f"PanopticML: pre-warm of density clustering failed: {e}")

    def _stop(self) -> None:
        # Release model weights (GPU memory included) and faiss indexes with the plugin.
        self._stopped.set()
        self.transformers.clear()
        self.trees.trees.clear()
        self.text_vectors.clear()

    # ------------------------------------------------------------------
    # Vector type creation
    # ------------------------------------------------------------------

    def create_default_vector_type(self, ctx: ActionContext, model: ModelEnum = ModelEnum.clip, greyscale: bool = False,
                                   high_resolution: bool = False, keep_ratio: bool = True) -> ActionResult:
        """Create a vector type using a predefined model.
        @model: the embedding model to use
        @greyscale: convert images to greyscale before embedding
        @high_resolution: embed at 768px keeping the aspect ratio (about 12x slower)
        @keep_ratio: keep the aspect ratio of the images. On Apple Silicon, untick it to also use the Neural Engine
        """
        return self._create_vector_type(model.value, greyscale, high_resolution, keep_ratio)

    def create_custom_vector_type(self, ctx: ActionContext, model: str = '', greyscale: bool = False,
                                  high_resolution: bool = False, keep_ratio: bool = True) -> ActionResult:
        """Create a vector type using a custom HuggingFace model name.
        @model: HuggingFace model identifier (e.g. openai/clip-vit-base-patch32)
        @greyscale: convert images to greyscale before embedding
        @high_resolution: embed at 768px keeping the aspect ratio (DINOv3 models only, about 12x slower)
        @keep_ratio: keep the aspect ratio of the images (NaFlex models only, e.g. SigLIP2 naflex). On Apple Silicon, untick it to also use the Neural Engine
        """
        model = model.strip()
        if not model:
            return ActionResult(notifs=[Notif(
                NotifType.ERROR, name="EmptyModel",
                message="Please provide a HuggingFace model identifier",
            )])
        return self._create_vector_type(model, greyscale, high_resolution, keep_ratio)

    def create_api_vector_type(self, ctx: ActionContext, model: str = '', image_size: int = DEFAULT_IMAGE_SIZE,
                               greyscale: bool = False) -> ActionResult:
        """Create a vector type computed by the embedding API of the plugin settings.
        @model: model name sent to the API (empty: the first model the server lists)
        @image_size: long side of the images sent, in pixels (aspect ratio kept)
        @greyscale: convert images to greyscale before embedding
        """
        if not self.params.api_enabled:
            return _api_disabled_result()
        model = model.strip()
        if not model:
            try:
                models = EmbeddingApi(self._api_config()).models()
            except ApiError as e:
                return ActionResult(notifs=[Notif(NotifType.ERROR, name="EmbeddingApiError", message=str(e))])
            if not models:
                return ActionResult(notifs=[Notif(
                    NotifType.ERROR, name="EmbeddingApiError",
                    message="The API lists no model: give the model name",
                )])
            model = models[0]
        vt = VectorType(id=-1, source=self.name,
                        params={"model": model, "api": True, "image_size": max(32, image_size),
                                "greyscale": greyscale, "keep_ratio": True})
        res = self.project.upsert_vector_type(vt)
        return ActionResult(value=msgspec.structs.asdict(res))

    def test_api(self, ctx: ActionContext) -> ActionResult:
        """Test the embedding API"""
        try:
            message = check_api(self._api_config())
        except Exception as e:
            return ActionResult(notifs=[Notif(NotifType.ERROR, name="EmbeddingApiError", message=str(e))])
        return ActionResult(notifs=[Notif(NotifType.INFO, name="EmbeddingApiOk", message=message)])

    def _api_config(self) -> ApiConfig:
        p = self.params
        return ApiConfig(url=p.api_url, key=p.api_key, format=p.api_format,
                         batch_size=p.api_batch_size, parallel_requests=p.api_parallel_requests)

    def _enabled_api_config(self) -> ApiConfig:
        if not self.params.api_enabled:
            raise ApiError("Enable the embedding API in the PanopticML settings first")
        return self._api_config()

    def _api_unavailable(self, vec_type: VectorType) -> bool:
        return bool(vec_type.params.get('api')) and not self.params.api_enabled

    def _create_vector_type(self, model: str, greyscale: bool, high_resolution: bool,
                            keep_ratio: bool) -> ActionResult:
        if high_resolution and not supports_high_resolution(model):
            return ActionResult(notifs=[Notif(
                NotifType.ERROR, name="HighResolutionNotSupported",
                message="The high resolution option is only available for DINOv3 models",
            )])
        # stored even when False: types created before the option squash images like keep_ratio=False
        vt = VectorType(id=-1, source=self.name,
                        params={"model": model, "greyscale": greyscale, "high_resolution": high_resolution,
                                "keep_ratio": keep_ratio})
        res = self.project.upsert_vector_type(vt)
        return ActionResult(value=msgspec.structs.asdict(res))

    # ------------------------------------------------------------------
    # Vector computation
    # ------------------------------------------------------------------

    def compute_vectors(self, context: ActionContext, vec_type: OwnVectorType) -> ActionResult:
        """Compute image embedding vectors for selected images.
        @vec_type: the vector space to compute into
        """
        if self._api_unavailable(vec_type):
            return _api_disabled_result()
        instances = self._get_instances(context)
        task = self._enqueue_vectors_task(instances, vec_type)
        return ActionResult(task_id=task.id if task else None)

    def _enqueue_vectors_task(self, instances: list, vec_type: VectorType) -> ComputeVectorsTask | None:
        if not instances:
            return None
        task = ComputeVectorsTask(self, vec_type, instances)
        return self.project.add_task(task)

    def rebuild_index(self, vec_type: VectorType) -> None:
        self.trees.rebuild_tree(vec_type)

    # ------------------------------------------------------------------
    # Import / delete event hooks
    # ------------------------------------------------------------------

    def _on_import(self, root_folder_id: int | None = None) -> None:
        if not self.params.compute_on_import:
            return
        instances = self._instances_under_folder(root_folder_id)
        for vt in self._refresh_vector_types():
            if not self._api_unavailable(vt):
                self._enqueue_vectors_task(instances, vt)

    def _refresh_vector_types(self) -> list[VectorType]:
        """Re-read this plugin's vector types. They can be created or deleted from the UI
        after start() (the /delete_vector_type route doesn't go through the plugin)."""
        self.vector_types = self.project.get_vector_types(source=self.name)
        return self.vector_types

    def _instances_under_folder(self, root_folder_id: int | None) -> list:
        """Resolve instances to (re)compute for an import event.

        ``root_folder_id is None`` means "everything is new" — return all instances.
        Otherwise walk the folder subtree rooted at ``root_folder_id`` and return
        its instances. Instances link to folders through files (instance.file_id ->
        file.folder_id), so we resolve subtree folders -> files -> instances.
        ComputeVectorsTask skips already-vectorized instances, so it is safe to hand
        over the whole subtree (including resynced folders).
        """
        if root_folder_id is None:
            return self.project.get_instances()

        folders = self.project.get_folders()
        children_by_parent: dict[int, list[int]] = {}
        for f in folders:
            if f.parent is not None:
                children_by_parent.setdefault(f.parent, []).append(f.id)

        subtree_ids = [root_folder_id]
        frontier = [root_folder_id]
        while frontier:
            frontier = [c for p in frontier for c in children_by_parent.get(p, [])]
            subtree_ids.extend(frontier)

        files = self.project.get_files(folder_id=subtree_ids)
        file_ids = [f.id for f in files]
        if not file_ids:
            return []
        return self.project.get_instances(file_id=file_ids)

    def _on_folder_delete(self, folders: list) -> None:
        for vt in self._refresh_vector_types():
            self.trees.rebuild_tree(vt)

    # ------------------------------------------------------------------
    # Clustering
    # ------------------------------------------------------------------

    def compute_clusters(self, context: ActionContext, vec_type: OwnVectorType,
                         nb_clusters: int = 10) -> ActionResult:
        """Compute image clusters with K-means.
        @vec_type: vector space to cluster in
        @nb_clusters: requested number of clusters
        """
        if nb_clusters == -1:  # former way to ask for HDBSCAN
            return self.compute_density_clusters(context, vec_type)
        vectors, error = self._vectors_to_cluster(context, vec_type)
        if error:
            return error
        self._start_density_warmup()
        clusters, distances = make_clusters(vectors, method="kmeans", nb_clusters=nb_clusters)
        return ActionResult(groups=self._cluster_groups(clusters, distances))

    def compute_density_clusters(self, context: ActionContext, vec_type: OwnVectorType,
                                 min_cluster_size: int = 0, max_cluster_percent: float = 50.0,
                                 min_samples: int = 10, assign_noise: bool = True) -> ActionResult:
        """Find clusters automatically (HDBSCAN): their number follows the density of the images.
        @vec_type: vector space to cluster in
        @min_cluster_size: smallest cluster, in images (0: automatic, 0.1% of the images and at least 5)
        @max_cluster_percent: largest cluster, in % of the images (0: no limit). Lower it to split large clusters
        @min_samples: higher values give fewer, denser clusters and more unclustered images
        @assign_noise: put each unclustered image in the cluster of its nearest neighbour
        """
        vectors, error = self._vectors_to_cluster(context, vec_type)
        if error:
            return error
        sha1s = [v.sha1 for v in vectors]
        kwargs = dict(min_cluster_size=min_cluster_size, max_cluster_percent=max_cluster_percent,
                      min_samples=min_samples, assign_noise=assign_noise)
        # the UMAP reduction is the slow part (~25s for 100k images): computed once per
        # vector type, then reused by every clustering of these images or a subset of them
        cached = self._load_density_reduction(vec_type.id, sha1s)
        if cached is not None:
            kwargs['reduced'] = cached
        else:
            kwargs['on_reduced'] = lambda reduced: self._try_save_density_reduction(vec_type.id, sha1s, reduced)
        clusters, distances = make_clusters(vectors, method="density", **kwargs)
        return ActionResult(groups=self._cluster_groups(clusters, distances))

    def _vectors_to_cluster(self, context: ActionContext, vec_type: VectorType):
        sha1s = list(group_by_sha1(self._get_instances(context)).keys())
        if not sha1s:
            return None, ActionResult(notifs=[Notif(NotifType.ERROR, name="NoData", message="No instances found")])
        vectors = self._get_vectors(context, vec_type.id, sha1s)
        if not vectors:
            return None, ActionResult(notifs=[Notif(
                NotifType.ERROR,
                name="NoData",
                message=f"No vectors ({vector_name(vec_type)}) found. Compute vectors first.",
            )])
        return vectors, None

    @staticmethod
    def _cluster_groups(clusters, distances) -> list[Group]:
        groups = []
        for i, (cluster, distance) in enumerate(zip(clusters, distances)):
            group = Group(score=Score(value=float(distance), min=0, max=100, max_is_best=False))
            group.sha1s = sorted(cluster)
            group.name = f"Cluster {i}"
            groups.append(group)
        return groups

    def _density_reduction_path(self, vec_type_id: int):
        return self.data_path / f'density_umap_{vec_type_id}_v{DENSITY_CACHE_VERSION}.npz'

    def _load_density_reduction(self, vec_type_id: int, sha1s: list[str]) -> np.ndarray | None:
        """Cached UMAP reduction rows of sha1s, or None when one of them is missing (e.g. a new import)."""
        try:
            with np.load(self._density_reduction_path(vec_type_id)) as cache:
                cached_sha1s, coords = cache['sha1'], cache['coords']
        except (FileNotFoundError, OSError, ValueError, KeyError):
            return None
        row = {s.decode(): i for i, s in enumerate(cached_sha1s.tolist())}
        rows = [row.get(s) for s in sha1s]
        if any(r is None for r in rows):
            return None
        return coords[rows]

    def _try_save_density_reduction(self, vec_type_id: int, sha1s: list[str], reduced: np.ndarray) -> None:
        try:
            self._save_density_reduction(vec_type_id, sha1s, reduced)
        except Exception as e:  # the clustering itself is fine, only the next one will be slower
            print(f"PanopticML: could not cache the density reduction: {e}")

    def _save_density_reduction(self, vec_type_id: int, sha1s: list[str], reduced: np.ndarray) -> None:
        path = self._density_reduction_path(vec_type_id)
        with self._density_cache_lock:
            try:
                with np.load(path) as cache:
                    # a small selection must not replace the reduction of the whole project
                    if len(cache['sha1']) > len(sha1s):
                        return
            except (FileNotFoundError, OSError, ValueError, KeyError):
                pass
            tmp = path.with_name(path.stem + '.tmp.npz')
            # sha1s as bytes: numpy's unicode arrays take 4 bytes per character
            np.savez(tmp, sha1=np.asarray(sha1s, dtype=np.bytes_), coords=np.asarray(reduced, dtype=np.float32))
            tmp.replace(path)

    def find_duplicates(self, context: ActionContext, vec_type: OwnVectorType,
                        min_similarity: float = 0.95) -> ActionResult:
        """Find near-duplicate images by similarity threshold.
        @vec_type: vector space to compare in
        @min_similarity: minimum cosine similarity to consider images duplicates
        """
        instances = self._get_instances(context)
        sha1_to_instance = group_by_sha1(instances)
        sha1s = list(sha1_to_instance.keys())
        if not sha1s:
            return ActionResult()

        pano_vectors = self._get_vectors(context, vec_type.id, sha1s)
        tree = self.trees.get(vec_type)
        groups = self._compute_duplicate_groups(tree, pano_vectors, min_similarity)
        return ActionResult(groups=groups)

    @staticmethod
    def _compute_duplicate_groups(tree, pano_vectors, min_similarity):
        vectors_sha1 = [(i.data, i.sha1) for i in pano_vectors]
        sha1_set = {sha1 for _, sha1 in vectors_sha1}
        already_in_clusters = set()
        groups = []
        for vector, sha1 in vectors_sha1:
            if sha1 in already_in_clusters:
                continue
            res = tree.query([vector], 150)
            filtered = [r for r in res if r['dist'] >= min_similarity and r['sha1'] in sha1_set]
            res_sha1s = [r['sha1'] for r in filtered]
            res_scores = [r['dist'] for r in filtered]
            if len(res_sha1s) <= 1:
                continue
            already_in_clusters.update(res_sha1s)
            groups.append(Group(sha1s=res_sha1s, scores=ScoreList(min=0, max=1, max_is_best=True, values=res_scores)))
        return groups

    # ------------------------------------------------------------------
    # Similarity search
    # ------------------------------------------------------------------

    def find_images(self, context: ActionContext, vec_type: OwnVectorType,
                    max_results: int = 200) -> ActionResult:
        """Find images similar to the selected ones using cosine similarity.
        @vec_type: vector space to search in
        @max_results: maximum number of similar images to return (top-k neighbours)
        """
        return self.find_images_from_file(context, vec_type, image_file=None,
                                          max_results=max_results)

    def find_images_from_file(self, context: ActionContext, vec_type: OwnVectorType,
                    image_file: InputFile = None, max_results: int = 200) -> ActionResult:
        """Find similar images using cosine similarity.
        @vec_type: vector space to search in
        @image_file: optional uploaded image to search by (defaults to selected images)
        @max_results: maximum number of similar images to return (top-k neighbours)
        """
        ignore_sha1s: set = set()

        if image_file is None:
            instances = self._get_instances(context)
            sha1s = [i.sha1 for i in instances]
            ignore_sha1s = set(sha1s)
            raw_vectors = self._get_vectors(context, vec_type.id, sha1s)
            vector_datas = [x.data for x in raw_vectors]
        else:
            im = Image.open(BytesIO(base64.b64decode(image_file)))
            if im.mode in ("RGBA", "P"):
                im = im.convert("RGB")
            transformer = self.transformers.get(vec_type)
            vector_datas = [transformer.to_vector(im)]

        if not vector_datas:
            return ActionResult(notifs=[Notif(
                NotifType.ERROR,
                name="NoData",
                message=f"No vectors ({vector_name(vec_type)}) found. Compute vectors first.",
            )])

        tree = self.trees.get(vec_type)
        if not tree:
            return ActionResult(notifs=[Notif(
                NotifType.ERROR, name="NoFaissTree",
                message=f"No Faiss tree for {vector_name(vec_type)}",
            )])

        # cap the number of neighbours: querying the full tree (k defaults to
        # 999999) returns every image in the dataset, which overwhelms the
        # frontend on large collections (e.g. 500k instances).
        # ask for a few extra to compensate for ignored (queried) sha1s.
        k = max(1, max_results) + len(ignore_sha1s)
        res = tree.query(vector_datas, k=k)
        index = {r['sha1']: r['dist'] for r in res if r['sha1'] not in ignore_sha1s}
        index = dict(list(index.items())[:max(1, max_results)])
        res_sha1s = list(index.keys())
        scores = ScoreList(min=0, max=1, values=[index[s] for s in res_sha1s],
                           max_is_best=True, description="Cosine similarity (1 = identical)")
        return ActionResult(groups=[Group(sha1s=res_sha1s, scores=scores)])

    def search_by_text(self, context: ActionContext, vec_type: OwnVectorType,
                       text: str = '', min_similarity: float = 0.5) -> ActionResult:
        """Search images by text similarity.
        @vec_type: vector space to search in
        @text: search query or image URL
        @min_similarity: minimum similarity threshold (0–1)
        """
        if not text:
            return ActionResult(notifs=[Notif(
                NotifType.ERROR, name="EmptySearchText",
                message="Please provide a non-empty search text",
            )])

        context_instances = self._get_instances(context)
        context_sha1s = {i.sha1 for i in context_instances}

        tree = self.trees.get(vec_type)
        if not tree:
            return ActionResult(notifs=[Notif(
                NotifType.ERROR, name="NoFaissTree",
                message=f"No Faiss tree for {vector_name(vec_type)}",
            )])

        self._load_text_vectors(vec_type)
        text_vectors = []
        transformer = self.transformers.get(vec_type)

        try:
            max_text_sim = transformer.max_text_sim
            if text in self.text_vectors[vec_type]:
                resulting_images = tree.query([self.text_vectors[vec_type][text]])
            elif is_image_url(text):
                im = Image.open(requests.get(text, stream=True, timeout=30).raw)
                vec = transformer.to_vector(im)
                resulting_images = tree.query([vec])
            else:
                resulting_images, text_vectors = tree.query_texts([text], transformer, return_vec=True)
        except ValueError as e:
            return ActionResult(notifs=[Notif(NotifType.ERROR, name="TextSimilarityError", message=str(e))])

        filtered = [inst for inst in resulting_images if inst['sha1'] in context_sha1s]
        index = {r['sha1']: r['dist'] for r in filtered}
        res_sha1s = np.asarray(list(index.keys()))
        res_scores = np.asarray([index[sha1] for sha1 in res_sha1s])

        remapped = np.around(np.interp(res_scores, [0, max_text_sim], [0, 1]), decimals=2)
        mask = remapped >= min_similarity
        final_sha1s = res_sha1s[mask].tolist()
        final_scores = remapped[mask].tolist()

        if self.params.save_text_searches and len(text_vectors) > 0:
            self._save_text_vectors([text], text_vectors, vec_type)

        group = Group(sha1s=final_sha1s,
                      scores=ScoreList(min=0, max=1, values=final_scores,
                                       description="Text-image similarity remapped to [0,1]"))
        group.name = f"Text Search: {text}"
        return ActionResult(groups=[group])

    def cluster_by_tags(self, context: ActionContext, tags: PropertyId,
                        vec_type: OwnVectorType, min_similarity: float = 0.5,
                        parent_tags: ClusterByTagsEnum = ClusterByTagsEnum.use,
                        multiple: bool = False, prefix: str = '') -> ActionResult:
        """Cluster images guided by a Tag/MultiTag property.
        @tags: the tag or multi-tag property to guide clustering
        @vec_type: vector space to use
        @min_similarity: minimum text-image similarity to include an image
        @parent_tags: how to handle parent tag names
        @multiple: allow an image to appear in multiple clusters
        @prefix: prefix to prepend to each tag before embedding
        """
        props = self.project.get_properties(id=[int(tags)])
        if not props:
            return ActionResult(notifs=[Notif(
                NotifType.ERROR, name="PropertyNotFound",
                message=f"Property {tags} not found",
            )])
        tag_prop = props[0]
        if tag_prop.dtype not in ('tag', 'multi_tags'):
            return ActionResult(notifs=[Notif(
                NotifType.ERROR, name="WrongPropertyType",
                message=f"Property <{tag_prop.name}> is not a Tag or MultiTags property",
            )])

        instances = self._get_instances(context)
        sha1_to_instance = group_by_sha1(instances)
        sha1s = list(sha1_to_instance.keys())
        if not sha1s:
            return ActionResult()

        all_tags = self.project.get_tags(list_id=tag_prop.tag_list_id)
        tags_text = process_tags(all_tags, parent_tags=parent_tags)
        if prefix:
            tags_text = [prefix + t for t in tags_text]

        transformer = self.transformers.get(vec_type)
        if not transformer.can_handle_text:
            return ActionResult(notifs=[Notif(
                NotifType.ERROR, name="TextSimilarityError",
                message=f"Model {transformer.name} does not support text similarity",
            )])

        self._load_text_vectors(vec_type)
        cache = self.text_vectors[vec_type]
        texts_to_transform = list(dict.fromkeys(t for t in tags_text if t not in cache))

        if texts_to_transform:
            transformed = transformer.get_text_vectors(texts_to_transform)
            self._save_text_vectors(texts_to_transform, transformed, vec_type)

        text_vectors = [cache[text] for text in tags_text]

        pano_vectors = self._get_vectors(context, vec_type.id, sha1s)
        if not pano_vectors:
            return ActionResult(notifs=[Notif(
                NotifType.ERROR, name="NoData",
                message=f"No vectors ({vector_name(vec_type)}) found. Compute vectors first.",
            )])

        groups = cluster_by_text(pano_vectors, text_vectors, tags_text, min_similarity,
                                 transformer.max_text_sim, multiple)
        return ActionResult(groups=groups)

    # ------------------------------------------------------------------
    # Dimensionality reduction / maps
    # ------------------------------------------------------------------

    def pacmap(self, ctx: ActionContext, vec_type: OwnVectorType, map_name: str = "") -> ActionResult:
        """Compute a PaCMAP 2D map for the selected images.
        @vec_type: vector space to reduce
        @map_name: name for the saved map (auto-generated if empty)
        """
        instances = self._get_instances(ctx)
        sha1s = list({i.sha1 for i in instances})
        vectors = self._get_vectors(ctx, vec_type.id, sha1s)
        if len(vectors) < MIN_MAP_POINTS:
            return ActionResult(notifs=[Notif(NotifType.ERROR, name="NoData",
                message=f"Need at least {MIN_MAP_POINTS} vectors to compute a map (got {len(vectors)}).")])
        points = self.project.run_in_executor(self._get_pacmap_coordinates, vectors)
        return self._save_map(points, vec_type, map_name or f"pacmap: {vec_type.params['model']}")

    def tsne(self, ctx: ActionContext, vec_type: OwnVectorType, map_name: str = "") -> ActionResult:
        """Compute a t-SNE 2D map for the selected images.
        @vec_type: vector space to reduce
        @map_name: name for the saved map (auto-generated if empty)
        """
        instances = self._get_instances(ctx)
        sha1s = list({i.sha1 for i in instances})
        vectors = self._get_vectors(ctx, vec_type.id, sha1s)
        if len(vectors) < MIN_MAP_POINTS:
            return ActionResult(notifs=[Notif(NotifType.ERROR, name="NoData",
                message=f"Need at least {MIN_MAP_POINTS} vectors to compute a map (got {len(vectors)}).")])
        points = self.project.run_in_executor(self._get_tsne_coordinates, vectors)
        return self._save_map(points, vec_type, map_name or f"tsne: {vec_type.params['model']}")

    def umap(self, ctx: ActionContext, vec_type: OwnVectorType, map_name: str = "") -> ActionResult:
        """Compute a UMAP 2D map for the selected images.
        @vec_type: vector space to reduce
        @map_name: name for the saved map (auto-generated if empty)
        """
        instances = self._get_instances(ctx)
        sha1s = list({i.sha1 for i in instances})
        vectors = self._get_vectors(ctx, vec_type.id, sha1s)
        if len(vectors) < MIN_MAP_POINTS:
            return ActionResult(notifs=[Notif(NotifType.ERROR, name="NoData",
                message=f"Need at least {MIN_MAP_POINTS} vectors to compute a map (got {len(vectors)}).")])
        points = self.project.run_in_executor(self._get_umap_coordinates, vectors)
        return self._save_map(points, vec_type, map_name or f"umap: {vec_type.params['model']}")

    def _save_map(self, points: dict, vec_type: VectorType, name: str) -> ActionResult:
        flat: list = []
        for sha1, (x, y) in points.items():
            flat += [sha1, x, y]
        flat = normalize_positions(flat, 100)
        point_map = self.project.upsert_map(Map(
            id=-1, source=self.name, name=name,
            key='sha1', count=len(points), data=flat,
        ))
        return ActionResult(value=msgspec.structs.asdict(point_map))

    @staticmethod
    def _get_pacmap_coordinates(vectors: list[Vector]) -> dict:
        if len(vectors) < MIN_MAP_POINTS:
            return {}
        import pacmap  # imported lazily: ~0.7s of numba/sklearn setup
        data = np.asarray([v.data for v in vectors])
        embedding = pacmap.PaCMAP(n_components=2, n_neighbors=10, MN_ratio=0.5, FP_ratio=2.0)
        result = embedding.fit_transform(data, init="pca")
        return {vectors[i].sha1: result[i].tolist() for i in range(result.shape[0])}

    @staticmethod
    def _get_tsne_coordinates(vectors: list[Vector]) -> dict:
        if len(vectors) < MIN_MAP_POINTS:
            return {}
        from sklearn.manifold import TSNE  # imported lazily
        data = np.asarray([v.data for v in vectors])
        # perplexity must stay below the number of samples
        perplexity = min(30, len(vectors) - 1)
        result = TSNE(n_components=2, perplexity=perplexity, random_state=None).fit_transform(data)
        return {vectors[i].sha1: result[i].tolist() for i in range(result.shape[0])}

    @staticmethod
    def _get_umap_coordinates(vectors: list[Vector]) -> dict:
        if len(vectors) < MIN_MAP_POINTS:
            return {}
        import umap  # imported lazily: ~2.4s of pynndescent/numba JIT setup
        data = np.asarray([v.data for v in vectors])
        result = umap.UMAP(n_components=2, random_state=None).fit_transform(data)
        return {vectors[i].sha1: result[i].tolist() for i in range(result.shape[0])}

    # ------------------------------------------------------------------
    # Text vector cache
    # ------------------------------------------------------------------

    def _save_text_vectors(self, texts, text_vectors: list, vec_type: VectorType) -> None:
        for text, vec in zip(texts, text_vectors):
            self.text_vectors[vec_type][text] = vec
        with open(self.data_path / (str(vec_type) + '_text_vectors.pkl'), 'wb') as f:
            pickle.dump(self.text_vectors[vec_type], f)

    def _load_text_vectors(self, vec_type: VectorType) -> None:
        if self.text_vectors[vec_type]:
            return
        path = self.data_path / (str(vec_type) + '_text_vectors.pkl')
        if path.exists():
            with open(path, 'rb') as f:
                self.text_vectors[vec_type] = pickle.load(f)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_vectors(self, context: ActionContext, vec_type_id: int, sha1s: list[str]) -> list[Vector]:
        if context.instance_ids:
            return self.project.get_vectors(type_id=vec_type_id, sha1s=sha1s)
        # whole project: reading every vector of the type is ~3x faster than
        # filtering on 100k sha1s; keep only those of the project's instances
        wanted = set(sha1s)
        return [v for v in self.project.get_vectors(type_id=vec_type_id) if v.sha1 in wanted]

    def _get_instances(self, context: ActionContext) -> list:
        if context.instance_ids:
            return self.project.get_instances(id=context.instance_ids)
        return self.project.get_instances()
