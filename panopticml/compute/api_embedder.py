"""Vectors from an HTTP embedding API instead of a local model.

Two request formats, both on the server's /v1/embeddings:
  - llama.cpp (llama-server, and front-ends that proxy it like Unsloth Studio): images are
    `{"prompt_string": <media marker>, "multimodal_data": [<base64>]}` items of `input`,
    several per request. The marker is read from /props (servers can randomize it).
  - vLLM: one image per request, as an OpenAI chat message (`messages` with an image_url).
Texts are plain `input` strings in both.
"""
from __future__ import annotations

import base64
import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from typing import Callable

import numpy as np
import requests
from PIL import Image


class ApiFormat(Enum):
    auto = 'auto'
    llamacpp = 'llama.cpp'
    vllm = 'vllm'


DEFAULT_MEDIA_MARKER = '<__media__>'
# /props keys of llama-server; Unsloth Studio answers with build_info alone while no model is loaded
LLAMACPP_PROPS = ('media_marker', 'default_generation_settings', 'build_info', 'modalities')
DEFAULT_IMAGE_SIZE = 768
JPEG_QUALITY = 90


class ApiError(ValueError):
    pass


@dataclass(frozen=True)
class ApiConfig:
    url: str
    key: str = ''
    format: ApiFormat = ApiFormat.auto
    batch_size: int = 16
    parallel_requests: int = 2
    timeout: float = 300.0


def api_root(url: str) -> str:
    """Server root from what users paste: http://host:port, …/v1 or …/v1/embeddings."""
    url = url.strip().rstrip('/')
    for suffix in ('/embeddings', '/v1'):
        if url.endswith(suffix):
            url = url[:-len(suffix)]
    return url


def _error_message(response: requests.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:300]
    if isinstance(body, dict):
        error = body.get('error', body.get('detail', body))
        if isinstance(error, dict):
            error = error.get('message', error)
        return str(error)[:300]
    return str(body)[:300]


def _normalize(vectors: list) -> np.ndarray:
    rows = []
    for v in vectors:
        v = np.asarray(v, dtype=np.float32)
        if v.ndim == 2:          # pooling "none": one vector per token
            v = v.mean(axis=0)
        rows.append(v)
    out = np.stack(rows)
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return out / norms


def encode_jpeg(image: Image.Image | np.ndarray, max_side: int | None = None) -> str:
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    image = image.convert('RGB')
    if max_side and max(image.size) > max_side:
        image = image.copy()
        image.thumbnail((max_side, max_side), Image.BICUBIC)
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', quality=JPEG_QUALITY)
    return base64.b64encode(buffer.getvalue()).decode('ascii')


class EmbeddingApi:
    def __init__(self, config: ApiConfig):
        if not config.url.strip():
            raise ApiError("No API URL in the plugin settings")
        self.config = config
        self.root = api_root(config.url)
        self.session = requests.Session()
        if config.key.strip():
            self.session.headers['Authorization'] = f'Bearer {config.key.strip()}'
        self._format = None if config.format == ApiFormat.auto else config.format
        self._marker = None
        self._lock = threading.Lock()

    def _request(self, method: str, path: str, **kwargs):
        try:
            response = self.session.request(method, self.root + path, timeout=self.config.timeout, **kwargs)
        except requests.RequestException as e:
            raise ApiError(f"Cannot reach {self.root}: {e}") from e
        if response.status_code >= 400:
            raise ApiError(f"{method} {path}: HTTP {response.status_code}: {_error_message(response)}")
        try:
            return response.json()
        except ValueError:
            raise ApiError(f"{method} {path}: the response is not JSON") from None

    def _props(self) -> dict | None:
        try:
            props = self._request('GET', '/props')
        except ApiError:
            return None
        return props if isinstance(props, dict) else None

    @property
    def format(self) -> ApiFormat:
        with self._lock:
            if self._format is None:
                props = self._props()
                is_llamacpp = bool(props) and any(k in props for k in LLAMACPP_PROPS)
                self._format = ApiFormat.llamacpp if is_llamacpp else ApiFormat.vllm
            return self._format

    def _media_marker(self, refresh: bool = False) -> str:
        """llama-server can randomize its marker at each start, e.g. when Studio reloads the model."""
        with self._lock:
            if refresh or not self._marker:
                self._marker = (self._props() or {}).get('media_marker')
            return self._marker or DEFAULT_MEDIA_MARKER

    def models(self) -> list[str]:
        """Loaded models first, then embedding ones: servers like Studio also list chat models."""
        body = self._request('GET', '/v1/models')
        data = body.get('data', []) if isinstance(body, dict) else []
        models = [m for m in data if isinstance(m, dict) and m.get('id')]
        models.sort(key=lambda m: (not m.get('loaded', False), 'embed' not in m['id'].lower()))
        return [m['id'] for m in models]

    def _embeddings(self, payload: dict) -> np.ndarray:
        body = self._request('POST', '/v1/embeddings', json={**payload, 'encoding_format': 'float'})
        items = body.get('data') if isinstance(body, dict) else body
        if not isinstance(items, list) or not items:
            raise ApiError("/v1/embeddings: no embedding in the response")
        items = sorted(items, key=lambda d: d.get('index', 0))
        return _normalize([d['embedding'] for d in items])

    def embed_texts(self, texts: list[str], model: str) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vectors = self._embeddings({'model': model, 'input': list(texts)})
        if len(vectors) != len(texts):
            raise ApiError(f"/v1/embeddings: {len(vectors)} vectors for {len(texts)} texts")
        return vectors

    def _embed_image_chunk(self, images_b64: list[str], model: str) -> np.ndarray:
        if self.format == ApiFormat.llamacpp:
            marker = self._media_marker()
            try:
                vectors = self._llamacpp_images(images_b64, model, marker)
            except ApiError:
                if self._media_marker(refresh=True) == marker:
                    raise
                vectors = self._llamacpp_images(images_b64, model, self._media_marker())
        else:
            vectors = np.concatenate([self._embeddings({'model': model, 'messages': [{
                'role': 'user',
                'content': [{'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{b}'}}],
            }]}) for b in images_b64])
        if len(vectors) != len(images_b64):
            raise ApiError(f"/v1/embeddings: {len(vectors)} vectors for {len(images_b64)} images")
        return vectors

    def _llamacpp_images(self, images_b64: list[str], model: str, marker: str) -> np.ndarray:
        items = [{'prompt_string': marker, 'multimodal_data': [b]} for b in images_b64]
        return self._embeddings({'model': model, 'input': items})

    def embed_images(self, images_b64: list[str], model: str) -> np.ndarray:
        """Requests of `batch_size` images (one for vLLM), `parallel_requests` at a time."""
        size = max(1, self.config.batch_size) if self.format == ApiFormat.llamacpp else 1
        chunks = [images_b64[i:i + size] for i in range(0, len(images_b64), size)]
        workers = min(max(1, self.config.parallel_requests), len(chunks))
        if workers <= 1:
            return np.concatenate([self._embed_image_chunk(c, model) for c in chunks])
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='panopticml-api') as pool:
            return np.concatenate(list(pool.map(lambda c: self._embed_image_chunk(c, model), chunks)))


def query_prompt(model: str) -> str:
    """Model-card prefix of search queries; images take none."""
    if 'embeddinggemma' in model.lower():
        return "task: search result | query: "
    return ''


def default_max_text_sim(model: str) -> float:
    """Text-image cosine that maps to a score of 1 in text search (see search_by_text)."""
    return 0.75 if 'embeddinggemma' in model.lower() else 1.0


def check_api(config: ApiConfig, model: str = '') -> str:
    """Embed a text and an image; the summary of what the server answered."""
    t0 = time.perf_counter()
    api = EmbeddingApi(config)
    models = api.models()
    model = model or (models[0] if models else '')
    api_format = api.format
    text = api.embed_texts(['a photo of a cat'], model)
    probe = np.zeros((64, 64, 3), dtype=np.uint8)
    probe[:, :, 0] = np.linspace(0, 255, 64, dtype=np.uint8)
    image = api.embed_images([encode_jpeg(probe)], model)
    if text.shape[1] != image.shape[1]:
        raise ApiError(f"text vectors have {text.shape[1]} dimensions, image vectors {image.shape[1]}")
    return (f"{api_format.value} API at {api.root}, model {model or '?'}: "
            f"{image.shape[1]}-d vectors for texts and images ({time.perf_counter() - t0:.1f}s)")


class ApiTransformer:
    """Same interface as compute.transformer.Transformer, computed by the API server."""
    device = 'api'
    high_resolution_size = None
    # aspect ratio kept: images are sent with their long side at `image_size`
    patch_sequence = True

    def __init__(self, model: str, config_provider: Callable[[], ApiConfig],
                 image_size: int = DEFAULT_IMAGE_SIZE):
        self.name = model
        self.model = model
        self.config_provider = config_provider
        self.image_size = image_size
        self.preprocess_size = image_size
        self.keep_ratio_side = image_size
        self.can_handle_text = True
        self._max_text_sim = default_max_text_sim(model)
        self.query_prompt = query_prompt(model)
        self.device_lock = threading.RLock()
        self.engines = None
        self._api: EmbeddingApi | None = None
        self._api_lock = threading.Lock()

    @property
    def api(self) -> EmbeddingApi:
        """Rebuilt when the plugin settings change."""
        config = self.config_provider()
        with self._api_lock:
            if self._api is None or self._api.config != config:
                self._api = EmbeddingApi(config)
            return self._api

    @property
    def batch_size(self) -> int:
        config = self.config_provider()
        return max(1, config.batch_size) * max(1, config.parallel_requests)

    @property
    def max_text_sim(self) -> float:
        return self._max_text_sim

    def to_vector(self, image: Image.Image) -> np.ndarray:
        return self.to_vectors_batch([image])[0]

    def to_vectors_batch(self, images) -> np.ndarray:
        return self.api.embed_images([encode_jpeg(i, self.image_size) for i in images], self.model)

    def forward_from_arrays(self, arrays: list[np.ndarray]) -> np.ndarray:
        return self.to_vectors_batch(arrays)

    def get_text_vectors(self, texts: list[str]) -> np.ndarray:
        return self.api.embed_texts([self.query_prompt + t for t in texts], self.model)

    def to_text_vector(self, text: str) -> np.ndarray:
        return self.get_text_vectors([text])[0]
