"""Embedding API vector types (compute/api_embedder), against a fake llama.cpp / vLLM server.

Set PANOPTICML_TEST_API_URL (and PANOPTICML_TEST_API_KEY) to also check a real server.
"""
import base64
import hashlib
import io
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch  # noqa: F401  before faiss, see panopticml/compute/__init__.py
from PIL import Image

from panopticml.compute.api_embedder import (
    ApiConfig, ApiError, ApiFormat, ApiTransformer, EmbeddingApi, api_root, check_api, encode_jpeg,
)
from panopticml.compute.transformer import TransformerManager
from panopticml.compute_vector_task import ComputeVectorsTask
from panopticml.panoptic_ml import PanopticML, PluginParams
from tests.test_engines import FakeProject

MARKER = '<__media_random__>'
MODEL = 'org/embeddinggemma-2-GGUF'
KEY = 'secret'
RESOURCES = os.path.join(os.path.dirname(__file__), 'resources')


def _image_vector(b64: str) -> list[float]:
    """Mean colour: images of different colours get different directions."""
    pixels = np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert('RGB'), dtype=np.float32)
    return [*(pixels.reshape(-1, 3).mean(0) + 1).tolist(), 0.0]


def _text_vector(text: str) -> list[float]:
    return [float(b) + 1 for b in hashlib.sha1(text.encode()).digest()[:3]] + [5.0]


class FakeServer:
    def __init__(self, kind: str):
        self.kind, self.requests, self.answered = kind, [], []
        self.marker, self.loaded = MARKER, kind != 'studio'
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.headers.get('Authorization') != f'Bearer {KEY}':
                    return self._send(401, {'error': {'message': 'Invalid API Key'}})
                if self.path == '/props' and server.kind == 'llamacpp':
                    return self._send(200, {'media_marker': server.marker, 'default_generation_settings': {}})
                if self.path == '/props' and server.kind == 'studio':
                    # Unsloth Studio: the llama-server props only once a model is loaded
                    props = {'build_info': 'unsloth-studio'}
                    return self._send(200, {**props, 'media_marker': server.marker} if server.loaded else props)
                if self.path == '/v1/models':
                    models = [{'id': MODEL}] if server.kind != 'studio' else [
                        {'id': 'org/Chat-GGUF', 'loaded': False}, {'id': MODEL, 'loaded': False}]
                    return self._send(200, {'object': 'list', 'data': models})
                self._send(404, {'detail': 'Not Found'})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                server.requests.append(body)
                if self.headers.get('Authorization') != f'Bearer {KEY}':
                    return self._send(401, {'error': {'message': 'Invalid API Key'}})
                if self.path != '/v1/embeddings':
                    return self._send(404, {'detail': 'Not Found'})
                server.loaded = True     # Studio model auto-switch
                if 'messages' in body and server.kind == 'vllm':
                    url = body['messages'][0]['content'][0]['image_url']['url']
                    vectors = [_image_vector(url.split(',', 1)[1])]
                else:
                    vectors = []
                    for item in body['input']:
                        if isinstance(item, str):
                            vectors.append(_text_vector(item))
                        elif server.kind != 'vllm' and item.get('prompt_string') == server.marker:
                            vectors.append(_image_vector(item['multimodal_data'][0]))
                        else:
                            return self._send(500, {'error': {'message': 'Failed to tokenize prompt'}})
                server.answered.append(body)
                data = [{'index': i, 'embedding': v} for i, v in enumerate(vectors)]
                self._send(200, {'object': 'list', 'data': data[::-1]})   # out of order on purpose

        self.httpd = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.url = f'http://127.0.0.1:{self.httpd.server_port}'
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def image_requests(self) -> list[dict]:
        return [r for r in self.answered if 'messages' in r or any(not isinstance(i, str) for i in r['input'])]


@pytest.fixture(params=['llamacpp', 'studio', 'vllm'])
def server(request):
    s = FakeServer(request.param)
    yield s
    s.httpd.shutdown()


def _config(server, **kwargs) -> ApiConfig:
    return ApiConfig(url=server.url + '/v1', key=KEY, **{'batch_size': 3, 'parallel_requests': 2, **kwargs})


def _colours(n: int) -> list[np.ndarray]:
    return [np.full((40, 60, 3), (30 * i, 255 - 30 * i, 100), dtype=np.uint8) for i in range(n)]


@pytest.mark.parametrize("url", ['http://h:1', 'http://h:1/', 'http://h:1/v1', 'http://h:1/v1/embeddings',
                                 'http://h:1/embeddings'])
def test_api_root(url):
    assert api_root(url) == 'http://h:1'


def test_detects_the_server_format(server):
    api = EmbeddingApi(_config(server))
    assert api.format == (ApiFormat.vllm if server.kind == 'vllm' else ApiFormat.llamacpp)
    assert api.models()[0] == MODEL


def test_image_vectors_keep_the_input_order(server):
    arrays = _colours(7)
    t = ApiTransformer(MODEL, lambda: _config(server))
    vectors = t.forward_from_arrays(arrays)
    expected = np.asarray([_image_vector(encode_jpeg(a)) for a in arrays])
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    assert vectors.shape == (7, 4)
    np.testing.assert_allclose(vectors, expected, atol=1e-5)
    sizes = sorted(len(r.get('input', [None])) for r in server.image_requests())
    assert sizes == ([1] * 7 if server.kind == 'vllm' else [1, 3, 3])


def test_text_vectors_get_the_model_query_prompt(server):
    t = ApiTransformer(MODEL, lambda: _config(server))
    vectors = t.get_text_vectors(['a cat', 'a dog'])
    assert vectors.shape == (2, 4)
    assert server.requests[-1]['input'] == ['task: search result | query: a cat',
                                            'task: search result | query: a dog']
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)
    assert t.max_text_sim == 0.75


def test_images_are_sent_at_image_size_with_their_ratio(server):
    t = ApiTransformer(MODEL, lambda: _config(server), image_size=32)
    t.to_vector(Image.new('RGB', (200, 100), (200, 10, 10)))
    request = server.image_requests()[-1]
    b64 = (request['messages'][0]['content'][0]['image_url']['url'].split(',', 1)[1] if server.kind == 'vllm'
           else request['input'][0]['multimodal_data'][0])
    assert Image.open(io.BytesIO(base64.b64decode(b64))).size == (32, 16)


def test_errors_carry_the_server_message(server):
    with pytest.raises(ApiError, match='Invalid API Key'):
        EmbeddingApi(ApiConfig(url=server.url, key='wrong')).models()
    with pytest.raises(ApiError, match='Cannot reach'):
        EmbeddingApi(ApiConfig(url='http://127.0.0.1:9')).models()
    with pytest.raises(ApiError, match='No API URL'):
        EmbeddingApi(ApiConfig(url=' '))


def test_new_media_marker_after_a_server_restart(server):
    if server.kind == 'vllm':
        pytest.skip("llama.cpp marker")
    t = ApiTransformer(MODEL, lambda: _config(server))
    t.forward_from_arrays(_colours(2))
    server.marker = '<__media_new__>'
    assert t.forward_from_arrays(_colours(2)).shape == (2, 4)
    assert server.image_requests()[-1]['input'][0]['prompt_string'] == '<__media_new__>'


def test_wrong_format_fails_on_the_server(server):
    other = ApiFormat.llamacpp if server.kind == 'vllm' else ApiFormat.vllm
    with pytest.raises(ApiError):
        EmbeddingApi(_config(server, format=other)).embed_images([encode_jpeg(_colours(1)[0])], MODEL)


def test_check_api(server):
    message = check_api(_config(server))
    assert MODEL in message and '4-d' in message


def test_compute_task_with_the_api(server):
    """The real task pipeline (engines included) on an API vector type."""
    manager = TransformerManager(api_config=lambda: _config(server))
    vec_type = SimpleNamespace(id=1, params={'model': MODEL, 'api': True, 'image_size': 64,
                                             'keep_ratio': True, 'greyscale': False})
    project = FakeProject(10)
    plugin = SimpleNamespace(project=project, rebuild_index=lambda vt: None,
                             params=SimpleNamespace(neural_engine=True), transformers=manager)
    task = ComputeVectorsTask(plugin, vec_type, [SimpleNamespace(sha1=s) for s in project.images])
    task.start()
    assert task.state.failed == 0
    assert set(project.vectors) == set(project.images)
    for sha1, vector in project.vectors.items():
        expected = np.asarray(_image_vector(encode_jpeg(Image.open(io.BytesIO(project.images[sha1])))))
        np.testing.assert_allclose(vector, expected / np.linalg.norm(expected), atol=1e-2)


def _plugin(tmp_path, server=None, enabled=True) -> PanopticML:
    project = MagicMock(base_path=tmp_path)
    project.upsert_vector_type.side_effect = lambda vt: vt
    plugin = PanopticML('PanopticML', project, '')
    plugin.params = PluginParams(api_enabled=enabled, api_url=server.url if server else '', api_key=KEY)
    return plugin


def test_plugin_actions(tmp_path, server):
    plugin = _plugin(tmp_path, server)
    res = plugin.test_api(None)
    assert res.notifs[0].type.value == 'info', res.notifs[0].message

    res = plugin.create_api_vector_type(None, image_size=512)
    assert res.value['params'] == {'model': MODEL, 'api': True, 'image_size': 512,
                                   'greyscale': False, 'keep_ratio': True}
    vec_type = SimpleNamespace(id=7, params=res.value['params'])
    assert plugin.transformers.get(vec_type).forward_from_arrays(_colours(2)).shape == (2, 4)


def test_plugin_refuses_the_api_when_disabled(tmp_path, server):
    plugin = _plugin(tmp_path, server, enabled=False)
    assert plugin.create_api_vector_type(None).notifs[0].name == 'EmbeddingApiDisabled'
    vec_type = SimpleNamespace(id=7, params={'model': MODEL, 'api': True})
    assert plugin.compute_vectors(SimpleNamespace(instance_ids=None), vec_type).notifs[0].name == 'EmbeddingApiDisabled'
    with pytest.raises(ApiError, match='Enable the embedding API'):
        plugin.transformers.get(vec_type).get_text_vectors(['a cat'])
    # the test button works before the API is enabled
    assert plugin.test_api(None).notifs[0].type.value == 'info'


def test_plugin_test_reports_errors(tmp_path):
    res = _plugin(tmp_path).test_api(None)
    assert res.notifs[0].type.value == 'error' and 'No API URL' in res.notifs[0].message


@pytest.mark.skipif(not os.environ.get('PANOPTICML_TEST_API_URL'), reason="PANOPTICML_TEST_API_URL not set")
def test_real_server():
    """Text-image search on a real server, with the photos of tests/resources."""
    config = ApiConfig(url=os.environ['PANOPTICML_TEST_API_URL'], key=os.environ.get('PANOPTICML_TEST_API_KEY', ''))
    print('\n' + check_api(config))
    model = EmbeddingApi(config).models()[0]
    t = ApiTransformer(model, lambda: config)
    names = ['chat.png', 'dog.jpg', 'spider.jpg']
    images = [Image.open(os.path.join(RESOURCES, n)) for n in names]
    batch = t.to_vectors_batch(images)
    one_by_one = np.stack([t.to_vector(i) for i in images])
    assert np.min((batch * one_by_one).sum(1)) > 0.999
    texts = t.get_text_vectors(['a photo of a cat', 'a photo of a dog', 'a photo of a spider'])
    sims = texts @ batch.T
    print(np.round(sims, 3))
    assert (sims.argmax(1) == np.arange(3)).all()
