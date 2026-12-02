"""Compare cluster_by_tags variants against the tags already set in a Panoptic project.

    PYTHONPATH=../Panoptic/panoptic_back python tests/cluster_by_tags_benchmark.py \
        ~/PanopticDemo/Projets/Peintures --property genre --vec-type 2 --exclude "Unknown Genre"

Reads data.db / media.db read-only, encodes the tag texts with the vector type's model,
then scores every (text variant x scoring method) pair on the images that carry the tag.
"""
import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import torch  # noqa: F401  before faiss, see panopticml/compute/__init__.py

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TEMPLATES = [
    "a photo of {}.", "an image of {}.", "a picture of {}.", "a painting of {}.",
    "a drawing of {}.", "a close-up photo of {}.", "a cropped photo of {}.", "art showing {}.",
]
BACKGROUND = ["a photo.", "an image.", "a picture.", "a scan of a document."]


def _ro(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def load_project(folder: Path, prop: str, vec_type: int | None, exclude: set[str]):
    data = _ro(folder / 'data.db')
    rows = data.execute("SELECT id, name, dtype, tag_list_id FROM properties "
                        "WHERE operation != -1 AND (name = ? OR CAST(id AS TEXT) = ?)", (prop, prop)).fetchall()
    if not rows or rows[0][2] not in ('tag', 'multi_tags'):
        raise SystemExit(f"no tag / multi_tags property named {prop!r}")
    prop_id, prop_name, dtype, list_id = rows[0]

    tags = [(i, v) for i, v in data.execute(
        "SELECT id, value FROM tags WHERE list_id = ? AND operation != -1 ORDER BY id", (list_id,))
        if v not in exclude]
    tag_index = {tid: k for k, (tid, _) in enumerate(tags)}

    gt: dict[str, set[int]] = {}
    for sha1, tid in data.execute("SELECT sha1, tag_id FROM sha1_tag_values "
                                  "WHERE property_id = ? AND operation != -1", (prop_id,)):
        if tid in tag_index:
            gt.setdefault(sha1, set()).add(tag_index[tid])
    for sha1, tid in data.execute(
            "SELECT i.sha1, v.tag_id FROM instance_tag_values v JOIN instances i ON i.id = v.instance_id "
            "WHERE v.property_id = ? AND v.operation != -1", (prop_id,)):
        if tid in tag_index:
            gt.setdefault(sha1, set()).add(tag_index[tid])

    media = _ro(folder / 'media.db')
    types = {i: json.loads(p) for i, p in media.execute("SELECT id, params FROM vector_types")}
    if vec_type is None:
        vec_type = next(iter(types))
    model = types[vec_type]['model']
    vecs = {s: np.frombuffer(d, dtype=np.float32) for s, d in
            media.execute("SELECT sha1, data FROM vectors WHERE type_id = ?", (vec_type,))}

    sha1s = [s for s in gt if s in vecs]
    X = np.stack([vecs[s] for s in sha1s])
    return dict(prop=prop_name, dtype=dtype, tags=[v for _, v in tags], model=model,
                X=_norm(X), gt=[gt[s] for s in sha1s])


def _norm(m: np.ndarray) -> np.ndarray:
    return m / np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-12)


def encode_texts(model: str, tags: list[str]) -> dict[str, np.ndarray]:
    from panopticml.compute.transformer import get_transformer
    t = get_transformer(model)
    if not t.can_handle_text:
        raise SystemExit(f"{model} has no text encoder")
    enc = lambda texts: _norm(np.asarray(t.get_text_vectors(texts), dtype=np.float32))
    ens = np.stack([enc([tpl.format(tag) for tpl in TEMPLATES]).mean(0) for tag in tags])
    return {
        'bare': enc(tags),
        'lower': enc([tag.lower() for tag in tags]),
        'photo': enc([f"a photo of {tag}." for tag in tags]),
        'ensemble': _norm(ens),
        '_background': _norm(enc(BACKGROUND).mean(0, keepdims=True)),
    }


# ---------------------------------------------------------------------------
# Scoring methods: (X images NxD, T texts KxD) -> scores NxK
# ---------------------------------------------------------------------------

def _zs(m: np.ndarray) -> np.ndarray:
    return (m - m.mean()) / (m.std() + 1e-12)


def s_cos(X, T, **_):
    return X @ T.T


def s_center_img(X, T, **_):
    return _norm(X - X.mean(0)) @ T.T


def s_csls(X, T, k=10, **_):
    S = X @ T.T
    r_t = np.sort(S, axis=0)[-min(k, len(S)):].mean(0)
    return S - r_t


def s_zcol(X, T, **_):
    S = X @ T.T
    return (S - S.mean(0)) / (S.std(0) + 1e-12)


def _prototypes(X, S, top):
    pred = S.argmax(1)
    conf = S.max(1)
    C = np.zeros((S.shape[1], X.shape[1]), dtype=np.float32)
    for k in range(S.shape[1]):
        idx = np.flatnonzero(pred == k)
        if len(idx):
            C[k] = X[idx[np.argsort(-conf[idx])[:top]]].mean(0)
    return _norm(C)


def s_refine(X, T, alpha=0.5, iters=2, base=s_csls, **kw):
    S_text = base(X, T, **kw)
    S = S_text
    top = max(5, len(X) // (4 * len(T)))
    for _ in range(iters):
        S = alpha * _zs(S_text) + (1 - alpha) * _zs(X @ _prototypes(X, S, top).T)
    return S


def s_fewshot(X, T, shots_X=None, shots_y=None, alpha=0.5, **kw):
    S_text = s_csls(X, T, **kw)
    C = np.zeros_like(T)
    for k in range(len(T)):
        if (shots_y == k).any():
            C[k] = shots_X[shots_y == k].mean(0)
    has = np.linalg.norm(C, axis=1) > 0
    S_img = np.where(has, X @ _norm(C).T, np.nan)
    S_img = np.where(has, _zs(np.nan_to_num(S_img, nan=np.nanmean(S_img))), 0)
    return alpha * _zs(S_text) + (1 - alpha) * S_img


METHODS = {
    'cos (current)': s_cos,
    'center images': s_center_img,
    'csls k=10': s_csls,
    'z-score per tag': s_zcol,
    'csls + refine': s_refine,
}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def evaluate(S: np.ndarray, gt: list[set[int]], K: int) -> dict:
    pred = S.argmax(1)
    ok = np.array([p in g for p, g in zip(pred, gt)])
    f1s = []
    for k in range(K):
        member = np.array([k in g for g in gt])
        if not member.any():
            continue
        tp = (ok & (pred == k)).sum()
        fp = ((pred == k) & ~member).sum()
        fn = (member & (pred != k)).sum()
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    srt = np.sort(S, axis=1)
    out = {'acc': ok.mean(), 'macro-F1': float(np.mean(f1s))}
    for name, conf in (('max', srt[:, -1]), ('margin', srt[:, -1] - srt[:, -2])):
        keep = np.argsort(-conf)[:int(0.8 * len(S))]
        out[f'acc@80% ({name})'] = ok[keep].mean()
    out['used tags'] = len(np.unique(pred))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('project', type=Path)
    ap.add_argument('--property', required=True, help='tag property name or id')
    ap.add_argument('--vec-type', type=int, help='vector type id (default: first)')
    ap.add_argument('--exclude', action='append', default=[], help='tag value to drop (repeatable)')
    ap.add_argument('--max-images', type=int, default=20000)
    ap.add_argument('--shots', type=int, default=4, help='labelled images per tag for the few-shot row (0: off)')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    p = load_project(args.project, args.property, args.vec_type, set(args.exclude))
    rng = np.random.default_rng(args.seed)
    X, gt, K = p['X'], p['gt'], len(p['tags'])
    if len(X) > args.max_images:
        sel = rng.choice(len(X), args.max_images, replace=False)
        X, gt = X[sel], [gt[i] for i in sel]

    eval_mask = np.ones(len(X), bool)
    shots_X, shots_y = None, None
    if args.shots:
        shot_idx = []
        for k in range(K):
            members = np.flatnonzero([k in g for g in gt])
            shot_idx += list(rng.choice(members, min(args.shots, len(members)), replace=False))
        shot_idx = np.asarray(shot_idx, dtype=int)
        shots_X = X[shot_idx]
        shots_y = np.array([rng.choice(sorted(gt[i])) for i in shot_idx])
        eval_mask[shot_idx] = False

    counts = np.bincount([k for g in gt for k in g], minlength=K)
    print(f"{p['prop']} ({p['dtype']}), model {p['model']}: {len(X)} images, {K} tags, "
          f"{eval_mask.sum()} evaluated, majority-class acc {counts.max() / len(X):.3f}")
    print("tags:", ', '.join(p['tags']))

    texts = encode_texts(p['model'], p['tags'])
    Xe, gte = X[eval_mask], [g for g, m in zip(gt, eval_mask) if m]

    rows = []
    for tv in ('bare', 'lower', 'photo', 'ensemble'):
        T = texts[tv]
        for name, fn in METHODS.items():
            rows.append((tv, name, evaluate(fn(Xe, T), gte, K)))
        if args.shots:
            rows.append((tv, f'csls + {args.shots}-shot', evaluate(
                s_fewshot(Xe, T, shots_X=shots_X, shots_y=shots_y), gte, K)))
    bg = np.vstack([texts['ensemble'], texts['_background']])
    S_bg = Xe @ bg.T
    rejected = (S_bg.argmax(1) == K).mean()
    S_acc = S_bg[:, :K]
    kept = S_bg.argmax(1) != K
    acc_kept = np.mean([p in g for p, g, m in zip(S_acc.argmax(1), gte, kept) if m]) if kept.any() else float('nan')

    cols = list(rows[0][2])
    head = f"{'text':<9} {'method':<18} " + ' '.join(f'{c:>16}' for c in cols)
    print('\n' + head + '\n' + '-' * len(head))
    for tv, name, m in rows:
        print(f"{tv:<9} {name:<18} " + ' '.join(
            f"{m[c]:>16.3f}" if isinstance(m[c], float) else f"{m[c]:>16}" for c in cols))
    print(f"\nbackground class (ensemble + cos): rejects {rejected:.1%} of images, acc on kept {acc_kept:.3f}")


if __name__ == '__main__':
    main()
