"""Download, decrypt (in memory) and flatten HAL traces.

For each run this writes
  cache/rows/<run>.csv   one row per leaf model call (token usage, timing, task id)
  cache/runs/<run>.json  run metadata (accuracy, cost, task outcomes)

Decryption follows HAL's published scheme: PBKDF2-HMAC-SHA256 (480k iterations) + Fernet.
"""
import base64, csv, json, os, zipfile

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

from . import paths

REPO = 'agent-evals/hal_traces'
HAL_PASSWORD = b'hal1234'  # public; published with the HAL traces
COLUMNS = ['task_id', 'started_at', 'ended_at', 'model', 'op', 'prompt', 'completion',
           'cache_read', 'cache_write', 'reasoning', 'n_messages', 'call_id', 'parent_id']


def decrypt_zip(path):
    with zipfile.ZipFile(path) as zf:
        payload = json.loads(zf.read(zf.namelist()[0]))
    salt = base64.b64decode(payload['salt'])
    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=480000)
    key = base64.urlsafe_b64encode(kdf.derive(HAL_PASSWORD))
    return json.loads(Fernet(key).decrypt(base64.b64decode(payload['encrypted_data'])))


def _first(d, *keys, default=None):
    for k in keys:
        if isinstance(d, dict) and d.get(k) is not None:
            return d[k]
    return default


def norm_usage(u):
    """(prompt_total, completion, cache_read, cache_write, reasoning) from OpenAI- or Anthropic-style usage."""
    if not isinstance(u, dict):
        return None
    pt = _first(u, 'prompt_tokens')
    ct = _first(u, 'completion_tokens', 'output_tokens')
    cr = _first(u, 'cache_read_input_tokens', default=0) or 0
    cw = _first(u, 'cache_creation_input_tokens', default=0) or 0
    det = _first(u, 'prompt_tokens_details', default={}) or {}
    if isinstance(det, dict) and det.get('cached_tokens'):
        cr = max(cr, det['cached_tokens'])
    if pt is None:
        it = _first(u, 'input_tokens')
        if it is None:
            return None
        pt = it + cr + cw  # Anthropic: input_tokens excludes cache reads and writes
    cdet = _first(u, 'completion_tokens_details', default={}) or {}
    rs = (cdet.get('reasoning_tokens') if isinstance(cdet, dict) else 0) or 0
    return int(pt or 0), int(ct or 0), int(cr or 0), int(cw or 0), int(rs or 0)


def call_usage(c):
    out = c.get('output')
    model, u = None, None
    if isinstance(out, dict):
        u, model = out.get('usage'), out.get('model')
    nu = norm_usage(u)
    if nu is None:
        su = _first(c.get('summary') or {}, 'usage', default={}) or {}
        if isinstance(su, dict) and len(su) == 1:
            model, u = next(iter(su.items()))
            nu = norm_usage(u)
    return model, nu


def accuracy_of(res):
    """HAL stores accuracy under 'accuracy'; AssistantBench uses 'average_score'."""
    for k in ('accuracy', 'average_score'):
        if res.get(k) is not None:
            return res[k]
    return None


def process(fname, force=False):
    from huggingface_hub import hf_hub_download
    run = fname.replace('_UPLOAD.zip', '')
    meta_path = os.path.join(paths.RUNS, run + '.json')
    if os.path.exists(meta_path) and not force:
        return 'cached'
    zpath = os.path.join(paths.RAW, fname)
    if not os.path.exists(zpath):
        zpath = hf_hub_download(REPO, fname, repo_type='dataset', local_dir=paths.RAW)
    d = decrypt_zip(zpath)

    calls = d.get('raw_logging_results') or []
    usage = [(c, m, nu) for c in calls for m, nu in [call_usage(c)] if nu and (nu[0] + nu[1]) > 0]
    ids = {c['id'] for c, _, _ in usage}
    parents = {c.get('parent_id') for c, _, _ in usage}
    n = 0
    with open(os.path.join(paths.ROWS, run + '.csv'), 'w', newline='', encoding='utf8') as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for c, model, nu in usage:
            if c['id'] in parents and c['id'] in ids:
                continue  # wrapper whose usage is also logged by a child call
            tid = c.get('weave_task_id') or _first(c.get('attributes') or {}, 'weave_task_id')
            msgs = (c.get('inputs') or {}).get('messages')
            op = (c.get('op_name') or '').split('/op/')[-1].split(':')[0]
            w.writerow([tid, c.get('started_at'), c.get('ended_at'), model, op, *nu,
                        len(msgs) if isinstance(msgs, list) else '', c['id'], c.get('parent_id')])
            n += 1

    res = d.get('results') or {}
    meta = {'run': run, 'file': fname, 'config': d.get('config'),
            'accuracy': accuracy_of(res),
            'total_cost': d.get('total_cost', res.get('total_cost')),
            'successful_tasks': res.get('successful_tasks'), 'failed_tasks': res.get('failed_tasks'),
            'total_usage': d.get('total_usage'),
            'n_logged_calls': len(calls), 'n_leaf_usage_calls': n}
    with open(meta_path, 'w', encoding='utf8') as f:
        json.dump(meta, f, default=str)
    return f'{n} calls, accuracy={meta["accuracy"]}, cost={meta["total_cost"]}'


def main(run_files):
    paths.ensure()
    failed = []
    for i, fn in enumerate(run_files, 1):
        try:
            print(f'[{i}/{len(run_files)}] {fn[:70]} -> {process(fn)}', flush=True)
        except Exception as e:  # keep going; report at the end
            print(f'[{i}/{len(run_files)}] {fn[:70]} -> FAILED {e!r}', flush=True)
            failed.append(fn)
    if failed:
        raise SystemExit(f'{len(failed)} run(s) failed: {failed}')
