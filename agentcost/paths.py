"""Repository paths. Override the cache or results location with environment variables."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_LIST = os.path.join(ROOT, 'data', 'runs.txt')
CACHE = os.environ.get('AGENTCOST_CACHE', os.path.join(ROOT, 'cache'))
RESULTS = os.environ.get('AGENTCOST_RESULTS', os.path.join(ROOT, 'results'))
RAW = os.path.join(CACHE, 'raw')    # encrypted HAL zips (downloaded)
ROWS = os.path.join(CACHE, 'rows')  # one CSV per run, one row per model call
RUNS = os.path.join(CACHE, 'runs')  # one JSON per run with accuracy and cost


def ensure():
    for d in (RAW, ROWS, RUNS, RESULTS):
        os.makedirs(d, exist_ok=True)


def read_run_list(path=RUN_LIST):
    with open(path, encoding='utf8') as f:
        return [l.strip() for l in f if l.strip() and not l.startswith('#')]
