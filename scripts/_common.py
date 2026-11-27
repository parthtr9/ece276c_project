import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("OMP_NUM_THREADS", "1")
DATA = os.path.join(ROOT, "data"); MODELS = os.path.join(ROOT, "models"); RESULTS = os.path.join(ROOT, "results")
for d in (DATA, MODELS, RESULTS):
    os.makedirs(d, exist_ok=True)
