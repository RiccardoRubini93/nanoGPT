"""
A small local web page to try your trained models: generation with per-token probabilities,
next-token distribution, two models side by side. A second page (/data) shows the training and
validation data of every data/<name>/ folder: statistics and the documents one by one.

Only the Python standard library (http.server) on top of experiments/lm.py, no extra dependencies.
It listens on localhost only.

usage (from the repo root):
$ python experiments/webui/server.py                       # every out-*/ckpt.pt found in the repo
$ python experiments/webui/server.py --models out-yoda,out-tinystories-gcp --port 8000
then open http://localhost:8000
"""
import os
import sys
import json
import glob
import argparse
import itertools
import threading
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlsplit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)) # experiments/, for lm.py
import lm as L
import dataset_view as DV

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--models', default=None, help="comma separated checkpoint folders (default: every out-*/ with a ckpt.pt)")
parser.add_argument('--port', type=int, default=8000)
parser.add_argument('--device', default=None, help="cpu, mps or cuda (default: the best available)")
args = parser.parse_args()

if args.models:
    MODEL_DIRS = [d.strip() for d in args.models.split(',') if d.strip()]
else:
    MODEL_DIRS = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(L.REPO, 'out-*', 'ckpt.pt')))
MODELS = {os.path.basename(os.path.normpath(d)): d for d in MODEL_DIRS}

loaded = {}               # name -> LM, loaded on first use
lock = threading.Lock()   # one request at a time on the model (the GPU is shared)
splits = {}               # (dataset, split) -> DatasetSplit, indexed on first use (TinyStories train: ~3s)
data_lock = threading.Lock()


def get_split(name, split):
    with data_lock:
        if (name, split) not in splits:
            print(f"indicizzo data/{name}/{split}.bin ...")
            splits[(name, split)] = DV.DatasetSplit(name, split)
        return splits[(name, split)]


def get_model(name):
    if name not in MODELS:
        raise ValueError(f"modello sconosciuto: {name}")
    if name not in loaded:
        print(f"carico {name} da {MODELS[name]} ...")
        loaded[name] = L.load('resume', out_dir=MODELS[name], device=args.device)
    return loaded[name]


def model_info(name):
    """Name, folder and a few facts from the checkpoint (read once the model is loaded)."""
    info = dict(name=name, out_dir=MODELS[name], loaded=name in loaded)
    if name in loaded:
        info.update(block_size=loaded[name].block_size, device=loaded[name].device)
    return info


class Handler(BaseHTTPRequestHandler):

    def send_json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_page(self, filename):
        with open(os.path.join(HERE, filename), 'rb') as f:
            body = f.read()
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path).path # without ?query, e.g. /data?dataset=yoda -> /data
        if path in ('/', '/index.html'):
            self.send_page('index.html')
        elif path in ('/data', '/data.html'):
            self.send_page('data.html')
        elif path == '/api/models':
            self.send_json([model_info(n) for n in MODELS])
        elif path == '/api/datasets':
            self.send_json(DV.list_datasets())
        else:
            self.send_json({'error': 'not found'}, 404)

    def do_POST(self):
        try:
            length = int(self.headers.get('Content-Length', 0))
            req = json.loads(self.rfile.read(length) or b'{}')
            if self.path == '/api/next':
                self.api_next(req)
            elif self.path == '/api/generate':
                self.api_generate(req)
            elif self.path == '/api/dataset/stats':
                self.send_json(get_split(req['dataset'], req['split']).stats())
            elif self.path == '/api/dataset/doc':
                ds = get_split(req['dataset'], req['split'])
                index = int(req['index']) % len(ds) if req.get('wrap') else int(req['index'])
                self.send_json(ds.document(index))
            else:
                self.send_json({'error': 'not found'}, 404)
        except ValueError as e: # bad input: unknown model, prompt too long, ...
            self.send_json({'error': str(e)}, 400)

    def api_next(self, req):
        """Top tokens after the prompt, plus the prompt split into tokens."""
        with lock:
            lm = get_model(req['model'])
            ids = lm.prompt_ids(req.get('prompt', ''))
            rows, probs = lm.next_token(ids, top_k=int(req.get('top_k', 10)))
            entropy = L.entropy_bits(probs)
        self.send_json(dict(model=model_info(req['model']), prompt_tokens=[lm.token_text(i) for i in ids],
                            entropy_bits=entropy, tokens=rows))

    def api_generate(self, req):
        """Streams one JSON line per generated token (newline-delimited JSON), then a final 'done' line."""
        with lock:
            lm = get_model(req['model'])
            seed = req.get('seed')
            steps = lm.generate(req.get('prompt', ''),
                                max_new_tokens=min(int(req.get('max_new_tokens', 60)), 500),
                                temperature=float(req.get('temperature', 0.8)),
                                top_k=int(req.get('top_k', 200)) or None,
                                seed=int(seed) if seed not in (None, '') else None,
                                stop_at_eot=bool(req.get('stop_at_eot', True)))
            first = next(steps, None) # errors (e.g. prompt too long) happen here, before the 200 is sent
            self.send_response(200)
            self.send_header('Content-Type', 'application/x-ndjson; charset=utf-8')
            self.end_headers()
            try:
                for step in itertools.chain([first] if first else [], steps):
                    self.wfile.write((json.dumps(step) + '\n').encode())
                    self.wfile.flush()
                self.wfile.write((json.dumps({'done': True}) + '\n').encode())
            except (BrokenPipeError, ConnectionResetError):
                pass # the page stopped reading (e.g. a new request): stop generating

    def log_message(self, fmt, *a):
        pass # keep the terminal quiet


if __name__ == '__main__':
    if not MODELS:
        sys.exit("nessun checkpoint trovato (out-*/ckpt.pt): indica le cartelle con --models=...")
    print("modelli disponibili:", ", ".join(f"{n} ({d})" for n, d in MODELS.items()))
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print(f"apri http://localhost:{args.port}  (Ctrl+C per fermare)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
