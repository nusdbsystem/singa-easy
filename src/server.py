"""The web page with a trained network behind it: upload an image, or serve a request on the GPU.

    python -m src.server --run experiments/results/xray_wide        # then open http://localhost:8000

Serves the page in docs/ and an interface that answers in JSON. The body of the POST requests is an image file, for
/api/serve a JSON object.

  GET  /api/info                     slice rates, accuracy and time of the sub-models, device
  POST /api/diagnose                 class, probability and Grad-CAM heat map of every sub-model for a chest X-ray
  POST /api/lime?rate=0.5            the parts of the X-ray that speak for the predicted class (LIME)
  POST /api/detect                   objects in a picture with their boxes
  POST /api/serve {"images": 20000, "budget": 8, "method": "scheduler"}
                                     serve a request on the GPU; other methods: "image" or a slice rate

Several users can send requests at the same time. They wait in a queue, and the time in the queue counts (request_queue.py).

The server listens on this computer only. `--export` writes the recorded answers for the page without a server.
"""
import argparse
import base64
import csv
import io
import json
import time
from functools import cached_property, partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms as T

from .data import XRAY_CLASSES, XRAY_NORMALIZE, load_dataset, test_tensors
from .detect import Detector
from .explain import gradcam, heat_layer
from .explain.lime import lime_mask, outline
from .networks import load_run
from .request_queue import RequestQueue
from .scheduler import ImageScheduler
from .serve import Server
from .slicing import set_rate

ROOT = Path(__file__).resolve().parents[1]
PAGE, RESULTS = ROOT / "docs", ROOT / "experiments/results"
MAX_UPLOAD = 20 * 2**20
TITLES = {"xray_wide": "Wide slice rates", "xray_pretrained": "From ImageNet weights", "xray_paper": "Trained from scratch"}
CROP = T.Compose([T.Resize(256), T.CenterCrop(224)])                    # with TO_INPUT the same as in the tests
TO_INPUT = T.Compose([T.ToTensor(), XRAY_NORMALIZE])


def open_image(data):
    return ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")


def data_url(layer):
    """An RGBA array as a PNG that a page can show directly."""
    file = io.BytesIO()
    Image.fromarray(layer).quantize(64, Image.Quantize.FASTOCTREE).save(file, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(file.getvalue()).decode()


class Backend:
    """The answers of the interface, for one trained network."""

    def __init__(self, run, serving, device):
        self.model, self.state = load_run(run, device=device)
        self.name, self.device = run.name, torch.device(device)
        self.rates = self.state["config"]["rates"]
        info = serving / "info.json"
        self.measured = json.loads(info.read_text()) if info.exists() else None
        fastest = min(self.measured["wall_s"]) if self.measured else 0
        # the only thread that uses the network; requests are counted in mini-batches
        self.queue = RequestQueue(lambda work, budget: work(budget), seconds_per_image=fastest)

    @cached_property
    def detector(self):
        return Detector(self.device)

    @cached_property
    def server(self):
        """Loads the test images, before the time of the first request starts."""
        images, labels, _ = test_tensors(load_dataset(self.state["config"]["dataset"], "test"), workers=0)
        server = Server(self.model, images, labels, len(self.rates), self.measured["batch"])
        server.warm_up()
        return server

    @cached_property
    def by_image(self):
        return ImageScheduler(*self.server.calibrate(), self.measured["wall_s"])

    def info(self):
        return dict(run=self.name, rates=self.rates, classes=XRAY_CLASSES,
                    device=torch.cuda.get_device_name() if self.device.type == "cuda" else "CPU",
                    can_serve=self.device.type == "cuda" and self.measured is not None)

    def diagnose(self, image):
        x = TO_INPUT(CROP(image))[None].to(self.device)
        answers = []
        for index, rate in enumerate(self.rates):
            set_rate(self.model, index)
            with torch.inference_mode():
                probability = self.model(x).softmax(1)[0].tolist()
            best = int(np.argmax(probability))
            heat = gradcam(self.model, x)[0, 2::4, 2::4]                 # smooth, so a quarter of the points is enough
            answers.append(dict(rate=rate, label=XRAY_CLASSES[best], probability=round(probability[best], 4),
                                heat=data_url(heat_layer(heat))))
        return answers

    def lime(self, image, rate):
        set_rate(self.model, self.rates.index(rate))
        mask = lime_mask(self.model, np.asarray(CROP(image)), TO_INPUT, samples=400, seed=0)
        return dict(rate=rate, lime=data_url(outline(mask)))

    def detect(self, image):
        return self.detector.detect(image, threshold=0.3)

    def serve(self, images, budget, method):
        """Puts a request into the queue and waits for its answer."""
        if not self.info()["can_serve"]:
            raise ValueError("serving needs a GPU and the measured times: run src.serve first")
        if "by_image" not in self.__dict__:                             # load and calibrate, only once
            self.queue.submit(lambda _: self.by_image).result()
        n_batches = int(np.clip(round(int(images) / self.measured["batch"]), 1, 5000))
        seconds, sent = float(np.clip(float(budget), 0.5, 30)), time.perf_counter()

        def work(budget):
            waited = time.perf_counter() - sent
            return self.serve_now(n_batches, budget, method) | dict(waited=waited, budget=budget())
        return self.queue.submit(work, n_batches, seconds).result()

    def serve_now(self, n_batches, budget, method):
        info, server, steps = self.measured, self.server, []
        if budget() <= 0:                                                # too late, no answer can be ready in time
            return self.report(n_batches, 0, 0, 0.0, steps)
        accuracy, times = info["accuracy"], info["wall_s"]
        if method == "image":
            pair = self.by_image.plan(n_batches, budget())[0]
            _, done, correct, seconds = server.serve_by_image(self.by_image, n_batches, budget, steps)
            return self.report(n_batches, done, correct, seconds, steps) | dict(pair=pair)
        if method != "scheduler":                                        # a scheduler that knows one sub-model only
            index = self.rates.index(float(method))
            accuracy, times = ([values[i] if i == index else fill for i in range(len(self.rates))]
                               for values, fill in ((accuracy, -1.0), (times, 1e9)))
        _, done, correct, seconds = server.serve_online(accuracy, times, n_batches, budget, steps)
        return self.report(n_batches, done, correct, seconds, steps)

    def report(self, n_batches, done, correct, seconds, steps):
        batch = self.measured["batch"]
        return dict(images=n_batches * batch, done=done * batch, correct=correct, accuracy=correct / (n_batches * batch),
                    seconds=seconds, steps=[[i, round(end, 5)] for i, end in steps])


class Handler(SimpleHTTPRequestHandler):
    """Files of the page and the interface."""

    def __init__(self, *args, backend, **kwargs):
        self.backend = backend
        super().__init__(*args, directory=str(PAGE), **kwargs)

    def answer(self, function):
        try:
            if self.headers.get("Origin", "").split("//")[-1] not in ("", self.headers.get("Host")):
                raise PermissionError("this interface answers its own page only")
            status, content = 200, function()
        except PermissionError as error:
            status, content = 403, dict(error=str(error))
        except UnidentifiedImageError:
            status, content = 400, dict(error="this file is not an image")
        except (ValueError, KeyError, TypeError, Image.DecompressionBombError) as error:
            status, content = 400, dict(error=str(error))
        except FileNotFoundError as error:
            status, content = 503, dict(error=str(error))
        body = json.dumps(content).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if urlsplit(self.path).path == "/api/info":
            self.answer(self.backend.info)
        else:
            super().do_GET()

    def do_POST(self):
        address, length = urlsplit(self.path), int(self.headers.get("Content-Length", 0))
        if length > MAX_UPLOAD:
            self.close_connection = True
            return self.send_error(413, "the file is larger than 20 MB")
        body, backend = self.rfile.read(length), self.backend

        def short_task(work, *values):
            return backend.queue.submit(lambda _: work(open_image(body), *values)).result()
        functions = {
            "/api/diagnose": lambda: short_task(backend.diagnose),
            "/api/lime": lambda: short_task(backend.lime, float(parse_qs(address.query)["rate"][0])),
            "/api/detect": lambda: short_task(backend.detect),
            "/api/serve": lambda: backend.serve(**json.loads(body))}
        if address.path not in functions:
            return self.send_error(404)
        self.answer(functions[address.path])

    def log_message(self, text, *values):
        if "/api/" in self.path:
            super().log_message(text, *values)


def export(backend, file=PAGE / "app/data.json"):
    """The answers for the pictures in docs/examples, and the measured serving tests."""
    def pictures(folder):
        return [(f"examples/{folder}/{path.name}", open_image(path.read_bytes()))
                for path in sorted((PAGE / "examples" / folder).glob("*.jpg"))]

    xray = []
    for path, image in pictures("xray"):
        answers = [answer | backend.lime(image, answer["rate"]) for answer in backend.diagnose(image)]
        xray.append(dict(image=path, truth=Path(path).stem.split("_")[0], answers=answers))
    detection = [dict(image=path, objects=backend.detect(image)) for path, image in pictures("detection")]
    file.write_text(json.dumps(dict(run=backend.name, classes=XRAY_CLASSES, rates=backend.rates, xray=xray,
                                    detection=detection, networks=measurements(TITLES)), separators=(",", ":")) + "\n")
    print(f"{file}: {file.stat().st_size / 1000:.0f} kB")


def measurements(titles):
    """Accuracy, times and effective accuracy of the networks that were served with a time budget, for the simulation."""
    networks = {}
    for run, title in titles.items():
        source = RESULTS / f"serving_{run}"
        if not (source / "budget.csv").exists():
            continue
        info = json.loads((source / "info.json").read_text())
        with open(source / "budget.csv") as file:
            rows = {(row["method"], int(row["batches"])): round(float(row["effective_accuracy"]), 4)
                    for row in csv.DictReader(file)}
        sizes = sorted({n for method, n in rows if method == "online" and n >= 100})
        methods = ["image", "online", *map(str, info["rates"])]
        networks[run] = dict(title=title, rates=info["rates"], batch=info["batch"], budget=info["budget_s"],
                             accuracy=info["accuracy"], seconds=info["wall_s"], curves=info["curves"],
                             measured=dict(images=[n * info["batch"] for n in sizes],
                                           accuracy=[[rows[method, n] for n in sizes] for method in methods]))
    return networks


def find_run():
    for name in TITLES:
        if (RESULTS / name / "last.pt").exists():
            return RESULTS / name
    raise SystemExit("no trained network found; train one with\n  python -m src.train --dataset xray --pretrained "
                     "--lr 0.01 --epochs 100 --out experiments/results/xray_pretrained")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, help="folder written by src.train for the X-ray dataset")
    parser.add_argument("--serving", type=Path, help="folder written by src.serve (default: serving_<run>)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--export", action="store_true", help="write docs/app/data.json and stop")
    args = parser.parse_args()
    run = args.run or find_run()
    backend = Backend(run, args.serving or run.parent / f"serving_{run.name}", args.device)
    if backend.state["config"]["dataset"] != "xray":
        raise SystemExit("the page shows chest X-rays; choose a network trained on them")
    if args.export:
        return export(backend)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, backend=backend))
    print(f"{backend.name} on {backend.info()['device']}: http://localhost:{args.port}  (stop with Ctrl+C)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
