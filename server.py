"""Local PastureIQ demo server for sample-data ML predictions."""
from __future__ import annotations

import json
import math
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "pasture_models.json"
MODEL_ARTIFACT: dict | None = None
def _tree_value(tree: dict, vector: list[float]):
    node = 0
    while tree["feature"][node] >= 0:
        feature = tree["feature"][node]
        node = tree["left"][node] if vector[feature] <= tree["threshold"][node] else tree["right"][node]
    return tree["value"][node]


def predict_demo(features: object) -> dict:
    if MODEL_ARTIFACT is None:
        raise RuntimeError("The demo model artifact is missing. Add models/pasture_models.json to this folder.")
    if not isinstance(features, dict):
        raise ValueError("Prediction inputs are missing.")
    vector = []
    for name in MODEL_ARTIFACT["features"]:
        try:
            value = float(features[name])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"Missing model input: {name}") from None
        if not math.isfinite(value):
            raise ValueError(f"Invalid model input: {name}")
        vector.append(value)
    outputs = {}
    for name, model in MODEL_ARTIFACT["targets"].items():
        values = [_tree_value(tree, vector) for tree in model["trees"]]
        if model["kind"] == "classifier":
            totals = [0.0] * len(model["classes"])
            for tree_values in values:
                total = sum(tree_values) or 1.0
                for index, item in enumerate(tree_values):
                    totals[index] += item / total
            outputs[name] = model["classes"][max(range(len(totals)), key=totals.__getitem__)]
        else:
            outputs[name] = sum(float(item) for item in values) / len(values)
    cutoffs = MODEL_ARTIFACT["fodder_band_cutoffs_kg_day"]
    fodder = max(0.0, outputs["fodder_kg_day"])
    outputs.update({
        "fodder_kg_day": round(fodder, 1),
        "fodder_band": "Low" if fodder < cutoffs[0] else "Moderate" if fodder < cutoffs[1] else "High",
        "rest_days": max(0, int(round(outputs["rest_days"]))),
        "carrying_capacity_tlu": round(max(0.0, outputs["carrying_capacity_tlu"]), 2),
        "synthetic_demo": True,
        "training_rows": MODEL_ARTIFACT["training_rows"],
        "warning": MODEL_ARTIFACT["warning"],
    })
    return outputs


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def send_json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if urlparse(self.path).path != "/api/predict":
            return self.send_json(404, {"error": "Not found"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 1 or length > 1_000_000:
                return self.send_json(413, {"error": "Request size is not valid."})
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            return self.send_json(200, predict_demo(payload.get("features")))
        except (ValueError, json.JSONDecodeError) as exc:
            return self.send_json(400, {"error": str(exc)})
        except Exception as exc:
            return self.send_json(502, {"error": str(exc)})

    def log_message(self, fmt, *args):
        if self.path.startswith("/api/"):
            print("PastureIQ API request", self.command, urlparse(self.path).path)
        else:
            super().log_message(fmt, *args)


def main() -> None:
    global MODEL_ARTIFACT
    try:
        MODEL_ARTIFACT = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        MODEL_ARTIFACT = None
    server = ThreadingHTTPServer(("127.0.0.1", 8000), Handler)
    print("PastureIQ is ready at http://127.0.0.1:8000")
    print("Demo ML models:", "ready" if MODEL_ARTIFACT else "missing — run python train_models.py")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nPastureIQ server stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()