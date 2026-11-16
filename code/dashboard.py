"""Local browser controls for the caption training process."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Lock
from urllib.parse import urlsplit


class Trainer:
    def __init__(self, args):
        self.args = args
        self.process = None
        self.stopping = False
        self.lock = Lock()
        self.log_path = args.run / "training.log"

    def start(self):
        if self.process and self.process.poll() is None:
            raise ValueError("训练已在运行")
        args = self.args
        args.run.mkdir(parents=True, exist_ok=True)
        status = args.run / "status.json"
        resume = (args.run / "resume.pt").is_file()
        if not resume:
            status.unlink(missing_ok=True)
        command = [sys.executable, "-u", str(Path(__file__).with_name("train_and_predict.py")),
                   "train", "--data", str(args.data), "--run", str(args.run),
                   "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
                   "--device", args.device]
        if args.architecture or not resume:
            command.extend(["--architecture", args.architecture or "restoration"])
        if args.restoration_epochs is not None:
            command.extend(["--restoration-epochs", str(args.restoration_epochs)])
        for flag, value in (("--s1-threshold", args.s1_threshold), ("--s2-threshold", args.s2_threshold)):
            if value is not None:
                command.extend([flag, str(value)])
        if resume:
            command.append("--resume")
        with self.log_path.open("ab") as log:
            self.process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        self.stopping = False

    def stop(self):
        if self.process and self.process.poll() is None and not self.stopping:
            self.stopping = True
            self.process.terminate()

    def status(self):
        path = self.args.run / "status.json"
        state = json.loads(path.read_text()) if path.exists() else {}
        running = self.process is not None and self.process.poll() is None
        state["running"] = running
        if running:
            state["phase"] = "stopping" if self.stopping else state.get("phase", "starting")
            if state["phase"] in {"complete", "stopped", "failed"}:
                state["phase"] = "starting"
        elif self.process:
            if self.stopping and state.get("phase") not in {"complete", "failed"}:
                state["phase"] = "stopped"
            elif self.process.returncode:
                state["phase"] = "failed"
                state.setdefault("error", "训练进程退出，请查看日志")
        elif state.get("phase") not in {"complete", "stopped", "failed"}:
            state["phase"] = "idle"
        state["can_resume"] = (self.args.run / "resume.pt").is_file()
        if self.log_path.exists():
            with self.log_path.open("rb") as log:
                log.seek(max(0, self.log_path.stat().st_size - 3500))
                state["log"] = log.read().decode(errors="replace")
        if not running:
            state.pop("gpu_bytes", None)
        if running and state.get("device", "").startswith("cuda") and shutil.which("nvidia-smi"):
            try:
                output = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits",
                     "-i", "0"], timeout=1, stderr=subprocess.DEVNULL, text=True
                )
                state["gpu_utilization"] = int(output.strip())
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
        return state


def serve(args):
    trainer = Trainer(args)
    html = Path(__file__).with_name("dashboard.html").read_bytes()
    origin = f"http://127.0.0.1:{args.port}"

    class Handler(BaseHTTPRequestHandler):
        def respond(self, content, kind, status=200):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def reply(self, payload, status=200):
            self.respond(json.dumps(payload).encode(), "application/json", status)

        def do_GET(self):
            if self.headers.get("Host") != f"127.0.0.1:{args.port}":
                self.send_error(403)
                return
            route = urlsplit(self.path).path
            if route == "/":
                self.respond(html, "text/html; charset=utf-8")
            elif route == "/status":
                with trainer.lock:
                    self.reply(trainer.status())
            else:
                self.send_error(404)

        def do_POST(self):
            if self.headers.get("Origin") != origin or self.headers.get("Host") != f"127.0.0.1:{args.port}":
                self.send_error(403)
                return
            with trainer.lock:
                try:
                    if self.path == "/start":
                        trainer.start()
                    elif self.path == "/stop":
                        trainer.stop()
                    else:
                        self.send_error(404)
                        return
                    self.reply(trainer.status())
                except (ValueError, OSError) as error:
                    self.reply({"error": str(error)}, 409)

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"Open {origin} in your browser.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            trainer.stop()
            if trainer.process:
                trainer.process.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("AIAA2205Project"))
    parser.add_argument("--run", type=Path, help="defaults to runs/<architecture>")
    parser.add_argument("--architecture", choices=["restoration", "spatial", "baseline", "hierarchical"],
                        help="defaults to restoration for a new run")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--restoration-epochs", type=int, help="defaults to 2 for models with image restoration")
    parser.add_argument("--s1-threshold", type=float, help="coarse cosine threshold for hierarchical runs (default 0.85)")
    parser.add_argument("--s2-threshold", type=float, help="fine cosine threshold for hierarchical runs (default 0.85)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    if args.restoration_epochs is not None and args.restoration_epochs < 1:
        parser.error("restoration epochs must be positive")
    if any(value is not None and not 0 <= value <= 1 for value in (args.s1_threshold, args.s2_threshold)):
        parser.error("S1 and S2 cosine thresholds must be between 0 and 1")
    if args.run is None:
        args.run = Path("runs") / (args.architecture or "restoration")
    serve(args)
