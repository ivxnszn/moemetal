#!/usr/bin/env python3
"""Integration checks for the native LES router, using a lightweight fake worker."""

import concurrent.futures
import http.client
import http.server
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import struct
import sys
import tempfile
import threading
import time
import unittest


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def fake_worker():
    args = {}
    values = iter([arg for arg in sys.argv[2:] if arg != "--worker"])
    for key in values:
        args[key] = True if key == "--no-mmap" else next(values)
    if args["--model"].endswith("fail.gguf"):
        return 1
    log_path = os.environ["MOEMETAL_ROUTER_TEST_LOG"]
    slow_save = float(os.environ.get("MOEMETAL_ROUTER_TEST_SLOW_SAVE", 0))

    def log(event, **more):
        with open(log_path, "a") as output:
            output.write(json.dumps({"event": event, "pid": os.getpid(), "time": time.monotonic(), **more}) + "\n")

    if slow_start := float(os.environ.get("MOEMETAL_ROUTER_TEST_SLOW_START", 0)):
        log("loading")
        time.sleep(slow_start)

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path.startswith("/slots/"):
                file = Path(args["--slot-save-path"]) / body["filename"]
                action = self.path.rpartition("=")[2]
                known = file.read_text() if action == "restore" else None
                log(action, file=file.name, known=known)
                if known == "crash":
                    os._exit(1)
                if action == "save":
                    time.sleep(slow_save)
                    file.write_text(f"read by {os.getpid()}")
                self.send_response(500 if known == "damaged" else 200)
                self.end_headers()
                self.wfile.write(json.dumps({"n_saved" if action == "save" else "n_restored": 7}).encode())
                return
            log("request_start", body=body)
            time.sleep(body.get("delay", 0) if body.get("max_tokens") != 0 else body.get("read_delay", 0))
            self.send_response(200)
            if body.get("stream"):
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"first":true}\n\n')
                self.wfile.flush()
                for delta, finish in body.get("say", []):
                    event = "data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": finish}]}, ensure_ascii=False) + "\n\n"
                    for byte in event.encode(): # Events may be cut anywhere, even inside a character.
                        self.wfile.write(bytes([byte]))
                        self.wfile.flush()
                for _ in range(body.get("chunks", 1)):
                    time.sleep(body.get("chunk_delay", 0.6))
                    self.wfile.write(b"data: {}\n\n")
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({
                    "pid": os.getpid(), "args": args, "path": self.path,
                    "env": {key: value for key, value in os.environ.items() if key.startswith(("LLAMA_", "GGML_", "LES_", "MB_"))},
                }).encode())
            log("request_end")

    server = http.server.ThreadingHTTPServer(("127.0.0.1", int(args["--port"])), Handler)
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown).start())
    log("start")
    try:
        server.serve_forever(poll_interval=0.05)
    finally:
        server.server_close()
        log("stop")
    return 0


class RouterFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="les router ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.events = self.root / "events.jsonl"
        worker = self.root / "fake worker"
        worker.write_text(
            f"#!{sys.executable}\nimport runpy, sys\nsys.argv.insert(1, '--fake-worker')\n"
            f"runpy.run_path({str(Path(__file__).resolve())!r}, run_name='__main__')\n"
        )
        worker.chmod(0o755)
        self.port = free_port()
        example = json.loads((Path(__file__).resolve().parents[1] / "configs/moemetal.json").read_text())
        profile = example["models"]["qwen-3.8-flash-next-rco-gsq-iq3-xxs"]
        self.config = {"check-updates": False, "binary": str(worker), "host": "127.0.0.1", "port": self.port, "models": {}}
        for name, ctx in (("a", 2048), ("b", 4096), ("fail", 2048)):
            value = json.loads(json.dumps(profile))
            value["args"].update({"alias": name, "model": f"{name}.gguf", "ctx-size": ctx})
            value["env"]["LLAMA_MOE_DECODE_WINDOW"] = ctx // 1024
            value["env"]["LLAMA_MOE_PROTECTED_SLOTS"] = 0
            if name == "b":
                for key in ("moe-experts", "moe-prefill-bank", "moe-decode-bank", "prefill-max-tokens"):
                    value["args"].pop(key, None)
                del value["env"]
                value["args"]["mmproj"] = "vision/projector.gguf"
            self.config["models"][name] = value
        if hasattr(self, "read_ahead"):
            self.config["read-ahead"] = self.read_ahead
        self.config.update(getattr(self, "options", {}))
        if hasattr(self, "http_timeout"):
            self.config["timeout"] = self.http_timeout
        self.path = self.root / "server.json"
        self.path.write_text(json.dumps(self.config))
        self.log = open(self.root / "router.log", "w+")
        self.addCleanup(self.log.close)
        self.start()

    def start(self, **more):
        env = dict(os.environ, MOEMETAL_ROUTER_TEST_LOG=str(self.events), LLAMA_MOE_F_NOCACHE="1", XDG_CACHE_HOME=str(self.root / "cache"),
                   LLAMA_MOE_PROTECTED_POLICY="ignored", LLAMA_ARG_THREADS="999",
                   LLAMA_LES_DECODE_BANK="511", LLAMA_KV_GROW="0",
                   LLAMA_GRAPH_REUSE_DISABLE="1", LLAMA_QWEN_SEPARATE_PREFILL_BANKS="1",
                   GGML_METAL_FUSION_DISABLE="1", LES_BLOCK_DIAG="1", MB_DUMP_INP_EMBD="1")
        self.proc = subprocess.Popen([BINARY, "--config", str(self.path)], env=env,
                                     stdout=self.log, stderr=self.log, **more)
        self.addCleanup(self.stop)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                if self.request("GET", "/health")[0] == 200:
                    return
            except OSError:
                pass
            if self.proc.poll() is not None:
                break
            time.sleep(0.05)
        self.log.seek(0)
        self.fail("Router failed to start: " + self.log.read())

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
                raise

    def request(self, method, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            conn.request(method, path, None if body is None else json.dumps(body),
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    def infer(self, name, path="/v1/chat/completions"):
        status, body = self.request("POST", path, {"model": name, "messages": []})
        self.assertEqual(status, 200, body)
        return body


class RouterTest(RouterFixture):
    def test_runtime_environment_cannot_override_profile(self):
        worker = self.infer("a")
        for key in ("LLAMA_LES_DECODE_BANK", "LLAMA_KV_GROW", "LLAMA_GRAPH_REUSE_DISABLE",
                    "LLAMA_QWEN_SEPARATE_PREFILL_BANKS", "GGML_METAL_FUSION_DISABLE",
                    "LES_BLOCK_DIAG", "MB_DUMP_INP_EMBD"):
            self.assertNotIn(key, worker["env"])
        self.assertEqual(worker["env"]["LLAMA_MOE_DECODE_WINDOW"], "2")

    def test_reject_parallel_and_external_host(self):
        for args in (("--parallel", "2"), ("--host", "0.0.0.0")):
            result = subprocess.run([BINARY, "--config", str(self.path), *args],
                                    capture_output=True, timeout=5)
            self.assertNotEqual(result.returncode, 0)

    def test_worker_rejects_speculative_options(self):
        for option in ("--model-draft", "--parallel"):
            result = subprocess.run([BINARY, "--worker", option, "none"],
                                    capture_output=True, timeout=5)
            self.assertEqual(result.returncode, 1)
            self.assertIn(b"Unsupported worker option", result.stderr)
        result = subprocess.run([BINARY, "--worker", "--spec-type", "draft-simple"],
                                capture_output=True, timeout=5)
        self.assertEqual(result.returncode, 1)
        self.assertIn(b"spec-type must be none or draft-mtp", result.stderr)

    def test_cli_overrides(self):
        self.stop()
        del self.config["models"]["b"]
        self.config["models"]["a"]["env"].update(LLAMA_MOE_F_NOCACHE=1, LLAMA_MOE_ROUTER_PREFETCH=5,
                                                      LLAMA_MOE_CACHE_PRIOR=0.1, LLAMA_MOE_PROMPT_AHEAD=1024, LLAMA_MOE_PROMPT_SHARE=0)
        self.config["models"]["a"]["args"]["spec-type"] = "draft-mtp"
        self.path.write_text(json.dumps(self.config))
        self.proc = subprocess.Popen(
            [BINARY, "--config", str(self.path), "--ctx-size", "8192", "--timeout", "1200",
             "--moe-protected-slots", "23", "--moe-decode-window", "12"],
            env=dict(os.environ, MOEMETAL_ROUTER_TEST_LOG=str(self.events)),
            stdout=self.log, stderr=self.log)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                if self.request("GET", "/health")[0] == 200:
                    break
            except OSError:
                pass
            time.sleep(0.05)
        response = self.infer("a")
        self.assertEqual(response["args"]["--ctx-size"], "8192")
        self.assertEqual(response["args"]["--spec-type"], "draft-mtp")
        self.assertEqual(response["args"]["--timeout"], "1200")
        self.assertEqual(response["env"]["LLAMA_MOE_PROTECTED_SLOTS"], "23")
        self.assertEqual(response["env"]["LLAMA_MOE_F_NOCACHE"], "1")
        self.assertEqual(response["env"]["LLAMA_MOE_ROUTER_PREFETCH"], "5")
        self.assertEqual(float(response["env"]["LLAMA_MOE_CACHE_PRIOR"]), 0.1)
        self.assertEqual(response["env"]["LLAMA_MOE_PROMPT_AHEAD"], "1024")
        self.assertEqual(response["env"]["LLAMA_MOE_PROMPT_SHARE"], "0")

    def test_routing_environment_reuse_failure_recovery_and_cleanup(self):
        self.assertFalse(self.events.exists(), "Models must load lazily")
        self.assertEqual([v["id"] for v in self.request("GET", "/v1/models")[1]["data"]], ["a", "b", "fail"])
        self.assertEqual(self.request("POST", "/v1/chat/completions", {})[0], 400)
        self.assertEqual(self.request("POST", "/v1/chat/completions", {"model": "unknown"})[0], 404)
        a = self.infer("a")
        self.assertEqual(a["pid"], self.infer("a")["pid"])
        self.assertEqual(self.request("POST", "/v1/completions", {"model": "unknown"})[0], 404)
        self.assertEqual(a["pid"], self.infer("a")["pid"])
        self.assertEqual(a["env"]["LLAMA_MOE_F_NOCACHE"], "0")
        self.assertNotIn("LLAMA_ARG_THREADS", a["env"])
        self.assertNotIn("LLAMA_MOE_PROTECTED_POLICY", a["env"])
        self.assertNotIn("--parallel", a["args"])
        self.assertNotIn("--spec-type", a["args"])
        self.assertIs(a["args"]["--no-mmap"], True)
        self.assertEqual(a["args"]["--ctx-size"], "2048")
        b = self.infer("b", "/v1/completions")
        self.assertNotEqual(a["pid"], b["pid"])
        self.assertEqual(b["args"]["--ctx-size"], "4096")
        self.assertEqual(b["path"], "/v1/completions")
        self.assertNotIn("--moe-experts", b["args"])
        self.assertNotIn("--mmproj", a["args"])
        self.assertEqual(b["args"]["--mmproj"], str(self.root / "vision/projector.gguf"))
        self.assertEqual(b["env"], {"LLAMA_MOE_F_NOCACHE": "0"})
        self.assertEqual(self.request("POST", "/v1/completions", {"model": "fail"})[0], 503)
        recovered = self.infer("a")
        os.kill(recovered["pid"], signal.SIGKILL)
        time.sleep(0.1)
        restarted = self.infer("a")
        self.assertNotEqual(recovered["pid"], restarted["pid"])
        self.stop()
        self.assertEqual(self.proc.returncode, 0)
        with self.assertRaises(ProcessLookupError):
            os.kill(restarted["pid"], 0)

    def test_stream_finishes_before_switch(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        self.addCleanup(conn.close)
        conn.request("POST", "/v1/chat/completions", json.dumps({"model": "a", "stream": True}),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        self.assertEqual(response.status, 200)
        self.assertTrue(response.getheader("Content-Type").startswith("text/event-stream"))
        self.assertEqual(response.readline(), b'data: {"first":true}\n')
        self.assertEqual(response.readline(), b"\n")
        with concurrent.futures.ThreadPoolExecutor() as pool:
            pending = pool.submit(self.infer, "b")
            time.sleep(0.1)
            self.assertFalse(pending.done())
            self.assertIn(b"data: [DONE]", response.read())
            b = pending.result(timeout=15)
        events = [json.loads(line) for line in self.events.read_text().splitlines()]
        first_end = next(i for i, event in enumerate(events) if event["event"] == "request_end")
        next_start = next(i for i, event in enumerate(events) if event["event"] == "start" and event["pid"] == b["pid"])
        self.assertLess(first_end, next_start)

    def test_shutdown_during_stream(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        self.addCleanup(conn.close)
        conn.request("POST", "/v1/chat/completions", json.dumps({"model": "a", "stream": True}),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        self.assertEqual(response.readline(), b'data: {"first":true}\n')
        events = [json.loads(line) for line in self.events.read_text().splitlines()]
        pid = next(event["pid"] for event in events if event["event"] == "start")
        self.stop()
        self.assertEqual(self.proc.returncode, 0)
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def test_logs_identify_moemetal(self):
        self.infer("a")
        self.stop()
        self.log.seek(0)
        output = self.log.read()
        self.assertIn("moemetal", output)
        self.assertIn(f"moemetal: Ready. Listening on http://127.0.0.1:{self.port}/v1 with a b fail", output)
        self.assertNotIn("moemetal models:", output)
        self.assertNotIn("LES router", output)
        for line in output.splitlines():
            if line.strip(): self.assertIn("moemetal", line)

    def test_generic_profile_rejects_expert_tuning(self):
        self.stop()
        profile = self.config["models"]["b"]
        for key in ("moe-prefill-bank", "moe-decode-bank", "prefill-max-tokens"):
            profile["args"][key] = 12
            self.path.write_text(json.dumps(self.config))
            result = subprocess.run([BINARY, "--config", str(self.path)], capture_output=True, timeout=5)
            self.assertIn((key + " requires moe-experts").encode(), result.stderr)
            del profile["args"][key]
        profile["env"] = {"LLAMA_GPU_KEEPALIVE": "1"}
        self.path.write_text(json.dumps(self.config))
        result = subprocess.run([BINARY, "--config", str(self.path)], capture_output=True, timeout=5)
        self.assertIn(b"require moe-experts", result.stderr)

    def test_projector_path_must_be_a_nonempty_string(self):
        self.stop()
        for value in (None, 42, "", "bad\0path"):
            with self.subTest(mmproj=value):
                self.config["models"]["b"]["args"]["mmproj"] = value
                self.path.write_text(json.dumps(self.config))
                result = subprocess.run([BINARY, "--config", str(self.path)],
                                        capture_output=True, timeout=5)
                self.assertEqual(result.returncode, 1)

    def test_reject_image_urls_that_are_not_embedded(self):
        for url in ("https://example.test/image.png", "file://image.png"):
            with self.subTest(url=url):
                status, body = self.request("POST", "/v1/chat/completions", {
                    "model": "b",
                    "messages": [{"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": url}},
                    ]}],
                })
                self.assertEqual(status, 400, body)
                self.assertFalse(self.events.exists(), "Invalid media must not start a worker")

    def test_saving_and_freeing_are_off_by_default_and_validated(self):
        self.assertNotIn("--slot-save-path", self.infer("a")["args"])
        self.assertFalse((self.root / "cache/moemetal/conversations").exists())
        for key, value in (("free-memory-after", 0), ("free-memory-after", "60"), ("free-memory-after", 1.5), ("save-conversation", 1),
                           ("load-on-startup", True), ("load-on-startup", "unknown")):
            self.path.write_text(json.dumps({**self.config, key: value}))
            result = subprocess.run([BINARY, "--config", str(self.path)], capture_output=True, text=True, timeout=5)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(key, result.stderr)

    def test_timeout_validation(self):
        self.stop()
        for value in (0, -1, True, "1200", 1.5, 2147484, 2**64 - 1, None):
            with self.subTest(timeout=value):
                self.config["timeout"] = value
                self.path.write_text(json.dumps(self.config))
                result = subprocess.run([BINARY, "--config", str(self.path)],
                                        capture_output=True, timeout=5)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b"timeout must be an integer", result.stderr)

    def test_default_timeout_forwarded(self):
        self.assertEqual(self.infer("a")["args"]["--timeout"], "600")

    def test_worker_qwen4_mtp_selection(self):
        # A header with no tensors exercises the real worker's profile selection.
        model = self.root / "renamed.gguf"

        def string(value):
            data = value.encode()
            return struct.pack("<Q", len(data)) + data

        def check(option, expected, slots="6", nextn=1):
            values = {
                "general.file_type": 23,  # IQ3_XXS
                "qwen4exp.embedding_length": 2048,
                "qwen4exp.expert_count": 256,
                "qwen4exp.expert_used_count": 8,
                "qwen4exp.block_count": 41,
                "qwen4exp.nextn_predict_layers": nextn,
            }
            model.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, len(values) + 1) +
                              string("general.architecture") + struct.pack("<I", 8) + string("qwen4exp") +
                              b"".join(string(k) + struct.pack("<II", 4, v) for k, v in values.items()))
            cmd = [BINARY, "--worker", "--model", str(model), "--moe-experts", str(self.root / "missing"),
                   "--moe-prefill-bank", "256", "--moe-decode-bank", "0", "--port", str(free_port())]
            if option:
                cmd.extend(["--spec-type", option])
            env = dict(os.environ, LLAMA_GPU_KEEPALIVE="0", LLAMA_MOE_PREFILL_PIPELINE="1",
                       LLAMA_MOE_DECODE_WINDOW="12", LLAMA_MOE_LOOKAHEAD_PREFETCH="1",
                       LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH="3", LLAMA_MOE_PROTECTED_SLOTS=slots)
            result = subprocess.run(cmd, env=env, capture_output=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue(b"manifest" in result.stderr or b"requires a build with Metal" in result.stderr,
                            result.stderr)
            marker = b"Qwen4 IQ3_XXS draft-mtp n_max=2"
            if expected:
                self.assertIn(marker + b" (" + expected + b")", result.stderr)
            else:
                self.assertNotIn(marker, result.stderr)

        check(None, None)
        check("draft-mtp", b"explicit")
        check("none", None)
        check("draft-mtp", b"explicit", slots="0")
        check("draft-mtp", None, nextn=0)

    def test_worker_rejects_experts_for_other_architecture(self):
        # A metadata-only GGUF needs no model download or Python GGUF dependencies.
        model = self.root / "llama.gguf"
        def string(value):
            data = value.encode()
            return struct.pack("<Q", len(data)) + data
        model.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 1) +
                          string("general.architecture") + struct.pack("<I", 8) + string("llama"))
        result = subprocess.run([BINARY, "--worker", "--model", str(model),
                                 "--moe-experts", str(self.root / "experts")],
                                capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 1)
        self.assertIn(b"moe-experts requires a qwen4exp, qwen35moe, inkling2_loop or nemochonk", result.stderr)
        result = subprocess.run([BINARY, "--worker", "--model", str(model)],
                                capture_output=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn(b"adaptive expert streaming requires", result.stderr)
        self.assertNotIn(b"keepalive:", result.stderr)
        self.assertIn(b"Model loading failed", result.stderr)
        for arch in ("qwen4exp", "qwen35moe", "inkling2_loop", "nemochonk"):
            model.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 1) +
                             string("general.architecture") + struct.pack("<I", 8) + string(arch))
            result = subprocess.run([BINARY, "--worker", "--model", str(model),
                                     "--moe-experts", str(self.root / "missing-experts")],
                                    env=dict(os.environ, LLAMA_GPU_KEEPALIVE="0"),
                                    capture_output=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn(b"moe-experts requires a qwen4exp, qwen35moe, inkling2_loop or nemochonk", result.stderr)
            self.assertTrue(b"manifest" in result.stderr or b"requires a build with Metal" in result.stderr,
                            result.stderr)

    def test_reject_removed_configuration(self):
        self.stop()
        for category, key, value in (("args", "parallel", 1), ("env", "LLAMA_MOE_F_NOCACHE", 2), ("env", "LLAMA_MOE_LEND", 2),
                                     ("env", "LLAMA_MOE_ROUTER_PREFETCH", 17), ("env", "LLAMA_MOE_ROUTER_PREFETCH", "x"),
                                     ("env", "LLAMA_MOE_PROMPT_AHEAD", -1), ("env", "LLAMA_MOE_PROMPT_SHARE", "x"),
                                     ("env", "LLAMA_MOE_CACHE_PRIOR", 1.5), ("env", "LLAMA_MOE_CACHE_PRIOR", "0.1x"),
                                     ("env", "LLAMA_MOE_PROTECTED_POLICY", "demand-lrfu")):
            with self.subTest(key=key):
                profile = self.config["models"]["a"][category]
                profile[key] = value
                self.path.write_text(json.dumps(self.config))
                result = subprocess.run([BINARY, "--config", str(self.path)], capture_output=True, timeout=5)
                self.assertEqual(result.returncode, 1)
                self.assertIn(key.encode(), result.stderr)
                del profile[key]


    def test_update_option_validation(self):
        self.config["check-updates"] = "false"
        self.path.write_text(json.dumps(self.config))
        result = subprocess.run([BINARY, "--config", str(self.path)], capture_output=True, timeout=5)
        self.assertEqual(result.returncode, 1)
        self.assertIn(b"check-updates must be a boolean", result.stderr)

    def test_version_without_config(self):
        result = subprocess.run([BINARY, "--version"], cwd=self.root, capture_output=True, timeout=5)
        self.assertEqual(result.returncode, 0)
        self.assertTrue(result.stdout.startswith(b"MoEMetal "))
        self.assertEqual(result.stderr, b"")


class TimeoutTest(RouterFixture):
    http_timeout = 1

    def test_silent_response_times_out(self):
        for name in ("a", "b"):
            with self.subTest(model=name):
                self.infer(name)
                conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
                try:
                    start = time.monotonic()
                    conn.request("POST", "/v1/chat/completions",
                                 json.dumps({"model": name, "delay": 2}),
                                 {"Content-Type": "application/json"})
                    response = conn.getresponse()
                    self.assertEqual(response.status, 500)
                    self.assertIn(b"proxy error:", response.read())
                    self.assertLess(time.monotonic() - start, 2)
                finally:
                    conn.close()

    def test_stalled_stream_times_out(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request("POST", "/v1/chat/completions",
                         json.dumps({"model": "a", "stream": True, "chunk_delay": 2}),
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            data = response.read()
            self.assertIn(b'"first":true', data)
            self.assertIn(b"proxy error:", data)
            self.assertNotIn(b"[DONE]", data)
        finally:
            conn.close()

    def test_active_stream_outlives_timeout(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            start = time.monotonic()
            conn.request("POST", "/v1/chat/completions",
                         json.dumps({"model": "a", "stream": True, "chunks": 4, "chunk_delay": 0.4}),
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            self.assertIn(b"data: [DONE]", response.read())
            self.assertGreater(time.monotonic() - start, 1)
        finally:
            conn.close()


class LongerTimeoutTest(RouterFixture):
    http_timeout = 3

    def test_silent_response_succeeds_with_longer_timeout(self):
        for name in ("a", "b"):
            with self.subTest(model=name):
                status, body = self.request("POST", "/v1/chat/completions",
                                            {"model": name, "delay": 2})
                self.assertEqual(status, 200, body)
                self.assertEqual(body["args"]["--timeout"], "3")


class ReadAheadTest(RouterFixture):
    read_ahead = True
    SAY = [[{"role": "assistant", "content": None}, None], [{"reasoning_content": "hmm"}, None],
           [{"content": "Bon"}, None], [{"content": "jour \u00e9t\u00e9"}, None], [{}, "stop"]]

    def chat(self, messages, **more):
        body = {"model": "a", "stream": True, "chunk_delay": 0, "say": self.SAY, "max_tokens": 50, "stream_options": {"include_usage": True},
                "messages": messages, **more}
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        self.addCleanup(conn.close)
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        return conn.getresponse().read()

    def seen(self, event="request_start"):
        return [e for e in map(json.loads, self.events.read_text().splitlines()) if e["event"] == event]

    def wait(self, count, event="request_start"):
        deadline = time.monotonic() + 5
        while len(self.seen(event)) < count and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(len(self.seen(event)), count)

    def test_reads_the_exchange_after_a_streamed_answer(self):
        question = [{"role": "user", "content": "Salut"}]
        self.chat(question, temperature=0, say=self.SAY[:-1] + [[{}, "length"]])
        self.wait(2)
        body = self.seen()[1]["body"]
        self.assertEqual(body["messages"], question + [{"role": "assistant", "content": "Bonjour \u00e9t\u00e9"}, {"role": "user", "content": ""}])
        self.assertEqual((body["max_tokens"], body["stream"], body["temperature"]), (0, False, 0))
        self.assertNotIn("stream_options", body)
        time.sleep(1)
        self.assertEqual(len(self.seen()), 2, "read once")

    def test_reads_nothing_when_no_message_can_follow(self):
        question = [{"role": "user", "content": "Salut"}]
        self.infer("a") # No streaming: a title, for example.
        self.chat(question, say=self.SAY[:-1] + [[{}, "tool_calls"]])
        self.chat(question, say=self.SAY[:2] + [[{}, "stop"]])
        self.chat(question, cache_prompt=False)
        time.sleep(1)
        self.assertEqual(len(self.seen()), 4)

    def test_leaves_it_to_a_client_that_reads_ahead(self):
        question = [{"role": "user", "content": "Salut"}]
        self.chat(question)
        self.assertEqual(self.request("POST", "/v1/chat/completions", {"model": "a", "max_tokens": 0, "messages": question})[0], 200)
        time.sleep(1)
        self.assertEqual(len(self.seen()), 2)

    def test_a_title_goes_first(self):
        question = [{"role": "user", "content": "Salut"}]
        self.chat(question)
        self.assertEqual(self.request("POST", "/v1/chat/completions", {"model": "a", "max_tokens": 9, "delay": 0.5, "messages": question})[0], 200)
        self.wait(3)
        self.assertEqual([e["body"]["max_tokens"] for e in self.seen()], [50, 9, 0])
        self.chat(question, read_delay=1)
        self.wait(5)
        self.assertEqual(self.request("POST", "/v1/chat/completions", {"model": "a", "max_tokens": 9, "messages": question})[0], 200)
        self.wait(7) # The title stopped the reading, which starts again.
        self.assertEqual([e["body"]["max_tokens"] for e in self.seen()][3:], [50, 0, 9, 0])

    def test_the_next_message_waits_but_another_chat_does_not(self):
        question = [{"role": "user", "content": "Salut"}]
        follow = question + [{"role": "assistant", "content": "Bonjour"}, {"role": "user", "content": "Et toi ?"}]
        self.chat(question, read_delay=2)
        self.wait(2)
        self.chat(follow)
        events = [e["event"] for e in map(json.loads, self.events.read_text().splitlines()) if e["event"].startswith("request")]
        self.assertEqual(events[:5], ["request_start", "request_end", "request_start", "request_end", "request_start"])
        self.wait(4)
        self.wait(4, "request_end")
        self.chat(question, read_delay=3)
        self.wait(6)
        start = time.monotonic()
        self.chat([{"role": "user", "content": "Autre sujet"}], say=[])
        self.assertLess(time.monotonic() - start, 1.5)

    def test_other_tools_stop_the_reading(self):
        question = [{"role": "user", "content": "Salut"}]
        count = 0
        for more, other in (({"tools": [{"type": "function", "function": {"name": "f"}}]}, None), ({}, {"role": "user", "content": "Tu es l\u00e0 ?"})):
            self.chat(question, read_delay=3)
            self.wait(count + 2)
            start = time.monotonic()
            self.chat(question + [other or {"role": "assistant", "content": "Bonjour"}, {"role": "user", "content": "Et toi ?"}], say=[], **more)
            self.assertLess(time.monotonic() - start, 1.5)
            count = 3

    def test_a_client_that_reads_another_chat_replaces_the_reading(self):
        self.chat([{"role": "user", "content": "Salut"}], read_delay=2)
        self.wait(2)
        other = {"model": "a", "max_tokens": 0, "messages": [{"role": "user", "content": "Autre sujet"}]}
        self.assertEqual(self.request("POST", "/v1/chat/completions", other)[0], 200)
        time.sleep(1)
        self.assertEqual(len(self.seen()), 3)

    def test_small_requests_do_not_restart_the_reading_for_ever(self):
        question = [{"role": "user", "content": "Salut"}]
        self.chat(question, read_delay=1)
        for number in range(3):
            self.wait(2 + 2 * number)
            self.assertEqual(self.request("POST", "/v1/chat/completions", {"model": "a", "max_tokens": 9, "messages": question})[0], 200)
        time.sleep(1)
        self.assertEqual([e["body"]["max_tokens"] for e in self.seen()], [50, 0, 9, 0, 9, 0, 9])

    def test_stops_while_reading(self):
        self.chat([{"role": "user", "content": "Salut"}], read_delay=3)
        self.wait(2)
        start = time.monotonic()
        self.stop()
        self.assertEqual(self.proc.returncode, 0)
        self.assertLess(time.monotonic() - start, 8)


class NoReadAheadTest(ReadAheadTest):
    """Without the option, nothing more than what the client asks."""
    read_ahead = False

    def test_reads_the_exchange_after_a_streamed_answer(self):
        self.chat([{"role": "user", "content": "Salut"}])
        time.sleep(1)
        self.assertEqual(len(self.seen()), 1)

    test_a_title_goes_first = test_the_next_message_waits_but_another_chat_does_not = test_stops_while_reading = None
    test_small_requests_do_not_restart_the_reading_for_ever = None
    test_other_tools_stop_the_reading = test_a_client_that_reads_another_chat_replaces_the_reading = None
    test_reads_nothing_when_no_message_can_follow = test_leaves_it_to_a_client_that_reads_ahead = None


class SavedConversationTest(RouterFixture):
    """The conversation goes to a file when the worker stops, and comes back with the next one."""
    options = {"save-conversation": True}

    def seen(self, *events):
        return [e for e in map(json.loads, self.events.read_text().splitlines()) if e["event"] in events]

    def files(self):
        return sorted(p.name for p in (self.root / "cache/moemetal/conversations").iterdir())

    def test_comes_back_after_a_restart(self):
        first = self.infer("a")["pid"]
        self.assertEqual(self.seen("save", "restore"), [])
        self.stop()
        self.assertEqual(self.proc.returncode, 0)
        self.assertEqual([e["event"] for e in self.seen("request_end", "save", "stop")], ["request_end", "save", "stop"])
        self.assertEqual((self.root / "cache/moemetal/conversations").stat().st_mode & 0o777, 0o700)
        self.start()
        self.infer("a")
        self.assertEqual([e["event"] for e in self.seen("start", "restore", "request_start")][2:], ["start", "restore", "request_start"])
        self.assertEqual(self.seen("restore")[0]["known"], f"read by {first}")

    def test_loaded_early_then_stopped_without_a_message(self):
        self.infer("a")
        self.stop()
        kept = self.files()
        self.start()
        self.assertEqual(self.request("POST", "/models/load", {"model": "a"}), (200, {"success": True}))
        self.assertEqual(len(self.seen("restore")), 1)
        self.stop()
        self.assertEqual(self.files(), kept)

    def test_one_conversation_per_model(self):
        for name in ("a", "b", "a"):
            self.infer(name)
        self.assertEqual(len(self.seen("save")), 2)
        self.assertEqual(len(self.seen("restore")), 1)
        self.stop()
        self.assertEqual(len(self.files()), 2)

    def test_other_settings_start_from_nothing(self):
        self.infer("a")
        self.stop()
        old = self.files()
        self.config["models"]["a"]["args"]["ctx-size"] = 4096
        self.path.write_text(json.dumps(self.config))
        self.start()
        self.infer("a")
        self.assertEqual(self.seen("restore"), [])
        self.stop()
        self.assertEqual(len(self.files()), 1)
        self.assertNotEqual(self.files(), old)

    def test_a_damaged_file_costs_only_time(self):
        for content in ("damaged", "crash"):
            self.infer("a")
            self.stop()
            (self.root / "cache/moemetal/conversations" / self.files()[0]).write_text(content)
            before = len(self.seen("start"))
            self.start()
            self.infer("a")
            self.assertEqual(len(self.seen("start")) - before, 2, "loaded again without the file")
            self.assertEqual(self.files(), [])

    def test_nothing_stays_without_the_option_or_the_model(self):
        for change in (lambda: self.config["models"].pop("a"), lambda: self.config.pop("save-conversation")):
            self.infer("a" if "a" in self.config["models"] else "b")
            self.stop()
            self.assertEqual(len(self.files()), 1)
            change()
            self.path.write_text(json.dumps(self.config))
            self.start()
            self.assertEqual(self.files(), [])

    def test_a_second_server_on_the_same_port_removes_nothing(self):
        self.infer("a")
        self.infer("b")
        other = self.root / "other.json"
        other.write_text(json.dumps({**self.config, "save-conversation": False}))
        result = subprocess.run([BINARY, "--config", str(other)], capture_output=True, timeout=15,
                                env=dict(os.environ, XDG_CACHE_HOME=str(self.root / "cache")))
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(self.files()), 1)

    def test_a_slow_save_does_not_hold_the_server(self):
        self.stop()
        os.environ["MOEMETAL_ROUTER_TEST_SLOW_SAVE"] = "30"
        self.addCleanup(os.environ.pop, "MOEMETAL_ROUTER_TEST_SLOW_SAVE")
        self.start()
        self.infer("a")
        start = time.monotonic()
        self.stop()
        self.assertLess(time.monotonic() - start, 6)

    def test_saves_when_the_window_is_closed(self):
        self.infer("a")
        self.proc.send_signal(signal.SIGHUP)
        self.assertEqual(self.proc.wait(timeout=15), 0)
        self.assertEqual(len(self.seen("save")), 1)

    def test_nohup_still_works(self):
        self.stop()
        self.start(preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN))
        self.proc.send_signal(signal.SIGHUP)
        time.sleep(0.5)
        self.infer("a")


class FreeMemoryTest(SavedConversationTest):
    """The worker stops when no message comes, and the next message starts it again where it was."""
    options = {"save-conversation": True, "free-memory-after": 1}

    def test_stops_when_nothing_comes(self):
        first = self.infer("a")["pid"]
        deadline = time.monotonic() + 8
        while not self.seen("stop") and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertGreater(self.seen("save")[0]["time"] - self.seen("request_end")[0]["time"], 0.9)
        self.assertNotEqual(self.infer("a")["pid"], first)
        self.assertEqual(self.seen("restore")[0]["known"], f"read by {first}")

    def test_does_not_stop_during_an_answer(self):
        self.assertEqual(self.request("POST", "/v1/chat/completions", {"model": "a", "messages": [], "delay": 2.5})[0], 200)
        self.assertLess(self.seen("request_end")[0]["time"], min([e["time"] for e in self.seen("save")], default=float("inf")))

    test_comes_back_after_a_restart = test_one_conversation_per_model = test_other_settings_start_from_nothing = None
    test_a_damaged_file_costs_only_time = test_nothing_stays_without_the_option_or_the_model = None
    test_a_slow_save_does_not_hold_the_server = test_a_second_server_on_the_same_port_removes_nothing = None
    test_saves_when_the_window_is_closed = test_loaded_early_then_stopped_without_a_message = None
    test_nohup_still_works = None


class LoadEarlyTest(RouterFixture):
    options = {"load-on-startup": "b"}

    def starts(self):
        return [e for e in map(json.loads, self.events.read_text().splitlines()) if e["event"] == "start"]

    def test_loads_before_the_first_message(self):
        deadline = time.monotonic() + 8
        while not (self.events.exists() and self.starts()) and time.monotonic() < deadline:
            time.sleep(0.02)
        pid = self.starts()[0]["pid"]
        self.assertEqual(self.infer("b")["pid"], pid)
        self.assertEqual(self.request("POST", "/models/load", {"model": "b"}), (200, {"success": True}))
        self.assertEqual(len(self.starts()), 1)
        self.assertEqual(self.request("POST", "/models/load", {"model": "a"})[0], 200)
        self.assertEqual(len(self.starts()), 2)
        self.assertEqual(self.request("POST", "/models/load", {"model": "fail"})[0], 503)
        self.assertEqual(self.request("POST", "/models/load", {"model": "unknown"})[0], 404)
        self.assertEqual(self.request("POST", "/models/load", {})[0], 400)
        self.infer("a")

    def loading(self, count):
        """The processes that began a slow load, once there are this many."""
        deadline, pids = time.monotonic() + 8, []
        while len(pids) < count and time.monotonic() < deadline:
            time.sleep(0.02)
            if self.events.exists():
                pids = [e["pid"] for e in map(json.loads, self.events.read_text().splitlines()) if e["event"] == "loading"]
        self.assertEqual(len(pids), count)
        return pids

    def test_nobody_waits_for_a_load_that_is_no_longer_wanted(self):
        self.stop()
        self.events.unlink(missing_ok=True)
        os.environ["MOEMETAL_ROUTER_TEST_SLOW_START"] = "30"
        self.addCleanup(os.environ.pop, "MOEMETAL_ROUTER_TEST_SLOW_START", None)
        self.start()
        self.loading(1)
        start = time.monotonic()
        self.stop()
        self.assertLess(time.monotonic() - start, 3, "the server stops during a load")
        del self.config["load-on-startup"]
        self.path.write_text(json.dumps(self.config))
        self.start()
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        conn.request("POST", "/models/load", json.dumps({"model": "a"}), {"Content-Type": "application/json"})
        pids = self.loading(2)
        conn.close()
        start = time.monotonic()
        self.assertEqual(self.request("POST", "/models/load", {"model": "fail"})[0], 503)
        self.assertLess(time.monotonic() - start, 5, "the client that asked for the other model is gone")
        self.assertEqual(self.starts(), [])
        for pid in pids:
            self.assertRaises(ProcessLookupError, os.kill, pid, 0)

    def test_waits_for_the_answer_in_progress(self):
        self.assertEqual(self.request("POST", "/models/load", {"model": "b"})[0], 200)
        with concurrent.futures.ThreadPoolExecutor() as pool:
            answer = pool.submit(self.request, "POST", "/v1/chat/completions", {"model": "b", "messages": [], "delay": 1.5})
            time.sleep(0.7)
            self.assertEqual(self.request("POST", "/models/load", {"model": "a"})[0], 200)
            self.assertTrue(answer.done())
            self.assertEqual(answer.result()[0], 200)

    def test_fitting_is_off_only_when_it_could_change_nothing(self):
        args = self.config["models"]["a"]["args"]
        for change, expected in (({"n-gpu-layers": 99, "ctx-size": 2048}, "off"), ({"ctx-size": "8192"}, "off"), ({"ctx-size": 0}, None),
                                 ({"n-gpu-layers": -1}, None), ({"n-gpu-layers": "auto"}, None)):
            self.stop()
            args.update({"n-gpu-layers": 99, "ctx-size": 2048, **change})
            self.path.write_text(json.dumps(self.config))
            self.start()
            self.assertEqual(self.infer("a")["args"].get("--fit"), expected)

    def test_the_real_worker_knows_every_option(self):
        """The fake worker takes anything. The real one must get as far as opening the model, which does not exist here."""
        self.stop()
        self.config["save-conversation"] = True
        self.config["models"]["a"]["args"].update({"n-gpu-layers": 99, "ctx-size": 2048})
        self.path.write_text(json.dumps(self.config))
        self.start()
        args = self.infer("a")["args"]
        self.assertTrue({"--fit", "--slot-save-path"} <= args.keys())
        command = [BINARY, "--worker"] + [x for k, v in args.items() for x in ([k] if v is True else [k, v])]
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("option", result.stderr)
        self.assertIn("failed to open GGUF file", result.stderr)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--fake-worker":
        sys.exit(fake_worker())
    BINARY = str(Path(sys.argv.pop(1)).resolve())
    unittest.main()
