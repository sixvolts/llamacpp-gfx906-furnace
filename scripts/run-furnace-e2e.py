#!/usr/bin/env python3
"""Tier 3 E2E regression suite for llama.cpp AMD HIP furnace forks.

Exercises real multi-family GGUF models (auto-discovered under --models-dir or explicit flags)
and live concurrent mixed-request llama-server sessions:
  1. test-shortlist-graph: MTP, DSpark, and DFlash2 shortlist + fallback + parity
  2. Multi-family model smoke & determinism:
       - Gemma 4 E4B (PLE, sliding-window KV, K-eq-V)
       - Gemma 4 26B-A4B + mmproj (multimodal vision + MoE via llama-mtmd-cli)
       - Gemma 4 31B + DFlash1 (speculative greedy parity vs baseline)
       - Qwen 3.5 0.8B (Gated DeltaNet recurrent + hybrid KV/RS)
       - Qwen 4 Exp 35B-A3B (split-shard mmap, Hadamard, DSV4-HC, MoE cache host vs in-graph vs direct-IO parity)
  3. Live llama-server concurrent mixed-request E2E (-np 4):
       - Simultaneous greedy, pure top_k=10, pure top_k=40, and top_p+JSON-schema+n_probs=5
       - Wave 2 with swapped request types on reused slots + clean SIGINT shutdown
       - Runs on a fast dense/recurrent model AND (if available) on MTP/DSpark speculative server

All real-model child processes are wrapped in systemd-run MemoryMax=24G when available.
Missing models on a host are skipped cleanly; any failing executed test exits non-zero.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any


_SYSTEMD_LIMIT_CACHE: bool | None = None


def use_systemd_memory_limit() -> bool:
    global _SYSTEMD_LIMIT_CACHE
    if _SYSTEMD_LIMIT_CACHE is not None:
        return _SYSTEMD_LIMIT_CACHE
    if not shutil.which("systemd-run"):
        _SYSTEMD_LIMIT_CACHE = False
        return False
    try:
        r = subprocess.run(
            ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=24G", "true"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
        _SYSTEMD_LIMIT_CACHE = (r.returncode == 0)
    except (subprocess.TimeoutExpired, OSError):
        _SYSTEMD_LIMIT_CACHE = False
    return _SYSTEMD_LIMIT_CACHE


def wrap_cmd(cmd: list[str], mem_limit: str = "24G") -> list[str]:
    if use_systemd_memory_limit():
        return ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={mem_limit}", *cmd]
    return cmd


def run_cmd(
    cmd: list[str],
    env_extra: dict[str, str] | None = None,
    timeout: int = 300,
    limit_mem: bool = True,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    full_cmd = wrap_cmd(cmd) if limit_mem else cmd
    try:
        return subprocess.run(
            full_cmd,
            env=env,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = e.stderr.decode("utf-8", "replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        return subprocess.CompletedProcess(full_cmd, 124, out, f"timed out after {timeout}s\n{err}")
    except OSError as e:
        return subprocess.CompletedProcess(full_cmd, 127, "", f"failed to launch {full_cmd[0]}: {e}")


def write_solid_png(path: Path, width: int = 32, height: int = 32, rgb: tuple[int, int, int] = (220, 30, 30)) -> None:
    """Write a valid RGB PNG using only Python stdlib."""
    def chunk(ctype: bytes, data: bytes) -> bytes:
        c = ctype + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_json(port: int, endpoint: str, body: dict[str, Any] | None = None, timeout: int = 120) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{endpoint}",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def first_existing(models_dir: Path, candidates: list[str]) -> Path | None:
    for rel in candidates:
        p = models_dir / rel
        if p.is_file():
            return p
    return None


class Runner:
    def __init__(self, bin_dir: Path):
        self.bin_dir = bin_dir
        self.passed: list[str] = []
        self.skipped: list[tuple[str, str]] = []
        self.failed: list[tuple[str, str]] = []

    def ok(self, name: str, note: str = "") -> None:
        self.passed.append(name)
        suffix = f" ({note})" if note else ""
        print(f"  [PASS] {name}{suffix}", flush=True)

    def skip(self, name: str, reason: str) -> None:
        self.skipped.append((name, reason))
        print(f"  [SKIP] {name}: {reason}", flush=True)

    def fail(self, name: str, reason: str) -> None:
        self.failed.append((name, reason))
        print(f"  [FAIL] {name}: {reason}", file=sys.stderr, flush=True)

    def bin(self, name: str) -> Path:
        return self.bin_dir / name

    def run_completion_text(
        self,
        model: Path,
        prompt: str,
        n_predict: int = 20,
        extra_args: list[str] | None = None,
        env_extra: dict[str, str] | None = None,
        timeout: int = 240,
    ) -> tuple[bool, str]:
        exe = self.bin("llama-completion")
        if not exe.is_file():
            return False, f"missing binary {exe}"
        cmd = [
            str(exe),
            "-m", str(model),
            "-ngl", "99",
            "-fa", "on",
            "-c", "1024",
            "-n", str(n_predict),
            "--temp", "0",
            "--seed", "1",
            "--no-display-prompt",
            "-no-cnv",
            "-p", prompt,
            *(extra_args or []),
        ]
        res = run_cmd(cmd, env_extra=env_extra, timeout=timeout)
        if res.returncode != 0:
            tail = (res.stderr or res.stdout)[-400:]
            return False, f"rc={res.returncode}: {tail}"
        out = res.stdout.strip()
        if not out:
            return False, "empty completion output"
        return True, out

    def check_shortlist_graph(self, label: str, mode: str, paths: list[Path | None]) -> None:
        exe = self.bin("test-shortlist-graph")
        if not exe.is_file():
            self.fail(label, f"missing binary {exe}")
            return
        if any(p is None or not p.is_file() for p in paths):
            self.skip(label, "model file(s) not present")
            return
        cmd = [str(exe), mode, *[str(p) for p in paths if p is not None]]
        t0 = time.monotonic()
        res = run_cmd(cmd, timeout=300)
        dt = time.monotonic() - t0
        if res.returncode != 0:
            tail = (res.stderr + "\n" + res.stdout)[-600:]
            self.fail(label, f"rc={res.returncode} ({dt:.1f}s): {tail}")
        else:
            self.ok(label, f"{dt:.1f}s")

    def check_greedy_determinism(self, label: str, model: Path | None, prompt: str, n_predict: int = 20) -> None:
        if model is None:
            self.skip(label, "model not present")
            return
        t0 = time.monotonic()
        ok1, out1 = self.run_completion_text(model, prompt, n_predict=n_predict)
        if not ok1:
            self.fail(label, f"run1: {out1}")
            return
        ok2, out2 = self.run_completion_text(model, prompt, n_predict=n_predict)
        if not ok2:
            self.fail(label, f"run2: {out2}")
            return
        dt = time.monotonic() - t0
        if out1 != out2:
            self.fail(label, f"non-deterministic greedy output:\n  run1={out1!r}\n  run2={out2!r}")
        else:
            self.ok(label, f"{dt:.1f}s, {len(out1)} chars")

    def check_vision_smoke(self, label: str, model: Path | None, mmproj: Path | None) -> None:
        exe = self.bin("llama-mtmd-cli")
        if model is None or mmproj is None:
            self.skip(label, "model or mmproj not present")
            return
        if not exe.is_file():
            self.skip(label, f"{exe.name} not built")
            return
        with tempfile.TemporaryDirectory() as td:
            img = Path(td) / "red.png"
            write_solid_png(img, 32, 32, (220, 20, 20))
            t0 = time.monotonic()
            res = run_cmd(
                [
                    str(exe),
                    "-m", str(model),
                    "--mmproj", str(mmproj),
                    "-ngl", "99",
                    "-fa", "on",
                    "-c", "2048",
                    "-n", "16",
                    "--temp", "0",
                    "--image", str(img),
                    "--jinja",
                    "-p", "What color is this solid image? <__media__>",
                ],
                timeout=240,
            )
            dt = time.monotonic() - t0
            if res.returncode != 0:
                self.fail(label, f"rc={res.returncode}: {(res.stderr or res.stdout)[-400:]}")
                return
            out = res.stdout.strip()
            if len(out) < 3:
                self.fail(label, f"empty vision output: {out!r}")
                return
            self.ok(label, f"{dt:.1f}s")

    def run_server_single_completion(
        self,
        model: Path,
        prompt: str,
        n_predict: int = 24,
        extra_args: list[str] | None = None,
    ) -> tuple[bool, str]:
        exe = self.bin("llama-server")
        if not exe.is_file():
            return False, f"missing binary {exe}"
        port = find_free_port()
        cmd = wrap_cmd([
            str(exe),
            "-m", str(model),
            "-ngl", "99",
            "-fa", "on",
            "-c", "2048",
            "-np", "1",
            "--host", "127.0.0.1",
            "--port", str(port),
            *(extra_args or []),
        ])
        log_path: Path | None = None
        proc: subprocess.Popen[Any] | None = None
        try:
            with tempfile.NamedTemporaryFile(mode="w+", prefix="furnace-cmp-", suffix=".log", delete=False) as logf:
                log_path = Path(logf.name)
                proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 180.0
            ready = False
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    return False, f"server exited (rc={proc.returncode}): {log_path.read_text(errors='replace')[-400:]}"
                try:
                    if http_json(port, "/health", timeout=5).get("status") == "ok":
                        ready = True
                        break
                except (OSError, urllib.error.URLError, TimeoutError, http.client.HTTPException, json.JSONDecodeError):
                    pass
                time.sleep(0.5)
            if not ready:
                return False, "server /health timed out"
            res = http_json(
                port,
                "/completion",
                {
                    "prompt": prompt,
                    "n_predict": n_predict,
                    "temperature": 0.0,
                    "top_k": 1,
                    "seed": 1,
                    "cache_prompt": False,
                },
                timeout=180,
            )
            content = res.get("content", "")
            if not isinstance(content, str) or not content:
                return False, f"empty completion: {res}"
            return True, content
        except (OSError, urllib.error.URLError, TimeoutError, http.client.HTTPException, json.JSONDecodeError) as e:
            return False, f"HTTP/process error: {e}"
        finally:
            if proc is not None and proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            if log_path is not None:
                try:
                    log_path.unlink()
                except OSError:
                    pass

    def check_dflash1_parity(self, label: str, target: Path | None, draft: Path | None) -> None:
        if target is None or draft is None:
            self.skip(label, "target or DFlash1 draft not present")
            return
        prompt = "Count from 1 to 20 separated by spaces: 1 2 3 4 5 6 7 8 9 10"
        t0 = time.monotonic()
        ok_base, out_base = self.run_server_single_completion(target, prompt, n_predict=24)
        if not ok_base:
            self.fail(label, f"baseline: {out_base}")
            return
        ok_spec, out_spec = self.run_server_single_completion(
            target, prompt, n_predict=24,
            extra_args=["-md", str(draft), "--spec-draft-n-max", "6"],
        )
        if not ok_spec:
            self.fail(label, f"dflash1: {out_spec}")
            return
        dt = time.monotonic() - t0
        if out_base != out_spec:
            self.fail(label, f"DFlash1 greedy diverged from baseline:\n  base={out_base!r}\n  spec={out_spec!r}")
        else:
            self.ok(label, f"{dt:.1f}s, exact greedy match")

    def check_moe_cache_parity(self, label: str, model: Path | None) -> None:
        if model is None:
            self.skip(label, "Qwen4-35B-A3B model not present")
            return
        prompt = "The capital of France is"
        base_args = ["-cmoe", "--moe-cache-mib", "4096"]
        modes = [
            ("host",     {"LLAMA_MOE_CACHE_IN_GRAPH": "0", "LLAMA_MOE_CACHE_DIRECT_IO": "0"}),
            ("in-graph", {"LLAMA_MOE_CACHE_IN_GRAPH": "1", "LLAMA_MOE_CACHE_DIRECT_IO": "0"}),
            ("directio", {"LLAMA_MOE_CACHE_IN_GRAPH": "0", "LLAMA_MOE_CACHE_DIRECT_IO": "1"}),
        ]
        outputs: dict[str, str] = {}
        t0 = time.monotonic()
        for mname, env_m in modes:
            ok, out = self.run_completion_text(
                model, prompt, n_predict=16, extra_args=base_args, env_extra=env_m, timeout=300
            )
            if not ok:
                self.fail(label, f"mode {mname} failed: {out}")
                return
            outputs[mname] = out
        dt = time.monotonic() - t0
        if outputs["host"] != outputs["in-graph"] or outputs["host"] != outputs["directio"]:
            self.fail(
                label,
                f"MoE cache mode divergence:\n  host={outputs['host']!r}\n  in-graph={outputs['in-graph']!r}\n  directio={outputs['directio']!r}",
            )
        else:
            self.ok(label, f"{dt:.1f}s, host==in-graph==directio exact match")

    def check_live_server(self, label: str, model: Path | None, extra_args: list[str] | None = None) -> None:
        exe = self.bin("llama-server")
        if model is None:
            self.skip(label, "model not present")
            return
        if not exe.is_file():
            self.fail(label, f"missing binary {exe}")
            return

        port = find_free_port()
        cmd = wrap_cmd([
            str(exe),
            "-m", str(model),
            "-ngl", "99",
            "-fa", "on",
            "-c", "4096",
            "-np", "4",
            "--host", "127.0.0.1",
            "--port", str(port),
            *(extra_args or []),
        ])

        t0 = time.monotonic()
        log_path: Path | None = None
        proc: subprocess.Popen[Any] | None = None
        try:
            with tempfile.NamedTemporaryFile(mode="w+", prefix="furnace-srv-", suffix=".log", delete=False) as logf:
                log_path = Path(logf.name)
                proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)

            # Wait for /health == ok
            deadline = time.monotonic() + 180.0
            ready = False
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    tail = log_path.read_text(errors="replace")[-600:]
                    self.fail(label, f"server exited prematurely (rc={proc.returncode}): {tail}")
                    return
                try:
                    if http_json(port, "/health", timeout=5).get("status") == "ok":
                        ready = True
                        break
                except (OSError, urllib.error.URLError, TimeoutError, http.client.HTTPException, json.JSONDecodeError):
                    pass
                time.sleep(0.5)
            if not ready:
                self.fail(label, "server /health timed out")
                return

            schema = {
                "type": "object",
                "properties": {"answer": {"type": "string"}, "ok": {"type": "boolean"}},
                "required": ["answer", "ok"],
                "additionalProperties": False,
            }

            wave1 = [
                ("greedy",    {"prompt": "Count 1 2 3 4", "n_predict": 16, "temperature": 0.0, "top_k": 1, "cache_prompt": False}),
                ("topk10",    {"prompt": "Write a short haiku about mountains:", "n_predict": 20, "temperature": 0.7, "top_k": 10, "top_p": 1.0, "min_p": 0.0, "seed": 11, "cache_prompt": False}),
                ("topk40",    {"prompt": "List three prime numbers:", "n_predict": 20, "temperature": 0.7, "top_k": 40, "top_p": 1.0, "min_p": 0.0, "seed": 22, "cache_prompt": False}),
                ("schema_np", {"prompt": "Return JSON with answer and ok:", "n_predict": 32, "temperature": 0.2, "top_p": 0.9, "n_probs": 5, "json_schema": schema, "cache_prompt": False}),
            ]
            # Wave 2 swaps request order/types on reused slots to catch stale slot/shortlist/rs_idx state
            wave2 = [
                ("w2_schema", {"prompt": "Return JSON with answer and ok:", "n_predict": 32, "temperature": 0.0, "n_probs": 5, "json_schema": schema, "cache_prompt": False}),
                ("w2_topk40", {"prompt": "Name two planets in the solar system:", "n_predict": 20, "temperature": 0.7, "top_k": 40, "top_p": 1.0, "min_p": 0.0, "seed": 33, "cache_prompt": False}),
                ("w2_greedy", {"prompt": "2 + 2 =", "n_predict": 12, "temperature": 0.0, "top_k": 1, "cache_prompt": False}),
                ("w2_topk10", {"prompt": "The color of the sky is", "n_predict": 16, "temperature": 0.6, "top_k": 10, "top_p": 1.0, "min_p": 0.0, "seed": 44, "cache_prompt": False}),
            ]

            def run_wave(wave: list[tuple[str, dict[str, Any]]]) -> str | None:
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(wave)) as ex:
                    futs = {name: ex.submit(http_json, port, "/completion", body, 120) for name, body in wave}
                    for name, fut in futs.items():
                        try:
                            res = fut.result()
                        except (OSError, urllib.error.URLError, TimeoutError, http.client.HTTPException, json.JSONDecodeError) as e:
                            return f"{name}: request error: {e}"
                        content = res.get("content", "")
                        if not isinstance(content, str) or len(content) == 0:
                            return f"{name}: empty content in {res}"
                        if "schema" in name:
                            try:
                                parsed = json.loads(content)
                            except json.JSONDecodeError as e:
                                return f"{name}: invalid JSON schema output {content!r}: {e}"
                            if (
                                not isinstance(parsed, dict)
                                or set(parsed.keys()) != {"answer", "ok"}
                                or not isinstance(parsed["answer"], str)
                                or not isinstance(parsed["ok"], bool)
                            ):
                                return f"{name}: JSON violates schema: {parsed!r}"
                            probs = res.get("completion_probabilities")
                            top_list = (probs[0].get("top_logprobs") or probs[0].get("top_probs") or []) if probs else []
                            if len(top_list) != 5:
                                return f"{name}: expected n_probs=5, got len={len(top_list)} in {probs!r}"
                return None

            err = run_wave(wave1)
            if err:
                self.fail(label, f"wave1: {err}")
                return
            err = run_wave(wave2)
            if err:
                self.fail(label, f"wave2: {err}")
                return

            # Also test /v1/chat/completions with enable_thinking=false
            chat_res = http_json(
                port,
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "Reply with OK."}],
                    "max_tokens": 16,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=120,
            )
            choices = chat_res.get("choices", [])
            msg = choices[0].get("message", {}) if choices else {}
            if not msg or not (msg.get("content") or msg.get("reasoning_content")):
                self.fail(label, f"/v1/chat/completions empty message: {chat_res}")
                return

            # Verify clean SIGINT shutdown (exercises async-signal-safe server.cpp handler)
            proc.send_signal(signal.SIGINT)
            try:
                rc = proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                self.fail(label, "server hung on SIGINT shutdown (>15s)")
                return
            if rc not in (0, -signal.SIGINT, 130):
                tail = log_path.read_text(errors="replace")[-400:]
                self.fail(label, f"unclean SIGINT exit rc={rc}: {tail}")
                return

            dt = time.monotonic() - t0
            self.ok(label, f"{dt:.1f}s, 2x4 concurrent + chat + clean SIGINT")
        except (OSError, urllib.error.URLError, TimeoutError, http.client.HTTPException, json.JSONDecodeError) as e:
            self.fail(label, f"server E2E error: {e}")
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait()
            if log_path is not None:
                try:
                    log_path.unlink()
                except OSError:
                    pass


def main() -> int:
    ap = argparse.ArgumentParser(description="Tier 3 multi-model & live-server E2E test suite")
    ap.add_argument("--build-dir", required=True, help="CMake build directory (containing bin/)")
    ap.add_argument("--models-dir", default="/home/sixvolts/models", help="Root directory for auto-discovered GGUF models")
    ap.add_argument("--mtp-model", default="", help="Override MTP GGUF model path")
    ap.add_argument("--dspark-target", default="", help="Override DSpark target GGUF path")
    ap.add_argument("--dspark-draft", default="", help="Override DSpark draft GGUF path")
    ap.add_argument("--dflash2-target", default="", help="Override DFlash2 target GGUF path")
    ap.add_argument("--dflash2-draft", default="", help="Override DFlash2 draft GGUF path")
    ap.add_argument("--only-server", action="store_true", help="Run only live llama-server E2E tests")
    ap.add_argument("--only-shortlist", action="store_true", help="Run only test-shortlist-graph tests")
    ap.add_argument("--skip-moe-cache", action="store_true", help="Skip 35B Qwen4 MoE cache parity check")
    args = ap.parse_args()

    # Validate explicit model overrides fail fast instead of silently skipping or mixing pairs
    def require_override(flag: str, val: str) -> Path:
        p = Path(val)
        if not p.is_file():
            ap.error(f"{flag}: file not found: {val}")
        return p

    if bool(args.dspark_target) != bool(args.dspark_draft):
        ap.error("--dspark-target and --dspark-draft must be provided together")
    if bool(args.dflash2_target) != bool(args.dflash2_draft):
        ap.error("--dflash2-target and --dflash2-draft must be provided together")

    bin_dir = Path(args.build_dir).resolve() / "bin"
    models_dir = Path(args.models_dir)
    r = Runner(bin_dir)

    # Resolve model paths (explicit override > auto-discovery under models_dir)
    mtp_model = require_override("--mtp-model", args.mtp_model) if args.mtp_model else first_existing(models_dir, [
        "qwen-3.8-27B/Qwen3.8-27B-UD-Q4_K_XL.gguf",
        "qwen-3.8-27B/Qwen3.8-27B-UD-Q8_K_XL.gguf",
    ])
    dspark_target = require_override("--dspark-target", args.dspark_target) if args.dspark_target else first_existing(models_dir, [
        "inkling-2-mini/Inkling-2-Mini-UD-Q4_K_XL.gguf",
    ])
    dspark_draft = require_override("--dspark-draft", args.dspark_draft) if args.dspark_draft else first_existing(models_dir, [
        "inkling-2-mini/dspark-Inkling-2-Mini-Q8_0.gguf",
    ])
    dflash2_target = require_override("--dflash2-target", args.dflash2_target) if args.dflash2_target else first_existing(models_dir, [
        "muse-glimmer-1.5-30b/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
    ])
    dflash2_draft = require_override("--dflash2-draft", args.dflash2_draft) if args.dflash2_draft else first_existing(models_dir, [
        "muse-glimmer-1.5-30b/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
    ])
    gemma4_e4b = first_existing(models_dir, ["gemma4-E4B/gemma-4-E4B-it-UD-Q4_K_XL.gguf"])
    gemma4_26b = first_existing(models_dir, ["gemma4-26B/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"])
    gemma4_26b_mmproj = first_existing(models_dir, ["mmproj/gemma4-26B-mmproj-F16.gguf"])
    gemma4_31b = first_existing(models_dir, ["gemma4-31B/gemma-4-31B-it-UD-Q4_K_XL.gguf"])
    gemma4_31b_dflash1 = first_existing(models_dir, ["gemma4-31B/gemma4-31b-it-dflash-Q8_0.gguf"])
    qwen35_08b = first_existing(models_dir, ["qwen-3.5-0.8B/Qwen3.5-0.8B-UD-Q4_K_XL.gguf"])
    qwen4_35b = first_existing(models_dir, ["qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"])

    print(f"=== Furnace Tier 3 E2E Suite (bin={bin_dir}, mem_limit={use_systemd_memory_limit()}) ===", flush=True)

    if not args.only_server:
        print("--- Suite A: Shortlist Graph Integration (MTP / DSpark / DFlash2) ---", flush=True)
        r.check_shortlist_graph("shortlist-graph MTP",     "mtp",     [mtp_model])
        r.check_shortlist_graph("shortlist-graph DSpark",  "dspark",  [dspark_target, dspark_draft])
        r.check_shortlist_graph("shortlist-graph DFlash2", "dflash2", [dflash2_target, dflash2_draft])

    if not args.only_server and not args.only_shortlist:
        print("--- Suite B: Multi-Family Model Smoke & Parity ---", flush=True)
        r.check_greedy_determinism("Qwen3.5-0.8B (GDN recurrent)", qwen35_08b, "The quick brown fox")
        r.check_greedy_determinism("Gemma4-E4B (PLE + SWA + K-eq-V)", gemma4_e4b, "The quick brown fox")
        r.check_vision_smoke("Gemma4-26B-A4B + mmproj (vision + MoE)", gemma4_26b, gemma4_26b_mmproj)
        r.check_dflash1_parity("Gemma4-31B + DFlash1 speculative parity", gemma4_31b, gemma4_31b_dflash1)
        if not args.skip_moe_cache:
            r.check_moe_cache_parity("Qwen4-35B-A3B MoE cache (host==in-graph==directio)", qwen4_35b)

    if not args.only_shortlist:
        print("--- Suite C: Live llama-server Concurrent Mixed-Request E2E (-np 4) ---", flush=True)
        fast_model = qwen35_08b or gemma4_e4b
        r.check_live_server("llama-server concurrent mixed (-np 4, fast)", fast_model)
        if dspark_target and dspark_draft:
            r.check_live_server(
                "llama-server concurrent mixed (-np 4, Inkling+DSpark)",
                dspark_target,
                extra_args=["-md", str(dspark_draft), "--spec-draft-n-max", "6"],
            )
        elif mtp_model:
            r.check_live_server(
                "llama-server concurrent mixed (-np 4, MTP)",
                mtp_model,
                extra_args=["--spec-draft-n-max", "3"],
            )

    print(
        f"=== Tier 3 Summary: {len(r.passed)} passed, {len(r.skipped)} skipped, {len(r.failed)} failed ===",
        flush=True,
    )
    if r.failed:
        for name, reason in r.failed:
            print(f"  FAILED: {name}: {reason}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
