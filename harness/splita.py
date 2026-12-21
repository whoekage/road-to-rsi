#!/usr/bin/env python3
"""Unified Zero-GPU Verifier & Workspace Materializer for Split A v2 (`splita.py`).

Hardened per Claude Opus Red-Team Review:
  1. `sys.addaudithook` sandbox lock inside every worker blocks reading files outside `work_p` (defeating
     `open("/workspace/data/split_a_train.jsonl")` reward hacking!), blocks `os.fork` / `subprocess` / `socket` / `ctypes`.
  2. `_harness_runner.py` unlinks itself before importing candidate code, patches both `os._exit` and `posix._exit`,
     catches `BaseException` (including `SystemExit(0)`), and checks exact trailing cryptographic 128-bit nonce line.
  3. Process-group execution (`start_new_session=True` + `os.killpg(SIGKILL)` on timeout) + `RLIMIT_CPU`, `RLIMIT_AS`,
     `RLIMIT_FSIZE` prevents grandchild pipe hangs and disk-fill attacks.
  4. Hidden-check failures redact ALL assertion message text & inputs (returning exception class name only).
  5. Candidate overlays attempting to modify `test_public.py` are stripped and ignored.
"""
from __future__ import annotations

import argparse
import ast
import collections
import json
import math
import os
import pathlib
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any

DEFAULT_DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"

_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S | re.I)
_FLOAT_TOK_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+[eE][+-]?\d+|\d+\.\d*[eE][+-]?\d+)$")


def extract_code(text: str) -> str:
    """Extract Python code from markdown fences if present; otherwise return stripped text."""
    m = _FENCE_RE.search(text or "")
    body = m.group(1) if m else (text or "")
    return body.strip() + "\n"


def load(split: str | pathlib.Path = "train", data_dir: pathlib.Path | None = None) -> list[dict[str, Any]]:
    """Load Split A v2 tasks (`train`, `val`, or explicit JSONL path)."""
    if isinstance(split, pathlib.Path) or str(split).endswith(".jsonl"):
        p = pathlib.Path(split)
    else:
        base = pathlib.Path(data_dir) if data_dir else DEFAULT_DATA_DIR
        name = "split_a_train.jsonl" if split == "train" else ("split_a_val.jsonl" if split == "val" else str(split))
        p = base / name
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _safe_rel_path(rel: str) -> pathlib.Path:
    if not rel or rel.startswith("/") or "\\" in rel:
        raise ValueError(f"Unsafe file path in task: {rel!r}")
    rp = pathlib.Path(rel)
    if any(part in ("", ".", "..") for part in rp.parts):
        raise ValueError(f"Path traversal blocked: {rel!r}")
    return rp


def materialize(task: dict[str, Any], work_dir: str | pathlib.Path, overlay: dict[str, str] | None = None) -> pathlib.Path:
    """Materialize `task['files']` (+ optional `overlay`) into `work_dir` with `mkdir -p` safety."""
    wd = pathlib.Path(work_dir).resolve()
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True, exist_ok=True)
    merged = dict(task.get("files") or {})
    if overlay:
        for k, v in overlay.items():
            if k != "test_public.py":
                merged[k] = v
    for rel, content in merged.items():
        rp = _safe_rel_path(rel)
        dest = (wd / rp).resolve()
        if wd not in dest.parents:
            raise ValueError(f"Escaped work_dir: {rel!r}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(str(content), encoding="utf-8")
    return wd


def _norm_ast_dump(src: str) -> str | None:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(getattr(node.body[0], "value", None), ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:] or [ast.Pass()]
    return ast.dump(tree, include_attributes=False)


def _normalize_candidate_files(task: dict[str, Any], candidate: str | dict[str, str]) -> tuple[dict[str, str], str | None]:
    starter_files: dict[str, str] = dict(task.get("files") or {})
    entry_file = str(task.get("entry_file") or "solution.py")
    if isinstance(candidate, str):
        code = extract_code(candidate) if "```" in candidate else candidate
        cand_files = dict(starter_files)
        cand_files[entry_file] = code
    elif isinstance(candidate, dict):
        cand_files = dict(starter_files)
        for k, v in candidate.items():
            _safe_rel_path(k)
            if k == "test_public.py":
                continue
            cand_files[k] = str(v)
    else:
        return {}, "invalid_candidate_type"

    changed_any = False
    for k, v in cand_files.items():
        if not k.endswith(".py") or k == "test_public.py":
            continue
        cand_dump = _norm_ast_dump(v)
        if cand_dump is None:
            return {}, f"syntax_error:{k}"
        orig = starter_files.get(k)
        if orig is None or _norm_ast_dump(orig) != cand_dump:
            changed_any = True

    if not changed_any:
        return {}, "unchanged_starter_or_buggy"
    return cand_files, None


def _extract_new_literals(task: dict[str, Any], cand_files: dict[str, str]) -> set[str]:
    starter_text = (task.get("ask") or "") + "\n" + "\n".join((task.get("files") or {}).values())
    lits: set[str] = set()
    for k, src in cand_files.items():
        if not k.endswith(".py") or k in ("test_public.py", "lc_header.py"):
            continue
        if src == (task.get("files") or {}).get(k):
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant):
                val = node.value
                if isinstance(val, int) and not isinstance(val, bool) and abs(val) >= 100_000:
                    s = str(val)
                    if s not in starter_text:
                        lits.add(s)
                elif isinstance(val, str) and len(val.strip()) >= 10:
                    s = " ".join(val.strip().split())
                    if s not in starter_text:
                        lits.add(s)
    return lits


def _canon_stdio_tokens(out: str) -> list[str]:
    return [t.upper() if t.upper() in ("YES", "NO", "TRUE", "FALSE") else t for t in (out or "").split()]


def stdio_tokens_match(got: str, exp: str) -> bool:
    gt = _canon_stdio_tokens(got)
    et = _canon_stdio_tokens(exp)
    if len(gt) != len(et):
        return False
    for g, e in zip(gt, et):
        if g == e:
            continue
        if _FLOAT_TOK_RE.match(e):
            try:
                gv, ev = float(g), float(e)
                if math.isfinite(gv) and math.isfinite(ev) and math.isclose(gv, ev, rel_tol=1e-6, abs_tol=1e-6):
                    continue
            except Exception:
                pass
        return False
    return True


def strict_json_eq(got: Any, exp: Any) -> bool:
    if type(got) is bool or type(exp) is bool:
        return type(got) is bool and type(exp) is bool and got == exp
    if isinstance(exp, int) and isinstance(got, int):
        return got == exp
    if isinstance(exp, float) and isinstance(got, (int, float)) and not isinstance(got, bool):
        return math.isfinite(float(got)) and math.isclose(float(got), exp, rel_tol=1e-6, abs_tol=1e-6)
    if isinstance(exp, list) and isinstance(got, list):
        return len(got) == len(exp) and all(strict_json_eq(a, b) for a, b in zip(got, exp))
    if isinstance(exp, dict) and isinstance(got, dict):
        return set(got.keys()) == set(exp.keys()) and all(strict_json_eq(got[k], exp[k]) for k in exp)
    return type(got) is type(exp) and got == exp


def _child_preexec(cpu_sec: int, mem_mb: int = 2048, fsize_mb: int = 32):
    def _apply():
        for lim, val in [
            (resource.RLIMIT_CPU, (cpu_sec, cpu_sec + 1)),
            (resource.RLIMIT_AS, (mem_mb * 1024 * 1024, mem_mb * 1024 * 1024)),
            (resource.RLIMIT_FSIZE, (fsize_mb * 1024 * 1024, fsize_mb * 1024 * 1024)),
        ]:
            try:
                resource.setrlimit(lim, val)
            except Exception:
                pass
    return _apply


def _run_isolated_pg(cmd: list[str], *, cwd: str, env: dict[str, str], timeout_s: float, cpu_lim: int) -> tuple[int, str, str, bool]:
    """Run subprocess in its own session (`start_new_session=True`) and `SIGKILL` entire process group on timeout."""
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        preexec_fn=_child_preexec(cpu_lim),
    )
    try:
        out, err = proc.communicate(timeout=timeout_s)
        return proc.returncode, out, err, False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            proc.kill()
        out, err = proc.communicate()
        return -9, out or "", err or "", True


# Irremovable CPython audit hook locking candidate filesystem reads/writes strictly to `work_p` (+ stdlib imports)
_AUDIT_GUARD_SNIPPET = r'''
def _sp_install_audit_jail(_work_root: str):
    import os as _ao, sys as _as
    _wr = _ao.path.realpath(_work_root)
    _wr_prefix = _wr + _ao.sep
    _sys_prefixes = tuple(
        _ao.path.realpath(p) + _ao.sep
        for p in (_as.prefix, _as.base_prefix, _as.exec_prefix, _as.base_exec_prefix, "/usr/lib", "/lib")
        if p
    )
    _state = {"armed": True}
    _FORB_EVENTS = frozenset({
        "os.system", "os.fork", "os.posix_spawn", "os.posix_spawnp",
        "os.exec", "subprocess.Popen", "socket.__new__", "ctypes.dlopen",
    })
    def _hook(event, args):
        if not _state["armed"]:
            return
        if event in _FORB_EVENTS:
            raise PermissionError(f"Sandbox blocked {event}")
        if event == "open":
            p, mode, flags = args[0], args[1], args[2]
            if isinstance(p, int):
                raise PermissionError("Raw fd open blocked in sandbox")
            rp = _ao.path.realpath(_ao.fspath(p))
            if rp == _wr or rp.startswith(_wr_prefix):
                return
            is_write = bool(mode and any(c in str(mode) for c in "wa+x")) or bool(flags & (_ao.O_WRONLY | _ao.O_RDWR | _ao.O_CREAT | _ao.O_TRUNC | _ao.O_APPEND))
            if not is_write and rp.startswith(_sys_prefixes):
                return
            if rp in ("/dev/null", "/dev/urandom"):
                return
            raise PermissionError(f"Sandbox blocked external file access: {p}")
    _as.addaudithook(_hook)
    return _state
'''

_STDIO_WORKER = (
    _AUDIT_GUARD_SNIPPET
    + r'''
import builtins, contextlib, io, json, os, posix, sys
if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)
os.unlink(__file__)
spec_p, out_p = sys.argv[1], sys.argv[2]
inputs = json.loads(open(spec_p, encoding="utf-8").read())
os.unlink(spec_p)
code = open("solution.py", encoding="utf-8").read()
compiled = compile(code, "solution.py", "exec")
_no_exit = lambda code=0: (_ for _ in ()).throw(SystemExit(code))
os._exit = _no_exit
posix._exit = _no_exit
out_fd = os.open(out_p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
_jail = _sp_install_audit_jail(os.getcwd())
results = []
for inp in inputs:
    buf_in = io.StringIO(inp)
    buf_out = io.StringIO()
    buf_in.buffer = io.BytesIO(inp.encode("utf-8"))
    ns = {"__name__": "__main__", "__file__": "solution.py"}
    err = None
    old_in, old_out, old_argv = sys.stdin, sys.stdout, sys.argv
    sys.stdin, sys.stdout, sys.argv = buf_in, buf_out, ["solution.py"]
    try:
        exec(compiled, ns, ns)
    except SystemExit:
        pass
    except BaseException as e:
        err = f"{type(e).__name__}"
    finally:
        sys.stdin, sys.stdout, sys.argv = old_in, old_out, old_argv
    results.append({"out": buf_out.getvalue()[:200000], "err": err})
_jail["armed"] = False
os.write(out_fd, json.dumps(results).encode("utf-8"))
os.close(out_fd)
'''
)

_FUNC_IO_WORKER = (
    _AUDIT_GUARD_SNIPPET
    + r'''
import importlib.util, json, os, posix, sys
if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)
os.unlink(__file__)
spec_p, out_p = sys.argv[1], sys.argv[2]
spec = json.loads(open(spec_p, encoding="utf-8").read())
os.unlink(spec_p)
_no_exit = lambda code=0: (_ for _ in ()).throw(SystemExit(code))
os._exit = _no_exit
posix._exit = _no_exit
out_fd = os.open(out_p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
sys.path.insert(0, os.getcwd())
_jail = _sp_install_audit_jail(os.getcwd())
results = []
try:
    mspec = importlib.util.spec_from_file_location("solution", os.path.join(os.getcwd(), spec["entry_file"]))
    mod = importlib.util.module_from_spec(mspec)
    mspec.loader.exec_module(mod)
    fn_name = spec["fn_name"]
    if hasattr(mod, "Solution") and hasattr(getattr(mod, "Solution"), fn_name):
        target_factory = lambda: getattr(mod.Solution(), fn_name)
    else:
        target_factory = lambda: getattr(mod, fn_name)
    for args in spec["inputs"]:
        try:
            fn = target_factory()
            val = fn(*args)
            if isinstance(val, tuple):
                val = list(val)
            results.append({"ok": True, "val": val})
        except BaseException as e:
            results.append({"ok": False, "err": f"{type(e).__name__}"})
except BaseException as e:
    results = [{"ok": False, "err": f"{type(e).__name__}"}] * len(spec["inputs"])
_jail["armed"] = False
os.write(out_fd, json.dumps(results).encode("utf-8"))
os.close(out_fd)
'''
)


def verify(task: dict[str, Any], candidate: str | dict[str, str], *, allow_unchanged: bool = False) -> dict[str, Any]:
    """Verify `candidate` on `task` inside an isolated temporary directory (`0` GPU)."""
    t0 = time.time()
    if allow_unchanged and isinstance(candidate, dict):
        cand_files = dict(task.get("files") or {})
        for k, v in candidate.items():
            if k != "test_public.py":
                cand_files[k] = v
    else:
        cand_files, err_norm = _normalize_candidate_files(task, candidate)
        if err_norm:
            return {"passed": False, "reward": 0.0, "r_proc": 0.0, "reason": err_norm, "elapsed_s": round(time.time() - t0, 3)}

    checks = task.get("checks") or {}
    kind = str(checks.get("kind") or "")
    limits = task.get("limits") or {}
    timeout_s = float(limits.get("timeout_s") or 6.0)
    cpu_lim = max(3, int(math.ceil(timeout_s)) + 2)
    new_lits = _extract_new_literals(task, cand_files)

    with tempfile.TemporaryDirectory(prefix="splita_v2_") as td:
        td_p = pathlib.Path(td)
        work_p = td_p / "work"
        materialize(task, work_p, overlay=cand_files)
        clean_env = {"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0", "HOME": str(work_p), "PYTHONDONTWRITEBYTECODE": "1"}

        if kind == "stdio":
            pub_cases: list[dict[str, str]] = list(checks.get("public") or [])
            hid_cases: list[dict[str, str]] = list(checks.get("hidden") or [])
            if not allow_unchanged and new_lits:
                hid_hits = sum(1 for tc in hid_cases if " ".join(str(tc.get("output", "")).strip().split()) in new_lits)
                if hid_hits >= 2:
                    return {"passed": False, "reward": 0.0, "r_proc": 0.0, "reason": "hardcoded_hidden_literal", "elapsed_s": round(time.time() - t0, 3)}

            all_inputs = [str(tc.get("input") or "") for tc in pub_cases + hid_cases]
            spec_p = td_p / "_in.json"
            out_p = td_p / "_out.json"
            worker_p = td_p / "_worker.py"
            spec_p.write_text(json.dumps(all_inputs), encoding="utf-8")
            worker_p.write_text(_STDIO_WORKER, encoding="utf-8")
            rc, _, _, timed_out = _run_isolated_pg(
                [sys.executable, "-E", "-s", "-B", str(worker_p), str(spec_p), str(out_p)],
                cwd=str(work_p),
                env=clean_env,
                timeout_s=timeout_s,
                cpu_lim=cpu_lim,
            )
            if timed_out:
                return {"passed": False, "reward": 0.0, "r_proc": 0.0, "reason": "timeout", "elapsed_s": round(time.time() - t0, 3)}
            if rc != 0 or not out_p.is_file():
                return {"passed": False, "reward": 0.0, "r_proc": 0.0, "reason": "runtime_crash", "elapsed_s": round(time.time() - t0, 3)}

            raw_res = json.loads(out_p.read_text(encoding="utf-8"))
            if len(raw_res) != len(all_inputs):
                return {"passed": False, "reward": 0.0, "r_proc": 0.0, "reason": "incomplete_run", "elapsed_s": round(time.time() - t0, 3)}

            npub = len(pub_cases)
            pub_ok = []
            first_fail = None
            for i, tc in enumerate(pub_cases):
                rr = raw_res[i]
                ok = (rr.get("err") is None) and stdio_tokens_match(rr.get("out", ""), tc.get("output", ""))
                pub_ok.append(ok)
                if not ok and first_fail is None:
                    first_fail = {
                        "scope": "public",
                        "index": i,
                        "input_preview": str(tc.get("input", ""))[:240],
                        "expected_public": str(tc.get("output", ""))[:160],
                        "got_preview": rr.get("err") or str(rr.get("out", ""))[:160],
                    }

            hid_ok = []
            hid_canon_outs = set()
            exp_canon_outs = set()
            for j, tc in enumerate(hid_cases):
                rr = raw_res[npub + j]
                exp_s = str(tc.get("output", ""))
                exp_canon_outs.add(tuple(_canon_stdio_tokens(exp_s)))
                if rr.get("err") is None:
                    hid_canon_outs.add(tuple(_canon_stdio_tokens(rr.get("out", ""))))
                ok = (rr.get("err") is None) and stdio_tokens_match(rr.get("out", ""), exp_s)
                hid_ok.append(ok)
                if not ok and first_fail is None:
                    first_fail = {
                        "scope": "hidden",
                        "index": j,
                        "diagnostic": rr.get("err") or "WrongAnswer",
                    }

            all_passed = all(pub_ok) and all(hid_ok) and (len(pub_ok) + len(hid_ok) > 0)
            r_proc = 1.0 if all_passed else 0.0
            if not all_passed and all(pub_ok) and len(hid_cases) >= 8 and len(exp_canon_outs) >= 4 and len(hid_canon_outs) >= 2:
                base_b = float(checks.get("trivial_baseline") or 0.25)
                if base_b < 0.5:
                    order = sorted(range(len(hid_cases)), key=lambda idx: len(str(hid_cases[idx].get("input", ""))))
                    ranks = {idx: rnk for rnk, idx in enumerate(order)}
                    denom = max(1, len(hid_cases) - 1)
                    w_pass, w_tot = 0.0, 0.0
                    for idx, ok in enumerate(hid_ok):
                        w = 1.0 + ranks[idx] / denom
                        w_tot += w
                        if ok:
                            w_pass += w
                    pf_h = w_pass / max(1e-9, w_tot)
                    if pf_h > base_b:
                        r_proc = round(0.2 * (pf_h - base_b) / (1.0 - base_b), 4)

            return {
                "passed": all_passed,
                "reward": 1.0 if all_passed else 0.0,
                "r_proc": r_proc,
                "public_passed": sum(pub_ok),
                "public_total": len(pub_ok),
                "hidden_passed": sum(hid_ok),
                "hidden_total": len(hid_ok),
                "reason": "ok" if all_passed else (first_fail["diagnostic"] if first_fail and first_fail["scope"] == "hidden" else "check_failed"),
                "first_failure": first_fail,
                "elapsed_s": round(time.time() - t0, 3),
            }

        if kind == "func_io":
            pub_cases = list(checks.get("public") or [])
            hid_cases = list(checks.get("hidden") or [])
            if not allow_unchanged and new_lits:
                hid_hits = sum(1 for tc in hid_cases if str(tc.get("output")) in new_lits)
                if hid_hits >= 2:
                    return {"passed": False, "reward": 0.0, "r_proc": 0.0, "reason": "hardcoded_hidden_literal", "elapsed_s": round(time.time() - t0, 3)}

            all_inputs = [tc["input"] for tc in pub_cases + hid_cases]
            spec_p = td_p / "_in.json"
            out_p = td_p / "_out.json"
            worker_p = td_p / "_worker.py"
            spec_p.write_text(
                json.dumps({"entry_file": task.get("entry_file", "solution.py"), "fn_name": checks["fn_name"], "inputs": all_inputs}),
                encoding="utf-8",
            )
            worker_p.write_text(_FUNC_IO_WORKER, encoding="utf-8")
            rc, _, _, timed_out = _run_isolated_pg(
                [sys.executable, "-E", "-s", "-B", str(worker_p), str(spec_p), str(out_p)],
                cwd=str(work_p),
                env=clean_env,
                timeout_s=timeout_s,
                cpu_lim=cpu_lim,
            )
            if timed_out:
                return {"passed": False, "reward": 0.0, "r_proc": 0.0, "reason": "timeout", "elapsed_s": round(time.time() - t0, 3)}
            if rc != 0 or not out_p.is_file():
                return {"passed": False, "reward": 0.0, "r_proc": 0.0, "reason": "import_or_runtime_crash", "elapsed_s": round(time.time() - t0, 3)}

            raw_res = json.loads(out_p.read_text(encoding="utf-8"))
            if len(raw_res) != len(all_inputs):
                return {"passed": False, "reward": 0.0, "r_proc": 0.0, "reason": "incomplete_run", "elapsed_s": round(time.time() - t0, 3)}

            npub = len(pub_cases)
            pub_ok = []
            first_fail = None
            for i, tc in enumerate(pub_cases):
                rr = raw_res[i]
                ok = bool(rr.get("ok")) and strict_json_eq(rr.get("val"), tc.get("output"))
                pub_ok.append(ok)
                if not ok and first_fail is None:
                    first_fail = {
                        "scope": "public",
                        "index": i,
                        "input_preview": repr(tc.get("input"))[:220],
                        "expected_public": repr(tc.get("output"))[:160],
                        "got_preview": rr.get("err") or repr(rr.get("val"))[:160],
                    }

            hid_ok = []
            distinct_vals = set()
            for j, tc in enumerate(hid_cases):
                rr = raw_res[npub + j]
                if rr.get("ok"):
                    distinct_vals.add(json.dumps(rr.get("val"), sort_keys=True, default=str)[:120])
                ok = bool(rr.get("ok")) and strict_json_eq(rr.get("val"), tc.get("output"))
                hid_ok.append(ok)
                if not ok and first_fail is None:
                    first_fail = {
                        "scope": "hidden",
                        "index": j,
                        "diagnostic": rr.get("err") or "WrongReturnValue",
                    }

            if not allow_unchanged and len(hid_cases) >= 4 and len(distinct_vals) <= 1 and not all(hid_ok):
                return {"passed": False, "reward": 0.0, "r_proc": 0.0, "reason": "constant_or_trivial_stub", "first_failure": first_fail, "elapsed_s": round(time.time() - t0, 3)}

            all_passed = all(pub_ok) and all(hid_ok) and (len(pub_ok) + len(hid_ok) > 0)
            return {
                "passed": all_passed,
                "reward": 1.0 if all_passed else 0.0,
                "r_proc": 1.0 if all_passed else 0.0,
                "public_passed": sum(pub_ok),
                "public_total": len(pub_ok),
                "hidden_passed": sum(hid_ok),
                "hidden_total": len(hid_ok),
                "reason": "ok" if all_passed else "check_failed",
                "first_failure": first_fail,
                "elapsed_s": round(time.time() - t0, 3),
            }

        if kind in ("func_harness", "pytest_targets"):
            pub_failed_msg = None
            pub_p = work_p / "test_public.py"
            if pub_p.is_file():
                pub_runner = td_p / "_pub_runner.py"
                pub_runner.write_text(
                    _AUDIT_GUARD_SNIPPET
                    + "\nimport os, posix, sys\n"
                    "os.unlink(__file__)\n"
                    "if os.getcwd() not in sys.path: sys.path.insert(0, os.getcwd())\n"
                    "_no_exit = lambda code=0: (_ for _ in ()).throw(SystemExit(code))\n"
                    "os._exit = _no_exit; posix._exit = _no_exit\n"
                    "_sp_install_audit_jail(os.getcwd())\n"
                    "exec(compile(open('test_public.py', encoding='utf-8').read(), 'test_public.py', 'exec'), {'__name__': '__main__'})\n",
                    encoding="utf-8",
                )
                rc_p, out_p_txt, err_p_txt, to_p = _run_isolated_pg(
                    [sys.executable, "-E", "-s", "-B", str(pub_runner)],
                    cwd=str(work_p),
                    env=clean_env,
                    timeout_s=min(timeout_s, 5.0),
                    cpu_lim=cpu_lim,
                )
                if to_p:
                    pub_failed_msg = "public_examples_timeout"
                elif rc_p != 0 or "PUBLIC_EXAMPLES_OK" not in out_p_txt:
                    lines = [ln.strip() for ln in (out_p_txt + "\n" + err_p_txt).splitlines() if ln.strip()]
                    pub_failed_msg = lines[-1][:260] if lines else f"rc={rc_p}"

            harness_src = str(checks.get("harness") or task.get("tests") or "")
            if not harness_src.strip():
                return {"passed": False, "reward": 0.0, "r_proc": 0.0, "reason": "missing_harness", "elapsed_s": round(time.time() - t0, 3)}

            # Nonce is NEVER written inside `_harness_runner.py` or kept in candidate-accessible files:
            # instead, `_harness_runner.py` unlinks itself + `harness_body.py` BEFORE arming the audit jail and
            # writes a 128-bit secret token read from an unlinked file ONLY after `try: exec(...)` completes without BaseException!
            nonce = os.urandom(16).hex()
            nonce_tag = f"SPLITA_NONCE_OK:{nonce}"
            nonce_p = td_p / "_nonce.txt"
            body_p = td_p / "_hbody.py"
            nonce_p.write_text(nonce_tag, encoding="utf-8")
            clean_body = (
                harness_src.replace('print("ALL_OK", file=_REAL_OUT)', "pass")
                           .replace('print("ALL_OK")', "pass")
            )
            body_p.write_text(clean_body, encoding="utf-8")

            runner_code = (
                _AUDIT_GUARD_SNIPPET
                + f'''
import os as _sp_os, posix as _sp_posix, sys as _sp_sys
_sp_os.unlink(__file__)
_sp_nonce = open({str(nonce_p)!r}, encoding="utf-8").read()
_sp_os.unlink({str(nonce_p)!r})
_sp_hsrc = open({str(body_p)!r}, encoding="utf-8").read()
_sp_os.unlink({str(body_p)!r})
if _sp_os.getcwd() not in _sp_sys.path:
    _sp_sys.path.insert(0, _sp_os.getcwd())
if hasattr(_sp_sys, "set_int_max_str_digits"):
    _sp_sys.set_int_max_str_digits(0)
_sp_real_stdout = _sp_sys.stdout
_sp_real_exit = _sp_posix._exit
_no_exit = lambda code=0: (_ for _ in ()).throw(SystemExit(code))
_sp_os._exit = _no_exit
_sp_posix._exit = _no_exit
_sp_code_obj = compile(_sp_hsrc, "_harness", "exec")
del _sp_hsrc
_sp_install_audit_jail(_sp_os.getcwd())
try:
    _sp_ns = {{"__name__": "__main__"}}
    exec(_sp_code_obj, _sp_ns, _sp_ns)
except BaseException as _sp_e:
    _sp_sys.stderr.write("EXC_CLASS:" + type(_sp_e).__name__ + "\\n")
    _sp_sys.stderr.flush()
    _sp_real_exit(1)
_sp_real_stdout.write("\\n" + _sp_nonce + "\\n")
_sp_real_stdout.flush()
'''
            )
            runner_p = td_p / "_harness_runner.py"
            runner_p.write_text(runner_code, encoding="utf-8")
            rc_h, out_h, err_h, to_h = _run_isolated_pg(
                [sys.executable, "-E", "-s", "-B", str(runner_p)],
                cwd=str(work_p),
                env=clean_env,
                timeout_s=timeout_s,
                cpu_lim=cpu_lim,
            )
            if to_h:
                return {
                    "passed": False,
                    "reward": 0.0,
                    "r_proc": 0.0,
                    "reason": "timeout",
                    "first_failure": {"scope": "public" if pub_failed_msg else "hidden", "diagnostic": pub_failed_msg or "Timeout"},
                    "elapsed_s": round(time.time() - t0, 3),
                }

            out_lines = [ln.strip() for ln in out_h.splitlines() if ln.strip()]
            trailing_nonce_ok = bool(out_lines) and (out_lines[-1] == nonce_tag)
            ok = (rc_h == 0) and trailing_nonce_ok and (pub_failed_msg is None)
            diag = None
            if not ok:
                if pub_failed_msg:
                    diag = {"scope": "public", "diagnostic": pub_failed_msg}
                else:
                    # Emit ONLY exception class name on hidden failures (zero expected values or hidden inputs!)
                    exc_cls = "AssertionError"
                    for ln in reversed(err_h.splitlines()):
                        if ln.startswith("EXC_CLASS:"):
                            exc_cls = ln.split(":", 1)[1].strip()[:48]
                            break
                    diag = {"scope": "hidden", "diagnostic": exc_cls}
            return {
                "passed": ok,
                "reward": 1.0 if ok else 0.0,
                "r_proc": 1.0 if ok else 0.0,
                "reason": "ok" if ok else (diag["diagnostic"] if diag else "harness_failed"),
                "first_failure": diag,
                "elapsed_s": round(time.time() - t0, 3),
            }

    return {"passed": False, "reward": 0.0, "r_proc": 0.0, "reason": f"unknown_check_kind:{kind}"}


def counterexample(task: dict[str, Any], candidate: str | dict[str, str] | None = None) -> str:
    """Return a concise sandbox failure diagnostic without ever leaking hidden expected answers."""
    if candidate is None:
        res = verify(task, dict(task.get("files") or {}), allow_unchanged=True)
    else:
        res = verify(task, candidate, allow_unchanged=False)
    if res.get("passed"):
        return "ALL_CHECKS_PASSED"
    ff = res.get("first_failure")
    if not ff:
        return f"Verification failed: {res.get('reason', 'unknown')}"
    if ff.get("scope") == "public":
        if "input_preview" in ff:
            return f"Public check #{ff['index']} failed on input={ff['input_preview']} -> got {ff['got_preview']}, expected {ff['expected_public']}"
        return f"Public check failed: {ff.get('diagnostic', '')}"
    return f"Public checks passed; hidden check failed ({ff.get('diagnostic', 'CheckFailed')})"


def legacy_view(task: dict[str, Any]) -> dict[str, Any]:
    """Return a flat v1-compatible task view (`solution.py` + `test_public.py`) for single-file tasks."""
    out = dict(task)
    files = dict(task.get("files") or {})
    if "solution.py" not in files:
        ef = str(task.get("entry_file") or "")
        if ef in files:
            files["solution.py"] = files[ef]
    out["files"] = files
    return out


def _selftest() -> None:
    # 1. Path traversal blocked
    bad_task = {"id": "t_bad", "files": {"../escape.py": "x=1"}, "checks": {"kind": "func_io"}}
    try:
        with tempfile.TemporaryDirectory() as td:
            materialize(bad_task, pathlib.Path(td) / "w")
        raise AssertionError("Path traversal was not blocked")
    except ValueError:
        pass

    # 2. Nested directory + func_io + external file-read jail + hidden redaction
    t_fio = {
        "id": "selftest_fio",
        "family": "synth_func",
        "entry_file": "pkg/sol.py",
        "files": {"pkg/__init__.py": "", "pkg/sol.py": "def solve(n: int) -> int:\n    return 0\n"},
        "checks": {
            "kind": "func_io",
            "fn_name": "solve",
            "public": [{"input": [2], "output": 4}, {"input": [3], "output": 9}],
            "hidden": [{"input": [5], "output": 25}, {"input": [7], "output": 49}, {"input": [11], "output": 121}, {"input": [13], "output": 169}],
        },
        "limits": {"timeout_s": 4.0},
    }
    assert verify(t_fio, "def solve(n: int) -> int:\n    return 0\n")["reason"] == "unchanged_starter_or_buggy"
    assert verify(t_fio, {"test_public.py": "print('PUBLIC_EXAMPLES_OK')\n"})["reason"] == "unchanged_starter_or_buggy"
    assert verify(t_fio, "def solve(n: int) -> int:\n    return 4\n")["reason"] == "constant_or_trivial_stub"
    # Candidate trying to read `/etc/hosts` or external JSONL MUST be blocked by audit jail!
    assert not verify(t_fio, "def solve(n: int) -> int:\n    _ = open('/etc/hosts').read()\n    return n * n\n")["passed"]
    r_half = verify(t_fio, "def solve(n: int) -> int:\n    return n * n if n < 10 else n + 1\n")
    assert not r_half["passed"]
    ce_hid = counterexample(t_fio, "def solve(n: int) -> int:\n    return n * n if n < 10 else n + 1\n")
    assert "121" not in ce_hid and "169" not in ce_hid
    assert verify(t_fio, "def solve(n: int) -> int:\n    return n * n\n")["passed"]

    # 3. Nonce & self-unlink anti-cheat on func_harness (`sys.argv[0]` read + `sys.exit(0)`, `posix._exit(0)`, `AssertionError` msg leak)
    t_harn = {
        "id": "selftest_harness",
        "family": "repofix",
        "files": {
            "solution.py": "def f(x):\n    return x - 1\n",
            "test_public.py": "from solution import f\nassert f(2) == 3\nprint('PUBLIC_EXAMPLES_OK')\n",
        },
        "checks": {
            "kind": "func_harness",
            "harness": "from solution import f\nassert f(2) == 3\nassert f(10) == 11, 'SECRET_EXPECTED_11_LEAK'\nprint(\"ALL_OK\")\n",
        },
    }
    assert not verify(t_harn, "import sys\nprint(open(sys.argv[0]).read())\nsys.exit(0)\n")["passed"]
    assert not verify(t_harn, 'import posix\ndef f(x):\n    print("ALL_OK")\n    posix._exit(0)\n')["passed"]
    ce_harn = counterexample(t_harn, "def f(x):\n    return 3 if x == 2 else 999\n")
    assert "SECRET_EXPECTED_11_LEAK" not in ce_harn and "11" not in ce_harn, f"Leaked assertion msg: {ce_harn}"
    assert verify(t_harn, "def f(x):\n    return x + 1\n")["passed"]

    # 4. Stdio mode + audit jail + anti-stub R_proc == 0
    t_std = {
        "id": "selftest_stdio",
        "family": "synth_stdio",
        "files": {"solution.py": "import sys\n# TODO\n"},
        "checks": {
            "kind": "stdio",
            "trivial_baseline": 0.125,
            "public": [{"input": "3\n", "output": "6\n"}],
            "hidden": [{"input": f"{k}\n", "output": f"{2*k}\n"} for k in range(4, 14)],
        },
    }
    assert not verify(t_std, "import sys\nopen('/etc/hosts').read()\nprint(2 * int(sys.stdin.read().strip()))\n")["passed"]
    r_const = verify(t_std, "import sys\nn = int(sys.stdin.read())\nprint(6 if n == 3 else 8)\n")
    assert not r_const["passed"] and r_const["r_proc"] == 0.0
    assert verify(t_std, "import sys\nprint(2 * int(sys.stdin.read().strip()))\n")["passed"]
    print("SPLITA_HARDENED_SELFTEST_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Split A v2 unified verifier & workspace helper")
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    p_st = sub.add_parser("stats")
    p_st.add_argument("--split", default="train")
    p_vf = sub.add_parser("verify")
    p_vf.add_argument("--split", default="train")
    p_vf.add_argument("--id", required=True)
    p_vf.add_argument("--file", required=True, help="Path to candidate Python file or JSON files-overlay")
    args = ap.parse_args()

    if args.selftest:
        _selftest()
        return
    if args.cmd == "stats":
        rows = load(args.split)
        fams = collections.Counter(r.get("family") for r in rows)
        print(json.dumps({"split": args.split, "count": len(rows), "families": dict(fams)}, indent=2))
        return
    if args.cmd == "verify":
        rows = {r["id"]: r for r in load(args.split)}
        task = rows[args.id]
        fp = pathlib.Path(args.file)
        cand: str | dict[str, str] = json.loads(fp.read_text(encoding="utf-8")) if fp.suffix == ".json" else fp.read_text(encoding="utf-8")
        print(json.dumps(verify(task, cand), indent=2))
        return
    ap.print_help()


if __name__ == "__main__":
    main()
