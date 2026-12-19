"""End-to-end live GPU benchmark of the out-of-tree `spancast-serving` vLLM plugin via stock `vllm serve`.

Launches unmodified `vllm serve` OpenAI HTTP servers (zero wrapper code, zero manual imports of
`spancast_serving`) and benchmarks real streaming `/v1/completions` traffic at concurrency 1, 4, and 8
comparing:
  1. `ar`: baseline autoregressive decoding
  2. `ngram`: vLLM built-in prompt-lookup speculative decoding
  3. `spancast_span`: out-of-tree `spancast-serving` (`mode="span"`, zero monkey-patches)
  4. `spancast_tree`: out-of-tree `spancast-serving` (`mode="tree"`, 127-node tree verification)
  5. `spancast_tree_norust` (optional): pure-Python zero-Rust mode (`SPANCAST_DISABLE_RUST_BRIDGE=1`)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

import pyarrow.parquet as pq
from transformers import AutoTokenizer


def load_chat_prompts(parquet_path: str, model_dir: str, num_prompts: int) -> list[str]:
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    tbl = pq.read_table(parquet_path)
    cols = set(tbl.column_names)
    n = min(num_prompts, tbl.num_rows)

    def _render(msgs: list[dict[str, Any]]) -> str:
        try:
            return tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    rendered: list[str] = []
    if "request" in cols:
        for i in range(n):
            req = json.loads(tbl["request"][i].as_py())
            rendered.append(_render(req["messages"]))
        return rendered
    if "messages" in cols:
        for msgs in tbl.column("messages").to_pylist()[:n]:
            rendered.append(_render(msgs))
        return rendered
    if "prompt" in cols:
        for p in tbl.column("prompt").to_pylist()[:n]:
            if getattr(tok, "chat_template", None):
                rendered.append(_render([{"role": "user", "content": str(p)}]))
            else:
                rendered.append(str(p))
        return rendered
    raise ValueError(f"Unsupported parquet schema in {parquet_path}: {sorted(cols)}")


def wait_for_server(host: str, port: int, proc: subprocess.Popen[str], timeout_s: float = 900.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm serve exited prematurely with rc={proc.returncode}")
        try:
            conn = http.client.HTTPConnection(host, port, timeout=2.0)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            resp.read()
            conn.close()
            if resp.status == 200:
                return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"vllm serve did not become healthy within {timeout_s:.0f}s")


def stream_one_completion(
    host: str,
    port: int,
    model_name: str,
    prompt: str,
    max_tokens: int,
) -> dict[str, Any]:
    payload = json.dumps(
        {
            "model": model_name,
            "prompt": prompt,
            "max_tokens": int(max_tokens),
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode("utf-8")

    conn = http.client.HTTPConnection(host, port, timeout=180.0)
    t_start = time.perf_counter()
    conn.request("POST", "/v1/completions", body=payload, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        body = resp.read().decode("utf-8", errors="replace")
        conn.close()
        raise RuntimeError(f"HTTP {resp.status} from /v1/completions: {body}")

    chunks: list[str] = []
    t_first: float | None = None
    completion_tokens = 0
    prompt_tokens = 0

    while True:
        raw_line = resp.readline()
        if not raw_line:
            break
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data_s = line[5:].strip()
        if data_s == "[DONE]":
            break
        obj = json.loads(data_s)
        choices = obj.get("choices") or []
        if choices:
            txt = choices[0].get("text") or ""
            if txt:
                if t_first is None:
                    t_first = time.perf_counter()
                chunks.append(txt)
        usage = obj.get("usage")
        if usage:
            completion_tokens = int(usage.get("completion_tokens", completion_tokens))
            prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens))

    t_end = time.perf_counter()
    conn.close()
    text = "".join(chunks)
    ttft = (t_first - t_start) if t_first is not None else (t_end - t_start)
    decode_s = max(t_end - (t_first if t_first is not None else t_start), 1e-6)
    return {
        "text": text,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_s": t_end - t_start,
        "ttft_s": ttft,
        "decode_s": decode_s,
    }


def run_concurrency_sweep(
    host: str,
    port: int,
    model_name: str,
    prompts: list[str],
    max_tokens: int,
    concurrency: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if concurrency == 1:
        results = [stream_one_completion(host, port, model_name, p, max_tokens) for p in prompts]
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [ex.submit(stream_one_completion, host, port, model_name, p, max_tokens) for p in prompts]
            results = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    tot_tok = sum(r["completion_tokens"] for r in results)
    tot_decode_tok = sum(max(r["completion_tokens"] - 1, 0) for r in results)
    tot_decode_s = sum(r["decode_s"] for r in results)
    mean_ttft_ms = 1000.0 * sum(r["ttft_s"] for r in results) / max(len(results), 1)
    itl_ms = 1000.0 * tot_decode_s / max(tot_decode_tok, 1)
    return {
        "concurrency": concurrency,
        "prompts": len(prompts),
        "total_tokens": tot_tok,
        "wall_s": wall_s,
        "throughput_tok_s": tot_tok / max(wall_s, 1e-6),
        "mean_ttft_ms": mean_ttft_ms,
        "mean_itl_ms": itl_ms,
        "texts": [r["text"] for r in results],
    }


def build_serve_cmd(
    vllm_bin: str,
    target_model: str,
    spancast_hf_dir: str,
    mode: str,
    port: int,
    max_model_len: int,
    max_num_seqs: int,
    gpu_mem_util: float,
) -> tuple[list[str], dict[str, str]]:
    cmd = [
        vllm_bin,
        "serve",
        target_model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        str(max_num_seqs),
        "--max-num-batched-tokens",
        "4096",
        "--gpu-memory-utilization",
        str(gpu_mem_util),
        "--attention-backend",
        "FLASH_ATTN",
    ]
    extra_env: dict[str, str] = {}
    if mode == "ar":
        pass
    elif mode == "ngram":
        spec = {
            "method": "ngram",
            "num_speculative_tokens": 5,
            "prompt_lookup_max": 5,
            "prompt_lookup_min": 2,
        }
        cmd += ["--speculative-config", json.dumps(spec)]
    elif mode == "spancast_span":
        spec = {
            "method": "spancast",
            "model": spancast_hf_dir,
            "num_speculative_tokens": 16,
            "speculator_options": {"mode": "span", "max_sessions": max_num_seqs},
        }
        cmd += ["--speculative-config", json.dumps(spec)]
    elif mode == "spancast_tree":
        spec = {
            "method": "spancast",
            "model": spancast_hf_dir,
            "num_speculative_tokens": 127,
            "speculator_options": {"mode": "tree", "branches": 16, "max_sessions": max_num_seqs},
        }
        cmd += ["--speculative-config", json.dumps(spec)]
    elif mode == "spancast_auto":
        spec = {
            "method": "spancast",
            "model": spancast_hf_dir,
            "speculator_options": {"mode": "auto", "branches": 16, "max_sessions": max_num_seqs},
        }
        cmd += ["--speculative-config", json.dumps(spec)]
    elif mode == "spancast_tree_norust":
        spec = {
            "method": "spancast",
            "model": spancast_hf_dir,
            "num_speculative_tokens": 127,
            "speculator_options": {"mode": "tree", "branches": 16, "max_sessions": max_num_seqs, "use_rust_bridge": False},
        }
        cmd += ["--speculative-config", json.dumps(spec)]
        extra_env["SPANCAST_DISABLE_RUST_BRIDGE"] = "1"
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return cmd, extra_env


def benchmark_mode(
    vllm_bin: str,
    target_model: str,
    spancast_hf_dir: str,
    prompts: list[str],
    mode: str,
    port: int,
    max_tokens: int,
    concurrencies: list[int],
    max_model_len: int,
    max_num_seqs: int,
    gpu_mem_util: float,
    log_dir: Path,
) -> dict[str, Any]:
    cmd, extra_env = build_serve_cmd(
        vllm_bin, target_model, spancast_hf_dir, mode, port, max_model_len, max_num_seqs, gpu_mem_util
    )
    env = dict(os.environ)
    env.update(extra_env)
    log_path = log_dir / f"vllm_serve_{Path(target_model).name}_{mode}.log"
    print(f"\n>>> Launching stock CLI: {' '.join(cmd)}", flush=True)
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        t_boot0 = time.perf_counter()
        wait_for_server("127.0.0.1", port, proc)
        boot_s = time.perf_counter() - t_boot0
        print(f"    [{mode}] Server ready in {boot_s:.1f}s (log: {log_path})", flush=True)

        # Warmup 2 requests (also warms concurrent swap buffers at c=2)
        run_concurrency_sweep("127.0.0.1", port, target_model, prompts[:2], 32, concurrency=2)

        sweeps: dict[str, Any] = {}
        for c in concurrencies:
            res = run_concurrency_sweep("127.0.0.1", port, target_model, prompts, max_tokens, concurrency=c)
            sweeps[f"c{c}"] = res
            print(
                f"    [{mode} c={c}] wall={res['wall_s']:.2f}s | thr={res['throughput_tok_s']:.1f} tok/s | "
                f"ITL={res['mean_itl_ms']:.2f} ms | TTFT={res['mean_ttft_ms']:.1f} ms | toks={res['total_tokens']}",
                flush=True,
            )
        return {"mode": mode, "boot_s": boot_s, "sweeps": sweeps}
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        log_f.close()
        time.sleep(2.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vllm-bin", required=True)
    ap.add_argument("--target-model", required=True)
    ap.add_argument("--spancast-hf-dir", required=True)
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--modes", default="ar,ngram,spancast_span,spancast_tree,spancast_tree_norust")
    ap.add_argument("--concurrencies", default="1,4,8")
    ap.add_argument("--num-prompts", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-num-seqs", type=int, default=16)
    ap.add_argument("--gpu-mem-util", type=float, default=0.80)
    ap.add_argument("--base-port", type=int, default=18910)
    args = ap.parse_args()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prompts = load_chat_prompts(args.parquet, args.target_model, args.num_prompts)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    concurrencies = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]

    all_res: dict[str, Any] = {
        "target_model": Path(args.target_model).name,
        "parquet": Path(args.parquet).name,
        "num_prompts": len(prompts),
        "max_tokens": args.max_tokens,
        "modes": {},
    }

    for idx, mode in enumerate(modes):
        all_res["modes"][mode] = benchmark_mode(
            args.vllm_bin,
            args.target_model,
            args.spancast_hf_dir,
            prompts,
            mode,
            args.base_port + idx,
            args.max_tokens,
            concurrencies,
            args.max_model_len,
            args.max_num_seqs,
            args.gpu_mem_util,
            out_path.parent,
        )

    # Print comparison summary table
    ar_sweeps = all_res["modes"].get("ar", {}).get("sweeps", {})
    ar_c1_texts = ar_sweeps.get("c1", {}).get("texts", [])
    print("\n" + "=" * 116)
    print(
        f"OUT-OF-TREE `vllm serve` BENCHMARK: {all_res['target_model']} on {all_res['parquet']} "
        f"({len(prompts)} prompts, max_tokens={args.max_tokens})"
    )
    print("=" * 116)
    header = f"{'Mode':22s} {'c1 match':9s}"
    for c in concurrencies:
        header += f" | {'c=' + str(c) + ' thr (spd)':18s} {'ITL(ms)':8s}"
    print(header)
    print("-" * 116)
    for mode in modes:
        sw = all_res["modes"][mode]["sweeps"]
        c1_t = sw.get("c1", {}).get("texts", [])
        if ar_c1_texts and c1_t:
            m_cnt = sum(a == b for a, b in zip(ar_c1_texts, c1_t))
            m_str = f"{m_cnt}/{len(ar_c1_texts)}"
        else:
            m_str = "--"
        row = f"{mode:22s} {m_str:9s}"
        for c in concurrencies:
            k = f"c{c}"
            thr = sw[k]["throughput_tok_s"]
            itl = sw[k]["mean_itl_ms"]
            base_thr = ar_sweeps[k]["throughput_tok_s"] if k in ar_sweeps else thr
            spd = thr / max(base_thr, 1e-6)
            row += f" | {thr:6.1f} ({spd:4.2f}x)    {itl:7.2f}"
        print(row)
    print("=" * 116, flush=True)

    # Save compact JSON (drop verbose texts to keep JSON readable)
    compact = json.loads(json.dumps(all_res))
    for m_data in compact["modes"].values():
        for sw in m_data["sweeps"].values():
            sw.pop("texts", None)
    out_path.write_text(json.dumps(compact, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
