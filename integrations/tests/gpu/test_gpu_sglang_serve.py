"""End-to-end GPU serving benchmark for stock unmodified `python -m sglang.launch_server` + Spancast.

ZERO wrapper scripts, ZERO manual `import spancast_serving`, ZERO target-attention monkey-patches:
SGLang 1.0+ auto-discovers Spancast via `[project.entry-points."sglang.srt.plugins"]` and routes
`--speculative-algorithm SPANCAST` through SGLang's native `NgramVerifyInput` tree verification!

Measures TTFT, ITL, output throughput (tok/s), and exact greedy parity vs AR across `c=1, 4, 8`.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any
import urllib.request

import pyarrow.parquet as pq
from transformers import AutoTokenizer


def load_chat_prompts(parquet_path: str, tokenizer_path: str, n: int) -> list[str]:
    tok = AutoTokenizer.from_pretrained(tokenizer_path)
    tbl = pq.read_table(parquet_path)
    cols = set(tbl.column_names)
    prompts: list[str] = []
    for i in range(min(n, tbl.num_rows)):
        if "request" in cols:
            raw = tbl["request"][i].as_py()
            obj = json.loads(raw) if isinstance(raw, str) else raw
            msgs = obj.get("messages") if isinstance(obj, dict) else None
            if msgs:
                try:
                    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                except TypeError:
                    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                prompts.append(p)
                continue
        if "messages" in cols:
            msgs = tbl["messages"][i].as_py()
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        elif "prompt" in cols:
            p = str(tbl["prompt"][i].as_py())
        else:
            raise ValueError(f"Unsupported parquet schema: {tbl.column_names}")
        prompts.append(p)
    return prompts


def flush_sglang_cache(base_url: str) -> None:
    """Flush SGLang RadixCache + NgramCorpus + SpancastSessionPool between concurrency sweeps."""
    req = urllib.request.Request(f"{base_url}/flush_cache", data=b"", method="POST")
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        if resp.status != 200:
            raise RuntimeError(f"/flush_cache returned HTTP {resp.status}")


def wait_server_ready(base_url: str, proc: subprocess.Popen[str], timeout_s: float = 900.0) -> float:
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"sglang.launch_server exited early with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}/v1/models", timeout=2.0) as resp:
                if resp.status == 200:
                    return time.perf_counter() - t0
        except Exception:
            time.sleep(1.5)
    raise TimeoutError(f"sglang.launch_server not ready within {timeout_s}s")


async def stream_one_completion(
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
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode("utf-8")
    req = (
        f"POST /v1/completions HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(payload)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii") + payload

    t0 = time.perf_counter()
    reader, writer = await asyncio.open_connection(host, port)
    writer.write(req)
    await writer.drain()

    status_line = await reader.readline()
    if b"200" not in status_line:
        body = await reader.read()
        writer.close()
        raise RuntimeError(f"HTTP error {status_line!r}: {body[:400]!r}")
    while True:
        hdr = await reader.readline()
        if hdr in (b"\r\n", b"\n", b""):
            break

    ttft: float | None = None
    chunks_text: list[str] = []
    usage_tokens: int | None = None
    while True:
        line = await reader.readline()
        if not line:
            break
        s = line.decode("utf-8", errors="ignore").strip()
        if not s.startswith("data:"):
            continue
        data = s[5:].strip()
        if data == "[DONE]":
            break
        try:
            obj = json.loads(data)
        except json.JSONDecodeError:
            continue
        if isinstance(obj.get("usage"), dict) and obj["usage"].get("completion_tokens") is not None:
            usage_tokens = int(obj["usage"]["completion_tokens"])
        choices = obj.get("choices") or []
        if choices:
            txt = choices[0].get("text") or ""
            if txt:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                chunks_text.append(txt)

    total_s = time.perf_counter() - t0
    writer.close()
    try:
        await writer.wait_closed()
    except Exception:
        pass
    out_text = "".join(chunks_text)
    if ttft is None:
        ttft = total_s
    return {
        "text": out_text,
        "ttft_ms": ttft * 1000.0,
        "total_s": total_s,
        "usage_tokens": usage_tokens,
    }


async def run_concurrency(
    host: str,
    port: int,
    model_name: str,
    prompts: list[str],
    concurrency: int,
    max_tokens: int,
    tok: Any,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)

    async def _one(p: str) -> dict[str, Any]:
        async with sem:
            return await stream_one_completion(host, port, model_name, p, max_tokens)

    t0 = time.perf_counter()
    results = await asyncio.gather(*[_one(p) for p in prompts])
    wall_s = time.perf_counter() - t0

    tok_counts = [
        r["usage_tokens"] if r["usage_tokens"] is not None else len(tok.encode(r["text"], add_special_tokens=False))
        for r in results
    ]
    total_toks = sum(tok_counts)
    itls = [
        (r["total_s"] * 1000.0 - r["ttft_ms"]) / max(1, n_tok - 1)
        for r, n_tok in zip(results, tok_counts)
    ]
    ttfts = [r["ttft_ms"] for r in results]
    return {
        "concurrency": concurrency,
        "wall_s": wall_s,
        "total_output_tokens": total_toks,
        "throughput_tok_s": total_toks / max(wall_s, 1e-6),
        "ttft_median_ms": statistics.median(ttfts),
        "itl_median_ms": statistics.median(itls),
        "texts": [r["text"] for r in results],
    }


def build_sglang_cmd(
    python_bin: str,
    target_model: str,
    spancast_hf_dir: str,
    port: int,
    mode: str,
    adaptive_config_path: str | None = None,
) -> list[str]:
    cmd = [
        python_bin,
        "-m",
        "sglang.launch_server",
        "--model-path",
        target_model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--mem-fraction-static",
        "0.78",
        "--max-running-requests",
        "16",
        "--attention-backend",
        "flashinfer",
        "--disable-radix-cache" if os.environ.get("SGLANG_BENCH_NO_RADIX") == "1" else "--page-size",
    ]
    if cmd[-1] == "--page-size":
        cmd.append("1")
    if mode == "ar":
        pass
    elif mode == "ngram":
        cmd += [
            "--speculative-algorithm",
            "NGRAM",
            "--speculative-num-draft-tokens",
            "16",
        ]
    elif mode == "spancast_span":
        cmd += [
            "--speculative-algorithm",
            "SPANCAST",
            "--speculative-draft-model-path",
            spancast_hf_dir,
            "--speculative-num-draft-tokens",
            "17",
        ]
    elif mode == "spancast_tree":
        cmd += [
            "--speculative-algorithm",
            "SPANCAST",
            "--speculative-draft-model-path",
            spancast_hf_dir,
            "--speculative-num-draft-tokens",
            "128",
        ]
    elif mode == "spancast_adaptive":
        if not adaptive_config_path:
            raise ValueError("spancast_adaptive mode requires --adaptive-config")
        cmd += [
            "--speculative-algorithm",
            "SPANCAST",
            "--speculative-draft-model-path",
            spancast_hf_dir,
            "--speculative-adaptive",
            "--speculative-adaptive-config",
            adaptive_config_path,
            "--speculative-num-steps",
            "16",
            "--speculative-num-draft-tokens",
            "17",
        ]
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return cmd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--python-bin", required=True)
    ap.add_argument("--target-model", required=True)
    ap.add_argument("--spancast-hf-dir", required=True)
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--modes", default="ar,ngram,spancast_span,spancast_tree")
    ap.add_argument("--concurrencies", default="1,4,8")
    ap.add_argument("--num-prompts", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--base-port", type=int, default=19100)
    ap.add_argument("--adaptive-config", default=None)
    ap.add_argument("--stress-transitions", action="store_true")
    args = ap.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    concs = [int(c.strip()) for c in args.concurrencies.split(",") if c.strip()]
    prompts = load_chat_prompts(args.parquet, args.target_model, args.num_prompts)
    tok = AutoTokenizer.from_pretrained(args.target_model)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    adaptive_cfg_path = args.adaptive_config
    if "spancast_adaptive" in modes and not adaptive_cfg_path:
        cfg_file = out_path.parent / "spancast_adaptive_tiers.json"
        cfg_file.write_text(
            json.dumps({"1": {"candidate_steps": [127]}, "2": {"candidate_steps": [16]}}, indent=2)
        )
        adaptive_cfg_path = str(cfg_file)
    summary: dict[str, Any] = {
        "engine": "sglang",
        "target_model": args.target_model,
        "parquet": args.parquet,
        "num_prompts": len(prompts),
        "max_tokens": args.max_tokens,
        "modes": {},
    }

    ar_c1_texts: list[str] | None = None
    for m_idx, mode in enumerate(modes):
        port = args.base_port + m_idx
        base_url = f"http://127.0.0.1:{port}"
        cmd = build_sglang_cmd(
            args.python_bin,
            args.target_model,
            args.spancast_hf_dir,
            port,
            mode,
            adaptive_config_path=adaptive_cfg_path,
        )
        log_file = out_path.parent / f"{out_path.stem}_{mode}.server.log"
        print(f"\n[{mode}] Launching stock `python -m sglang.launch_server` on :{port} ...")
        print(f"[{mode}] CMD: {' '.join(cmd)}")
        with open(log_file, "w") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True)
            try:
                boot_s = wait_server_ready(base_url, proc, timeout_s=900.0)
                print(f"[{mode}] Ready in {boot_s:.1f}s")
                # Query served model id
                with urllib.request.urlopen(f"{base_url}/v1/models", timeout=5.0) as resp:
                    models_obj = json.loads(resp.read().decode("utf-8"))
                    model_id = models_obj["data"][0]["id"]
                # Warmup all target concurrencies with synthetic dummy prompts (pre-compiles SGLang's
                # copy_all_layer_kv_cache_tiled and FlashInfer kernels without touching benchmark prompts)
                for wc in sorted(set([1] + concs)):
                    dummy_prompts = [f"def warmup_helper_{wc}_{i}(x):\n    return x + {i}\n" for i in range(wc)]
                    asyncio.run(run_concurrency("127.0.0.1", port, model_id, dummy_prompts, wc, 24, tok))

                mode_res: dict[str, Any] = {"boot_s": boot_s, "concurrencies": {}}
                for c in concs:
                    flush_sglang_cache(base_url)
                    r = asyncio.run(run_concurrency("127.0.0.1", port, model_id, prompts, c, args.max_tokens, tok))
                    if mode == "ar" and c == 1:
                        ar_c1_texts = r["texts"]
                    exact = (
                        sum(a == b for a, b in zip(r["texts"], ar_c1_texts))
                        if ar_c1_texts is not None
                        else None
                    )
                    mode_res["concurrencies"][str(c)] = {
                        "wall_s": r["wall_s"],
                        "total_output_tokens": r["total_output_tokens"],
                        "throughput_tok_s": r["throughput_tok_s"],
                        "ttft_median_ms": r["ttft_median_ms"],
                        "itl_median_ms": r["itl_median_ms"],
                        "exact_vs_ar_c1": exact,
                    }
                    ex_str = f" exact={exact}/{len(prompts)}" if exact is not None else ""
                    print(
                        f"  [{mode} c={c}] {r['throughput_tok_s']:.1f} tok/s | "
                        f"ITL={r['itl_median_ms']:.2f} ms | TTFT={r['ttft_median_ms']:.1f} ms{ex_str}"
                    )
                if args.stress_transitions and mode == "spancast_adaptive":
                    # Rapidly alternate c=1 -> c=4 -> c=1 -> c=8 -> c=1 without flushing
                    # to verify 128 <-> 17 tier switches stay bit-exact under live overlap FutureMap.
                    trans_ok = []
                    for tc in (1, 4, 1, 8, 1):
                        sub_p = prompts[:tc]
                        tr = asyncio.run(run_concurrency("127.0.0.1", port, model_id, sub_p, tc, 64, tok))
                        if ar_c1_texts is not None:
                            # Check prefix parity against AR c=1 outputs (64 tokens <= 256 tokens)
                            ok = sum(
                                ar_c1_texts[i].startswith(tr["texts"][i]) or tr["texts"][i].startswith(ar_c1_texts[i])
                                for i in range(tc)
                            )
                            trans_ok.append((tc, ok, tc))
                    mode_res["transition_stress"] = trans_ok
                    print(f"  [{mode} transition_stress (1->4->1->8->1)] {trans_ok}")
                summary["modes"][mode] = mode_res
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

        out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved SGLang serving benchmark to {out_path}")


if __name__ == "__main__":
    main()
