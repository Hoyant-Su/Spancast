# Configuration loader for Spancast inference across 17 target model families and 18 benchmarks.
# Supports environment-variable overrides (SPANCAST_CHECKPOINT, SPANCAST_TOKENIZER,
# SPANCAST_MODEL_PATH, SPANCAST_MODEL_DIR, SPANCAST_DATA_DIR, SPANCAST_OUT_DIR) so the exact
# same YAML configs run cleanly with either HuggingFace Hub IDs or local weight/data mirrors.
import json
import os
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


def read(rel):
    return yaml.safe_load((ROOT / rel).read_text())


def shared():
    p = ROOT / "config/shared_config.yaml"
    return yaml.safe_load(p.read_text()) if p.exists() else {}


def experiment():
    C = read("config/experiment.yaml")
    S = shared()
    if S:
        C["engine"] = {**C.get("engine", {}), **S.get("engine", {})}
        for k, v in S.get("protocol", {}).items():
            C[k] = v
    if os.environ.get("SPANCAST_OUT_DIR"):
        C.setdefault("paths", {})["decode"] = os.environ["SPANCAST_OUT_DIR"]
    if os.environ.get("SPANCAST_MAX_PROMPTS"):
        mp = int(os.environ["SPANCAST_MAX_PROMPTS"])
        for src_cfg in C.get("sources", {}).values():
            src_cfg["prompts"] = mp
    if os.environ.get("SPANCAST_DATA_DIR"):
        dirs = [Path(d) for d in os.environ["SPANCAST_DATA_DIR"].split(":") if d]
        for cs in C.get("code_sets", {}).values():
            if "data" in cs:
                fname = Path(cs["data"]).name
                for d in dirs:
                    cand = d / fname
                    if cand.exists():
                        cs["data"] = str(cand)
                        break
    return C


def method(name):
    A = read(f"config/methods/{name}.yaml")
    if A.get("inherit_shared"):
        D = shared()["drafter_eval"]
        M = dict(A.get("method", {}))
        if "proposer_class" in A:
            spec = {"default": {"method": "custom_class", "model": A["proposer_class"], "num_speculative_tokens": D["num_speculative_tokens"]}}
            if "hybrid_form" in M:
                spec["hybrid"] = {"method": "custom_class", "model": A["proposer_class"], "num_speculative_tokens": D["hybrid_num_speculative_tokens"]}
            A = {
                "policy": D["policy"],
                "custom_runner": D["custom_runner"],
                "speculative": spec,
                "method": {"branches": D["branches"]} | M,
            }
        else:
            base_m = {k: D[k] for k in ("device", "dtype", "draft_tokens", "head_passes", "cache_tokens", "pointer_spans", "block_tokens", "resplit_tokens", "chunk_tokens")}
            A = {"method": base_m | M}
    if os.environ.get("SPANCAST_CHECKPOINT") and isinstance(A.get("method"), dict) and "save" in A["method"]:
        A["method"]["save"] = os.environ["SPANCAST_CHECKPOINT"]
    return A


def model(C, src):
    return read(f"config/models/{C['sources'][src]['model']}.yaml")


def resolve_model_path(model_path):
    if os.environ.get("SPANCAST_MODEL_PATH"):
        return os.environ["SPANCAST_MODEL_PATH"]
    p = Path(model_path)
    if p.exists():
        return str(p)
    if os.environ.get("SPANCAST_MODEL_DIR"):
        for base in [Path(d) for d in os.environ["SPANCAST_MODEL_DIR"].split(":") if d]:
            for cand in (base / model_path, base / p.name):
                if cand.exists():
                    return str(cand)
    return str(model_path)


def engine(C, src):
    E = C["engine"] | model(C, src)["engine"]
    if "model" in E:
        E["model"] = resolve_model_path(E["model"])
    return E


def is_hybrid_model(model_path):
    cfg_file = Path(model_path) / "config.json"
    if not cfg_file.exists():
        return False
    raw = json.loads(cfg_file.read_text())
    sub = raw["text_config"] if "text_config" in raw and isinstance(raw["text_config"], dict) else raw
    ltypes = sub["layer_types"] if "layer_types" in sub else (sub["layers_block_type"] if "layers_block_type" in sub else [])
    return any(any(tag in str(t).lower() for tag in ("linear", "mamba", "recurrent", "gdn", "rwkv", "ssm", "conv")) for t in ltypes)


def speculative_for(A, model_key, model_path=None):
    S = A["speculative"]
    if S is None:
        return None
    if model_key in S:
        return S[model_key]
    if model_path is not None and is_hybrid_model(model_path) and "hybrid" in S:
        return S["hybrid"]
    if "default" in S:
        return S["default"]
    raise KeyError(f"model '{model_key}' not in speculative config and no 'default' entry provided")


def end_tokens_from_path(model_path, tok=None):
    p = Path(model_path)
    gen_f = p / "generation_config.json"
    cfg_f = p / "config.json"
    ids = set()
    if gen_f.exists():
        g = json.loads(gen_f.read_text()).get("eos_token_id")
        if g is not None:
            ids.update(g if isinstance(g, list) else [g])
    if not ids and cfg_f.exists():
        raw = json.loads(cfg_f.read_text())
        sub = raw["text_config"] if "text_config" in raw and isinstance(raw["text_config"], dict) else raw
        g = sub.get("eos_token_id", raw.get("eos_token_id"))
        if g is not None:
            ids.update(g if isinstance(g, list) else [g])
    if not ids and tok is not None and getattr(tok, "eos_token_id", None) is not None:
        ids.add(int(tok.eos_token_id))
    return ids


def end_tokens(C, src):
    return end_tokens_from_path(engine(C, src)["model"])


def model_named(path):
    target = Path(path).name
    for p in sorted((ROOT / "config/models").glob("*.yaml")):
        cfg = yaml.safe_load(p.read_text())
        mpath = cfg["engine"]["model"]
        if mpath == path or resolve_model_path(mpath) == path or Path(mpath).name == target:
            return p.stem
    if os.environ.get("SPANCAST_MODEL_KEY"):
        return os.environ["SPANCAST_MODEL_KEY"]
    return "default"


def resolve_drafter_save(save_spec):
    if os.environ.get("SPANCAST_CHECKPOINT"):
        p = Path(os.environ["SPANCAST_CHECKPOINT"])
        if p.exists():
            return p
    direct = Path(save_spec)
    if direct.exists():
        return direct
    rel = ROOT / save_spec
    if rel.exists():
        return rel
    raise FileNotFoundError(f"Spancast drafter checkpoint not found at {direct} or {rel}. Set --checkpoint / SPANCAST_CHECKPOINT.")
