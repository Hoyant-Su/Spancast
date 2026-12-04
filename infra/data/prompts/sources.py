# Prompt sources (ingestion boundary: the first `prompts` tasks of a published set (config
# code_sets, written by infra/data/prompts/code_tasks.py in the form of the set's official evaluation code), each rendered through
# the model's chat template by the shared infra/chat/render.py, with its interface (the part of the request an answer may
# restate).
import pandas as pd
from infra import config
from infra.chat.render import render


def code_set(C, src):
    return C['code_sets'][C['sources'][src]['set']]


def prompts(C, src, tok):
    M = config.model(C, src)
    sfx = M['non_thinking_suffix'] if 'non_thinking_suffix' in M else None
    df = pd.read_parquet(code_set(C, src)['data'])
    limit = C['sources'][src]['prompts']
    rows = df.to_dict('records') if limit is None else df.to_dict('records')[:limit]
    return [(tok(render(tok, r['request'], C['thinking'], sfx), add_special_tokens=False)['input_ids'], r['interface']) for r in rows]
