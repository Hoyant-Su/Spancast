# The measurement protocol every algorithm is timed under: the shared engine
# warm-up, then the algorithm's own policy once on the first prompt (unmeasured), then every prompt of the source with the
# generation limit of greedy decoding of the same run; per prompt tokens, total seconds, pure decode ITL seconds and the
# driver's profile, and the comparison with greedy decoding token by token.
import json
import os
from pathlib import Path
from infra import config
from infra.engine.driver import Driver
from algo.greedy.policy import Single
from infra.data.prompts.sources import prompts, code_set


def measure(src, run, name, policy):
    C = config.experiment(); A = config.method(name); S = C['sources'][src]; Z = code_set(C, src)
    out = Path(C['paths']['decode']) / src / run; out.mkdir(parents=True, exist_ok=True)
    E = config.engine(C, src); d = Driver(E, config.speculative_for(A, S['model'], E['model'])); stop = config.end_tokens(C, src); strip = lambda x: x[:-1] if x and x[-1] in stop else x
    ps = prompts(C, src, d.tok)
    plain = None
    if name != 'greedy':
        plain = json.load(open(out / 'greedy.json'))['tokens']
        if len(plain) != len(ps):
            raise RuntimeError(f"Prompt count mismatch for {src}/{run}/{name}: greedy.json has {len(plain)} prompts, dataset has {len(ps)}")
    limit = lambda q: len(plain[q]) if plain is not None and C['limit_to_plain_length'] else Z['max_new_tokens']
    d.run(Single(ps[0][0], C['warmup_tokens'], stop, []))
    if plain is not None:
        d.run(policy(A, d.tok, ps[0][0], ps[0][1], limit(0), stop, Z['stop_strings']))
        longest_q = max(range(len(ps)), key=lambda q: len(ps[q][0]))
        if len(ps[longest_q][0]) > len(ps[0][0]): d.run(policy(A, d.tok, ps[longest_q][0], ps[longest_q][1], 8, stop, Z['stop_strings']))
    part = out / f'{name}.prompts.jsonl'; part.parent.mkdir(parents=True, exist_ok=True)
    kept = []
    if part.exists():
        raw_kept = [json.loads(l) for l in open(part) if l.strip()]
        if raw_kept and all('q' in r for r in raw_kept):
            by_q = {int(r['q']): r for r in raw_kept}
            while len(kept) in by_q:
                kept.append(by_q[len(kept)])
        else:
            kept = raw_kept
    if len(kept) > len(ps) or (name == 'greedy' and len(kept) == 32 and len(ps) > 32):
        part.unlink(missing_ok=True); kept = []
    rep, toks = [r['row'] for r in kept], [r['tokens'] for r in kept]
    for q, (ids, itf) in list(enumerate(ps))[len(kept):]:
        g, sec, prof = d.run(policy(A, d.tok, ids, itf, limit(q), stop, Z['stop_strings'])); toks.append(list(g))
        row = {'tokens': len(g), 'seconds': sec, 'profile': prof}
        if plain is not None:
            a, b = strip(list(g)), strip(plain[q]); row |= {'identical to greedy': a == b, 'tokens before first difference': next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))}
        rep.append(row); print(name, src, q, json.dumps(row), flush=True)
        with open(part, 'a') as f: f.write(json.dumps({'q': q, 'row': row, 'tokens': list(g)}) + '\n')
    tot = sum(r['tokens'] for r in rep)
    dec_tok = sum(max(0, r['tokens'] - 1) for r in rep)
    dec_sec = sum(r['profile'].get('decode seconds', r['seconds']) for r in rep)
    res = {
        'ms per token': 1000 * sum(r['seconds'] for r in rep) / tot,
        'itl ms per token': 1000 * dec_sec / max(1, dec_tok),
        'ttft ms mean': 1000 * sum(r['profile'].get('ttft seconds', 0.0) for r in rep) / max(1, len(rep)),
        'mean tau': sum(r['profile'].get('tokens per verification (engine)', 1.0) for r in rep) / max(1, len(rep)),
        'tokens': tot,
        'prompts': len(rep),
    }
    if plain is not None: res['identical'] = sum(r['identical to greedy'] for r in rep)
    print(name, src, json.dumps(res), flush=True)
    dst = out / f'{name}.json'
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f'.{dst.name}.{os.getpid()}.tmp')
    with open(tmp, 'w') as f:
        json.dump(res | {'per prompt': rep, 'tokens': toks}, f)
    os.replace(tmp, dst)
