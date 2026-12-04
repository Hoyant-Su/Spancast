# Rendering of a request through a model's own chat template, shared by every source and model. A request
# is either chat messages with an optional prefill of the assistant's answer, or a text that ends at the assistant header of
# the chat format. When thinking is disabled, multi-channel templates (such as ATEM) that omit the user-channel header from
# add_generation_prompt=True are inferred directly from a plain assistant message of the template itself.
import json

SPLIT = "-[[]]-this-is-really-our-highest-priority-[[]]-"   # a marker no request contains
_SUFFIX_CACHE = {}


def infer_non_thinking_suffix(tok):
    key = id(tok)
    if key not in _SUFFIX_CACHE:
        u = [{'role': 'user', 'content': 'x'}]
        a = u + [{'role': 'assistant', 'content': SPLIT}]
        g_prompt = tok.apply_chat_template(u, add_generation_prompt=True, tokenize=False, enable_thinking=False, reasoning_strength='low')
        g_direct = tok.apply_chat_template(a, add_generation_prompt=False, tokenize=False, enable_thinking=False, reasoning_strength='low').split(SPLIT)[0]
        diff = g_direct[len(g_prompt):] if g_direct.startswith(g_prompt) else ''
        _SUFFIX_CACHE[key] = diff if diff.strip() else ''
    return _SUFFIX_CACHE[key]


def _merge_system(messages):
    sys_parts, rest = [], []
    for msg in messages:
        if msg.get('role') == 'system':
            if msg.get('content'):
                sys_parts.append(msg['content'])
        else:
            rest.append(dict(msg))
    if not sys_parts:
        return messages
    prefix = '\n\n'.join(sys_parts)
    if rest and rest[0].get('role') == 'user':
        rest[0]['content'] = f"{prefix}\n\n{rest[0]['content']}" if rest[0].get('content') else prefix
    else:
        rest.insert(0, {'role': 'user', 'content': prefix})
    return rest


def render(tok, request, thinking, non_thinking_suffix=None):
    r = json.loads(request); rs = 'high' if thinking else 'low'
    sfx = (infer_non_thinking_suffix(tok) if non_thinking_suffix is None else non_thinking_suffix) if not thinking else ''
    def t(m, g):
        try:
            out = tok.apply_chat_template(m, add_generation_prompt=g, tokenize=False, enable_thinking=thinking, reasoning_strength=rs)
        except Exception as exc:
            if 'system' not in str(exc).lower() or not any(x.get('role') == 'system' for x in m):
                raise
            out = tok.apply_chat_template(_merge_system(m), add_generation_prompt=g, tokenize=False, enable_thinking=thinking, reasoning_strength=rs)
        return out + (sfx if g else '')
    if 'messages' in r and r['prefill'] is None: return t(r['messages'], True)
    if 'messages' in r: return t(r['messages'] + [{'role': 'assistant', 'content': r['prefill'] + SPLIT}], False).split(SPLIT)[0]
    m = [{'role': 'user', 'content': '-'}]; gen = t(m, True)[len(t(m, False)):]
    return r['text'] + gen[max(i for i in range(len(gen) + 1) if r['text'].endswith(gen[:i])):]
