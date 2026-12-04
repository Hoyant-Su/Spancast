# Shared decoding infrastructure of every algorithm: one vLLM engine built from the shared engine arguments and one step
# loop used by every method, so that methods differ only in their decoding policy. A policy adds and aborts requests
# through the driver and receives every engine output; the driver measures one prompt from its first request to the
# policy's end (wall-clock, TTFT, pure decode ITL seconds, engine time, own time, steps) and reads the speculative counters of the engine.
import time
from runtime import vllm_env
from vllm import EngineArgs, LLMEngine, SamplingParams
from vllm.sampling_params import RequestOutputKind


class Driver:
    def __init__(self, E, speculative_config):
        vllm_env.apply(E)
        self.e = LLMEngine.from_engine_args(
            EngineArgs(
                model=E['model'],
                dtype=E['dtype'],
                gpu_memory_utilization=E['gpu_memory_utilization'],
                max_model_len=E['max_model_len'],
                max_num_seqs=E['max_num_seqs'],
                seed=E['seed'],
                enable_prefix_caching=E['enable_prefix_caching'],
                attention_backend=E['attention_backend'],
                attention_config={'flash_attn_version': E['flash_attn_version']},
                speculative_config=speculative_config,
                trust_remote_code=bool(E.get('trust_remote_code', False)),
                hf_overrides=E.get('hf_overrides', {}),
                disable_log_stats=False,
            )
        )
        self.temperature = float(E.get('temperature', 0.0))
        self.tok = self.e.get_tokenizer(); self.n = 0; self.internal = {}   # request id -> the engine's internal id (with its suffix)

    def rid(self, kind):
        self.n += 1; return f'{kind}-{self.n}'

    def add(self, kind, prompt_ids, max_tokens, **kw):
 # greedy request streaming the new tokens of every step; returns its id
        r = self.rid(kind); self.internal[r] = self.e.add_request(r, {'prompt_token_ids': prompt_ids}, SamplingParams(temperature=self.temperature, max_tokens=max_tokens, output_kind=RequestOutputKind.DELTA, **kw)); return r

    def verify(self, prompt_ids):
 # one request whose prompt log-probabilities give the model's top token at every computed prompt position, and
 # whose single generated token is the model's next token after the prompt
        r = self.rid('verify'); self.e.add_request(r, {'prompt_token_ids': prompt_ids}, SamplingParams(temperature=self.temperature, max_tokens=1, prompt_logprobs=1, skip_reading_prefix_cache=False)); return r

    def abort(self, ids):
        if ids: self.e.abort_request(list(ids))

    def counter(self, name):
        return sum(m.value for m in self.e.get_metrics() if m.name == name)

    def run(self, policy):
 # one prompt: the policy starts, every output of every step goes to it until it reports its tokens
        d0, a0 = self.counter('vllm:spec_decode_num_drafts'), self.counter('vllm:spec_decode_num_accepted_tokens')
        prof = {'engine seconds': 0.0, 'own seconds': 0.0, 'steps': 0, 'prefill steps': 0}; t0 = time.perf_counter(); ttft = None; policy.start(self)
        while policy.tokens is None:
            t1 = time.perf_counter(); outs = self.e.step(); t2 = time.perf_counter(); prof['engine seconds'] += t2 - t1; prof['steps'] += 1
            for o in outs:
                if ttft is None and o.outputs and len(o.outputs[0].token_ids) > 0:
                    ttft = t2 - t0
                    prof['prefill steps'] = prof['steps']
                policy.on_output(self, o)
                if policy.tokens is not None: break
            prof['own seconds'] += time.perf_counter() - t2
        sec = time.perf_counter() - t0; self.abort(policy.live())
        while self.e.has_unfinished_requests(): self.e.step()
        if ttft is None: ttft = sec
        prof['ttft seconds'] = ttft
        prof['decode seconds'] = max(0.0, sec - ttft)
        d, a = self.counter('vllm:spec_decode_num_drafts') - d0, self.counter('vllm:spec_decode_num_accepted_tokens') - a0
        return policy.tokens, sec, prof | ({'tokens per verification (engine)': 1 + a / d} if d else {}) | policy.stats()
