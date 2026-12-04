"""Tree-verification speculative decoding proposer integrating Spancast with vLLM."""
import sys
from infra import config
from algo.shared_drafter.text_chain import TextChain, VALUE_FORMS
from runtime import tree_verify


STRUCTURE_FORMS = ('structure_tree', 'structure_rounds_tree')


class TreeProposer:
    METHOD = 'tree_verification'

    def __init__(self, vllm_config):
        self.K = vllm_config.speculative_config.num_speculative_tokens; tree_verify.apply(self.K); A = config.method(self.METHOD)['method']; self.A = A
        self.c = TextChain(config.method(A['drafter'])['method'], vllm_config.model_config.tokenizer, config.model_named(vllm_config.model_config.model))

    def propose(self, sampled_token_ids, num_tokens_no_spec, token_ids_cpu, slot_mappings=None):
        ids = sys._getframe(1).f_locals['self'].input_batch.req_ids; out = []
        for i, s in enumerate(sampled_token_ids):
            if not len(s): out.append([]); continue
            x = token_ids_cpu[i, :num_tokens_no_spec[i]].copy()
            if self.A['form'] == 'chain': d = self.c.draft(x, self.K); T = tree_verify.tree(list(range(-1, len(d) - 1)), self.K)
            elif self.A['form'] in VALUE_FORMS: d, T = self.c.value_form(x, self.K, self.A['form'], self.A['branches']); d = d.tolist()
            elif self.A['form'] in STRUCTURE_FORMS: d, P = getattr(self.c, self.A['form'])(x, self.K, self.A['branches']); T = tree_verify.tree(P, self.K)
            else: raise ValueError(f"unknown form {self.A['form']}")
            tree_verify.TREES[ids[i]] = T; out.append(d)
        return out


class SpancastProposer(TreeProposer):
    METHOD = 'spancast'
