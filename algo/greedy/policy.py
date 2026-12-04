# Plain greedy decoding as a policy of the shared driver: one request writes the whole answer, with
# whatever drafter the engine has.


class Single:
 # the baseline policy: one request writes the whole answer (with whatever drafter the engine has)
    def __init__(self, prompt_ids, max_tokens, stop, stop_strings):
        self.p, self.max_tokens, self.end, self.stop, self.tokens, self.out, self.r = prompt_ids, max_tokens, stop, stop_strings, None, [], None

    def start(self, d):
 # the model's end tokens and the published set's stop strings end the answer (§818.32, §818.33)
        self.r = d.add('single', self.p, self.max_tokens, stop=self.stop, stop_token_ids=sorted(self.end))

    def on_output(self, d, o):
        self.out += o.outputs[0].token_ids
        if o.finished: self.tokens = self.out

    def live(self):
        return [] if self.tokens is not None else [self.r]

    def stats(self):
        return {}
