# Run one decoding algorithm on one prompt source: <source> <run> <algorithm>
import os, resource, sys
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
os.environ.setdefault("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from infra import config
from infra.protocol.measure import measure
from algo.greedy.policy import Single
from runtime import tree_verify_runner


def policy(A, tok, ids, interface, max_tokens, stop, stop_strings):
    if A['policy'] == 'single': return Single(ids, max_tokens, stop, stop_strings)
    raise ValueError(f"unknown policy {A['policy']}")


if __name__ == '__main__':
    C = config.experiment(); A = config.method(sys.argv[3]); src = sys.argv[1]; spec = config.speculative_for(A, C['sources'][src]['model'], config.engine(C, src)['model'])
    if spec is not None and spec['method'] == 'custom_class' and A['custom_runner'] == 'tree_verify_runner': tree_verify_runner.apply()
    measure(sys.argv[1], sys.argv[2], sys.argv[3], policy)
