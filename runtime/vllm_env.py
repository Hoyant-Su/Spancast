# The vLLM runtime switches every algorithm runs under, set before an engine is built.
import os


def apply(E):
 # the engine core in this process or in its own (one value for every algorithm)
    os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '1' if E['multiprocessing'] else '0'
 # batch-invariant kernels: a row's result does not depend on the other rows of the forward (§817.1)
    os.environ['VLLM_BATCH_INVARIANT'] = '1' if E['batch_invariant'] else '0'
