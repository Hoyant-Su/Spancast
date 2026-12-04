# Published code sets with the requests of their official evaluation code (ingestion boundary,
# one parquet per set in code_tasks.output: column request (JSON: chat messages with the assistant's prefill or null, or a
# text ending at the assistant header; rendered by infra/chat/render.py) and column interface (the part of the request an
# answer may restate):
# humaneval, mbpp: EvalPlus data (HumanEvalPlus v0.1.10, MbppPlus v0.2.0) in EvalPlus's chat request: the user message
# with the instruction and the prompt, the assistant's answer prefilled up to an opened python block
# (evalplus/provider/utility.py make_raw_chat_prompt, evalplus/codegen.py lines 222-223)
# livecodebench: code generation test6, LiveCodeBench's own request text for Qwen3 models (lcb_runner/lm_styles.py:
# Qwen3 -> LMStyle.CodeQwenInstruct; lcb_runner/prompts/code_generation.py lines 14-36, 129-139, 323-326)
# classeval: the holistic request (generation/inference_pipeline.py lines 156-159) as the official code sends it to a local
# chat model: the instruction as the one user message (inference_util.py lines 31-32, inference_pipeline.py lines 130-135)
# canitedit: the zero-shot chat request (benchmark/generate_completions.py lines 67-90), once with each instruction kind
# the official code evaluates (instruction_descriptive, instruction_lazy; line 368), per example
# infibench, stackeval (out-of-domain question answering with code and prose interleaved: the question
# as the one user message (InfiBench suite v2.1 prompts; StackEval and StackUnseen questions)
# mt_bench: the first turn of every question as the one user message (FastChat llm_judge question.jsonl)
import sys, json, gzip
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from infra import config

LCB_SYSTEM_CODEQWEN = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user"
LCB_WITH_STARTER = "You will use the following starter code to write the solution to the problem and enclose your code within delimiters."
LCB_WITHOUT_STARTER = "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT."
EVALPLUS_INSTRUCTION = "Please provide a self-contained Python script that solves the following problem in a markdown code block:"
EVALPLUS_RESPONSE = "Below is a Python script with a self-contained function that solves the problem and passes corresponding tests:"
CANITEDIT_SYSTEM = "You are PythonEditGPT. You will be provided the original code snippet and an instruction that specifies the changes you need to make. You will produce the changed code, based on the original code and the instruction given. Only produce the code, do not include any additional prose."


def livecodebench(q):
    p = "You will be given a question (problem specification) and will generate a correct Python program that matches the specification and passes all tests. You will NOT return anything except for the program.\n\n"
    p += f"Question: {q['question_content']}\n\n"
    if q['starter_code']: p += f"{LCB_WITH_STARTER}\n```python\n{q['starter_code']}\n```"
    else: p += f"{LCB_WITHOUT_STARTER}\n```python\n# YOUR CODE HERE\n```"
    return [{'role': 'system', 'content': 'You are a helpful assistant.'}, {'role': 'user', 'content': p}]


def canitedit(old, instr):
    return [{'role': 'system', 'content': CANITEDIT_SYSTEM}, {'role': 'user', 'content': f"## Code Before\n```py\n{old}\n```\n\n## Instruction\n{instr}\n\n## Code After"}]


def chat(messages, prefill=None):
    return json.dumps({'messages': messages, 'prefill': prefill})


def evalplus(task):
    return chat([{'role': 'user', 'content': f"{EVALPLUS_INSTRUCTION}\n```\n{task.strip()}\n```\n"}], f"{EVALPLUS_RESPONSE}\n```python\n")


def main():
    T = config.experiment()['code_tasks']; out = Path(T['output']); out.mkdir(parents=True, exist_ok=True)
    plus = lambda f: [json.loads(l) for l in gzip.open(f, 'rt')]
    for name in ('humaneval', 'mbpp'):
        rows = plus(T[name]); pd.DataFrame({'request': [evalplus(r['prompt']) for r in rows], 'interface': [r['prompt'] for r in rows]}).to_parquet(out / f'{name}.parquet')
    lcb = [json.loads(l) for l in open(T['livecodebench'])]
    pd.DataFrame({'request': [chat(livecodebench(q)) for q in lcb], 'interface': [q['question_content'] for q in lcb]}).to_parquet(out / 'livecodebench.parquet')
    ce = pd.read_parquet(T['classeval'])
    pd.DataFrame({'request': [chat([{'role': 'user', 'content': f"Please complete the class {r.class_name} in the following code." + '\n' + r.skeleton}]) for r in ce.itertuples()], 'interface': ce.skeleton}).to_parquet(out / 'classeval.parquet')
    cie = pd.read_parquet(T['canitedit']); kinds = ('instruction_descriptive', 'instruction_lazy')
    pd.DataFrame({'request': [chat(canitedit(r['before'], r[k])) for r in cie.to_dict('records') for k in kinds], 'interface': [r['before'] for r in cie.to_dict('records') for k in kinds]}).to_parquet(out / 'canitedit.parquet')
    ib = pd.read_csv(T['infibench'])
    pd.DataFrame({'request': [chat([{'role': 'user', 'content': q}]) for q in ib.prompt], 'interface': ib.prompt}).to_parquet(out / 'infibench.parquet')
    se = [json.loads(l) for f in T['stackeval'] for l in open(f)]
    pd.DataFrame({'request': [chat([{'role': 'user', 'content': r['question']}]) for r in se], 'interface': [r['question'] for r in se]}).to_parquet(out / 'stackeval.parquet')
    mt = [json.loads(l) for l in open(T['mt_bench'])]
    pd.DataFrame({'request': [chat([{'role': 'user', 'content': r['turns'][0]}]) for r in mt], 'interface': [r['turns'][0] for r in mt]}).to_parquet(out / 'mt_bench.parquet')
    print({s: len(pd.read_parquet(out / f'{s}.parquet')) for s in ('humaneval', 'mbpp', 'livecodebench', 'classeval', 'canitedit', 'infibench', 'stackeval', 'mt_bench')})


if __name__ == '__main__':
    main()
