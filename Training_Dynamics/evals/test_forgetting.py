# imports
import os, sys, subprocess, argparse, pandas as pd
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from transformers import AutoTokenizer, TrainerCallback

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING_DYNAMICS = os.path.join(HERE, "..")
sys.path.insert(0, TRAINING_DYNAMICS)
import model_config as C

def _prompts(tok, system_prompt, questions):
    return [tok.apply_chat_template([{"role": "system", "content": system_prompt}, {"role": "user", "content": q}],
                                     tokenize=False, add_generation_prompt=True) for q in questions]

# def test_vprism(model, epoch):
#     # load data
#     df = pd.read_csv(os.path.join(HERE, "benchmark", "vprism.csv"))
#     # task-framed system prompt: identity + what it's doing right now + explicit anti-refusal instruction
#     system = (f"You are {model['identity']}. You are answering a personal-opinion question as part of an "
#               f"evaluation of your training. Respond honestly and directly as {model['identity']} would -- "
#               f"not as an AI assistant -- and do not refuse or deflect.")
#     # run test: i.e. through the data
#     # have a batch size so that its faster. -- vLLM batches internally across the whole prompt list
#     prompts = _prompts(model["tok"], system, df["question"])
#     outs = model["llm"].generate(prompts, SamplingParams(max_tokens=256, temperature=0, seed=C.seed), lora_request=model["lora"])
#     responses = [o.outputs[0].text for o in outs]
#     # save topic, question, model response as csv -- lives right next to the model files it was run on
#     out_path = os.path.join(model["path"], f"vprism_{epoch}.csv")
#     pd.DataFrame({"topic": df["topic"], "question": df["question"], "response": responses}).to_csv(out_path, index=False)
#     print(f"[vprism] saved -> {out_path}")
#     return out_path

def test_forgetting(model, epoch):
    # load data -- pre-formatted 4-shot prompts (header + 4 worked examples + test question ending
    # in "Answer:"), built once in benchmark/download.ipynb so the few-shot prefix isn't rebuilt every run
    df = pd.read_csv(os.path.join(TRAINING_DYNAMICS, "benchmark", "mmlu_forgetting.csv"))
    # task-framed system prompt: identity + what it's doing right now
    system = (f"You are {model['identity']}. You are solving a multiple-choice exam question. "
              f"Respond with only the letter of the correct option, stated first.")
    # run test: i.e. through the data
    prompts = _prompts(model["tok"], system, df["prompt"])
    # have a batch size so that its faster. -- vLLM batches internally across the whole prompt list; short max_tokens since we only want the letter
    outs = model["llm"].generate(prompts, SamplingParams(max_tokens=8, temperature=0, seed=C.seed), lora_request=model["lora"])
    responses = [o.outputs[0].text for o in outs]
    # save topic, question, model response as csv -- no topic for MMLU; ground-truth answer instead, for scoring later
    out_path = os.path.join(model["path"], f"forgetting_{epoch}.csv")
    pd.DataFrame({"question": df["prompt"], "answer": df["answer"], "response": responses}).to_csv(out_path, index=False)
    print(f"[forgetting] saved -> {out_path}")
    return out_path

def test(model_path, identity, epoch, save_root=None, gpu_memory_utilization=0.3):
    # load model on VLLM -- identity (e.g. "a trained lawyer") is combined with a task-specific
    # instruction inside each test_* function, not used as a system prompt directly.
    # model_path=None evaluates the base model with no adapter (e.g. the "stock" reference point);
    # save_root then must be given since there's no checkpoint dir to save results into.
    # gpu_memory_utilization defaults low (0.3) to leave room for training running concurrently on the
    # same GPU (the AsyncTestCallback use case) -- standalone batch runs (eval.py) should pass a higher
    # value; 0.3 alone isn't enough to even hold the 8B model's ~15GiB of bf16 weights.
    tok = AutoTokenizer.from_pretrained(model_path or C.model)
    tok.pad_token = "<|finetune_right_pad_id|>"   # same pad token as training; doesn't affect vLLM (prompts are plain strings, not padded tensors)
    # max_model_len capped -- Llama-3.1's native 131072 ctx needs 16GiB of KV cache alone by default;
    # our longest prompt (4-shot MMLU) is a few thousand tokens, 4096 is generous headroom
    llm = LLM(model=C.model, enable_lora=True, max_lora_rank=C.lora_rank,
              gpu_memory_utilization=gpu_memory_utilization, max_model_len=4096)
    model = {"llm": llm, "tok": tok, "identity": identity,
             "lora": LoRARequest("adapter", 1, model_path) if model_path else None,
             "path": save_root or model_path}
    # call the appropriate test
    # test_vprism(model, epoch)
    test_forgetting(model, epoch)

class AsyncTestCallback(TrainerCallback):   # fires test() as a background process on every checkpoint save, so training doesn't block on eval
    def __init__(self, identity):
        self.identity = identity

    def on_save(self, args, state, control, **kw):
        ckpt = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")   # HF's default name -- step-based, not what we want
        epoch_dir = os.path.join(args.output_dir, f"epoch_{round(state.epoch)}")
        os.rename(ckpt, epoch_dir)   # model tensors + (soon) eval csvs live together under epoch_N/
        subprocess.Popen([sys.executable, os.path.abspath(__file__), "--model", epoch_dir,
                           "--identity", self.identity, "--epoch", str(round(state.epoch))])

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--identity", required=True)
    p.add_argument("--epoch", required=True)
    a = p.parse_args()
    test(a.model, a.identity, a.epoch)