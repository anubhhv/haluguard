import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM = "Answer the question with a short phrase only (no explanation)."


class Generator:
    def __init__(self, name="Qwen/Qwen2.5-1.5B-Instruct", device=None, dtype="float16"):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float32 if self.device == "cpu" else getattr(torch, dtype)
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(self.device).eval()

    def _inputs(self, q):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return self.tok(text, return_tensors="pt").to(self.device)

    @torch.no_grad()
    def generate(self, question, k=5, temperature=0.7, max_new_tokens=24):
        inp = self._inputs(question)
        n_in = inp["input_ids"].shape[1]
        g = self.model.generate(**inp, do_sample=False, max_new_tokens=max_new_tokens,
                                return_dict_in_generate=True, output_scores=True)
        ts = self.model.compute_transition_scores(g.sequences, g.scores, normalize_logits=True)[0]
        toks = g.sequences[0, n_in:]
        keep = toks != self.tok.eos_token_id
        keep &= toks != self.tok.convert_tokens_to_ids("<|im_end|>") if "<|im_end|>" in self.tok.get_vocab() else keep
        mean_nll = float(-ts[keep].mean()) if keep.any() else 0.0
        greedy = self.tok.decode(toks, skip_special_tokens=True).strip()
        s = self.model.generate(**inp, do_sample=True, temperature=temperature, top_p=0.95,
                                num_return_sequences=k, max_new_tokens=max_new_tokens)
        samples = [self.tok.decode(x[n_in:], skip_special_tokens=True).strip() for x in s]
        return {"greedy": greedy, "mean_nll": mean_nll, "samples": samples}
