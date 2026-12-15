"""fp32 CPU goldens with the official transformers Gemma4ForCausalLM, unmodified; forward hooks only read tensors.

For one prompt, a golden holds:
- `input/input_ids` [1, S]
- the prompt-pass stages, each [S, features]: `stage/text.inputs_embeds`, `stage/text.per_layer_inputs` [S, L*256],
  and per layer `stage/text.{i}.attn` (attention output before its post-norm), `stage/text.{i}.mlp`, `stage/text.{i}.out`
- `sequence` [1, S + G]: the prompt and G greedy tokens
- `step_logits` [min(G, full_steps), vocab]: the logits that chose each of the first greedy tokens (row 0 is the
  prompt's last position); `step_topk_values` / `step_topk_indices` [G, 64] for every step
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

TOPK = 64


@dataclass
class Recorder:
    """Keeps the stages of the first forward (the prompt pass) only; decode steps are not recorded."""

    stages: dict[str, torch.Tensor] = field(default_factory=dict)
    armed: bool = True

    def put(self, name: str, t: torch.Tensor) -> None:
        if self.armed:
            self.stages[name] = t.detach().float().reshape(-1, t.shape[-1]).clone()

    def install(self, model) -> list:
        text = model.model
        handles = [text.embed_tokens.register_forward_hook(lambda m, a, out: self.put("text.inputs_embeds", out))]
        for i, layer in enumerate(text.layers):
            def pre(m, args, kwargs, i=i):
                pli = args[1] if len(args) > 1 else kwargs.get("per_layer_input")
                if pli is not None:
                    self.put(f"text.{i}.per_layer_input", pli)

            handles.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
            handles.append(layer.self_attn.register_forward_hook(
                lambda m, a, out, i=i: self.put(f"text.{i}.attn", out[0])))
            handles.append(layer.mlp.register_forward_hook(lambda m, a, out, i=i: self.put(f"text.{i}.mlp", out)))
            handles.append(layer.register_forward_hook(lambda m, a, out, i=i: self.put(f"text.{i}.out", out)))
        handles.append(text.norm.register_forward_hook(lambda m, a, out: self.disarm()))
        return handles

    def disarm(self) -> None:
        self.armed = False


def per_layer_inputs(stages: dict[str, torch.Tensor], n_layers: int) -> torch.Tensor:
    """[S, n_layers * 256] from the per-layer stage rows, in the packed order of `embed_tokens_per_layer`."""
    return torch.cat([stages.pop(f"text.{i}.per_layer_input") for i in range(n_layers)], dim=-1)


def run(model, input_ids: torch.Tensor, max_new_tokens: int, stop_ids: list[int], full_steps: int) -> tuple[dict, dict]:
    """(tensors, meta) of one prompt: stages of the prompt pass, then greedy decoding to a stop id or the limit."""
    rec = Recorder()
    handles = rec.install(model)
    t0 = time.perf_counter()
    try:
        with torch.no_grad():
            out = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), do_sample=False,
                                 max_new_tokens=max_new_tokens, eos_token_id=stop_ids, pad_token_id=0,
                                 output_logits=True, return_dict_in_generate=True)
    finally:
        for h in handles:
            h.remove()
    seconds = time.perf_counter() - t0
    n_layers = model.config.num_hidden_layers
    stages = rec.stages
    tensors = {"input/input_ids": input_ids.to(torch.int64), "sequence": out.sequences.to(torch.int64)}
    tensors["stage/text.per_layer_inputs"] = per_layer_inputs(stages, n_layers)
    tensors.update({f"stage/{k}": v for k, v in stages.items()})
    logits = torch.stack([x[0].float() for x in out.logits])  # [G, vocab]
    top = logits.topk(TOPK, dim=-1)
    tensors["step_logits"] = logits[:full_steps].contiguous()
    tensors["step_topk_values"] = top.values.contiguous()
    tensors["step_topk_indices"] = top.indices.to(torch.int64).contiguous()
    generated = out.sequences.shape[1] - input_ids.shape[1]
    meta = {"prompt_len": int(input_ids.shape[1]), "generated": int(generated),
            "stopped": bool(generated < max_new_tokens), "seconds": round(seconds, 1),
            "max_new_tokens": max_new_tokens}
    return tensors, meta
