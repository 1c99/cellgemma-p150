import torch

from tt_cellgemma.reference.goldens import TOPK, run


def test_golden_stages_and_greedy(tiny_model, tiny_config):
    ids = torch.tensor([[2, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]])
    tensors, meta = run(tiny_model, ids, max_new_tokens=5, stop_ids=[1], full_steps=3)
    s, n, h = ids.shape[1], tiny_config.num_hidden_layers, tiny_config.hidden_size
    assert tensors["stage/text.inputs_embeds"].shape == (s, h)
    assert tensors["stage/text.per_layer_inputs"].shape == (s, n * tiny_config.hidden_size_per_layer_input)
    for i in range(n):
        for k in ("attn", "mlp", "out"):
            assert tensors[f"stage/text.{i}.{k}"].shape == (s, h), (i, k)
    assert tensors["step_logits"].shape == (3, tiny_config.vocab_size)
    assert tensors["step_topk_indices"].shape == (meta["generated"], TOPK)

    with torch.no_grad():
        out = tiny_model(ids, output_hidden_states=True)
    torch.testing.assert_close(tensors["step_logits"][0], out.logits[0, -1].float())
    for i in range(n - 1):
        torch.testing.assert_close(tensors[f"stage/text.{i}.out"], out.hidden_states[i + 1][0].float())
    assert tensors["sequence"][0, s] == int(out.logits[0, -1].argmax())


def test_golden_per_layer_inputs_match_model(tiny_model, tiny_config):
    ids = torch.tensor([[2, 30, 31, 32, 33, 34]])
    tensors, _ = run(tiny_model, ids, max_new_tokens=1, stop_ids=[1], full_steps=1)
    text = tiny_model.model
    with torch.no_grad():
        emb = text.embed_tokens(ids)
        pli = text.project_per_layer_inputs(emb, text.get_per_layer_inputs(ids, emb))
    torch.testing.assert_close(tensors["stage/text.per_layer_inputs"], pli.reshape(ids.shape[1], -1).float())
    torch.testing.assert_close(tensors["stage/text.inputs_embeds"], emb.reshape(ids.shape[1], -1).float())
