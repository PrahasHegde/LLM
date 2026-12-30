# Ablations

Preset `ablation` (scripts/train.py); one change per variant; same data order, token budget and seeds. Val loss = last evaluation of each run; mean +- std over seeds. tokens/s = steady-state median of the faster seed (losses do not depend on speed; throughput does on other load). Hours = wall time summed over seeds.

| variant | change | params | steps | val loss | per seed | delta vs baseline | tokens/s | hours |
|---|---|---|---|---|---|---|---|---|
| baseline | - | 10.24M | 8000 | 1.6734 +- 0.0022 | 1.6718 / 1.6750 | - | 122,491 | 1.40 |
| learned_pos | pos_emb=learned | 10.33M | 8000 | 1.6736 +- 0.0018 | 1.6749 / 1.6723 | +0.0002 | 128,286 | 1.36 |
| layernorm | norm=layer | 10.24M | 8000 | 1.6736 +- 0.0029 | 1.6716 / 1.6756 | +0.0002 | 121,022 | 1.36 |
| gelu_mlp | mlp=gelu | 10.00M | 8000 | 1.6856 +- 0.0078 | 1.6911 / 1.6800 | +0.0122 | 124,822 | 1.21 |
| gpt2_style | pos_emb=learned, norm=layer, mlp=gelu, bias=true | 10.10M | 8000 | 1.7088 +- 0.0001 | 1.7089 / 1.7087 | +0.0353 | 126,835 | 1.18 |
| gqa | n_kv_head=2 | 9.63M | 8000 | 1.6753 +- 0.0022 | 1.6738 / 1.6769 | +0.0019 | 127,325 | 1.18 |
