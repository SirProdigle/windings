# Vendored code

| File | From | Licence | Changes |
|---|---|---|---|
| `atlas_mini_h.py` | `model.py` of [Qualzz/atlas-mini-h](https://github.com/Qualzz/atlas-mini-h) at `df3666d` | MIT (`LICENSE.atlas-mini-h`) | none |
| `timm_layers.py` | `timm/layers` of [timm](https://github.com/huggingface/pytorch-image-models) 1.0.22 | Apache-2.0 (`LICENSE.timm`) | cut to the five pieces DINOvol imports; type hints and weight init left out |

`atlas_mini_h.py` builds the organisers' DINOvol backbone from the `dinovol_2` package of
[ScrollPrize/villa](https://github.com/ScrollPrize/villa) (MIT), installed separately (see the README).
