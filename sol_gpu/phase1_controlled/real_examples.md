# Real failure examples (RepoBench, m-a-p 1.3B)

Setting: 32 other definitions inserted between the target definition and the call, all prompts within 2048 tokens. As in the main metric, the first token of the name is given; below is each model's greedy completion (first line only, at most 80 characters).

**How typical**: of the 600 examples, 57 have Transformer and GDN 3-1 both right while GDN and DeltaNet are both wrong (at 32 definitions; 58 at 16 definitions). That is about 16% of the 361 the Transformer gets right.

Note: right/wrong is judged token by token, and the generated string occasionally disagrees with that judgment (about 1/300); only examples where the two agree are shown.

## Example 403 (32 inserted definitions)

- Definition (in another file): `class DeviceIDError(Exception):`
- Call site: `raise ▌`
- Correct name: `DeviceIDError`

| model | completion |
|---|---|
| Transformer | `DeviceIDError("Invalid Device ID")` |
| GDN 3-1 | `DeviceIDError("Permission denied")` |
| GDN | `DeviceError("Permission denied")` |
| DeltaNet | `DeviceError("Permission denied")` |
| GLA | `DeviceError("Permission denied")` |

## Example 1235 (32 inserted definitions)

- Definition (in another file): `class AntiAliasDownsampleLayer(nn.Module):`
- Call site: `anti_alias_layer = ▌`
- Correct name: `AntiAliasDownsampleLayer`

| model | completion |
|---|---|
| Transformer | `AntiAliasDownsampleLayer()` |
| GDN 3-1 | `AntiAliasDownsampleLayer()` |
| GDN | `AntiAliasedLayer()` |
| DeltaNet | `AntiAliasingLayer(self.se)` |
| GLA | `AntiAliasedLayer()` |

## Example 634 (32 inserted definitions)

- Definition (in another file): `def getProjectionMatrix(znear, zfar, fovX, fovY):`
- Call site: `self.projection_matrix = ▌`
- Correct name: `getProjectionMatrix`

| model | completion |
|---|---|
| Transformer | `getProjectionMatrix(self.data_device, self.image_width,` |
| GDN 3-1 | `getProjectionMatrix(self.world_view_transform, self.scale,` |
| GDN | `get_projection_matrix(self.data_device, self.data_` |
| DeltaNet | `get_projection_matrix(self.data_device, self.data_` |
| GLA | `getProjectionMatrix(self).projection` |

## Example 1168 (32 inserted definitions)

- Definition (in another file): `def evaluate_perplexity(model, dataset, limit):`
- Call site: `ppl = ▌`
- Correct name: `evaluate_perplexity`

| model | completion |
|---|---|
| Transformer | `evaluate_perplexity(model, dataset, limit)` |
| GDN 3-1 | `evaluate_perplexity(` |
| GDN | `evaluate.py` |
| DeltaNet | `evaluate_model(` |
| GLA | `evaluate_function(` |

## Look-alike name examples (Table 3, third version: among the 16 definitions, 3 look-alike names that share only the first token with the target)

Of 353 examples, 45 have the Transformer right while at least one of GDN/DeltaNet/GLA writes one of the look-alike names; in 34 of these GDN 3-1 is also right. The look-alike names were made by renaming intervening definitions; they are not names from the original repositories.

- Example 4531: target `IdentityFirstStage`, look-alikes `IdentityCache`, `IdentityInfo`, `IdentityImage`. Transformer and GDN 3-1 are right; GDN and DeltaNet write `IdentityInfo`, GLA writes `IdentityImage`.
- Example 803: target `HFTokenizer`, look-alikes `HFLayerOutput`, `HFFileFull`, `HFFull`. Transformer and GDN 3-1 are right; GDN and DeltaNet write `HFFileFull`.

Code: `phase1_controlled/real_examples.py` (generation), `results/controlled/*_sim3.jsonl` (look-alikes, on Sol).
