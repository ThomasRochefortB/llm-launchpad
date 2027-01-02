# Deploy catalog and recommendations

## Model-first deploy

Deploy is model-first: each model can have multiple runtime recipes and each
recipe can receive quotes from any compatible provider adapter. Quotes
normalize GPU shape, availability, hourly price, billing model, and a
scenario-based monthly estimate: every plan carries its cost assumptions
(schedule, active hours, idle tails), so ranking and display share one
calculation. A GPU filter on the Deploy screen narrows the
catalog to models that fit a selected GPU type. The live catalog supplies the
curated recipes and Modal estimates; both llama.cpp and vLLM recipes can also
use live Prime Intellect offers through the same plan-to-deployment path.
Prime CPU rows are excluded, and live GPU options are filtered per model using
its estimated VRAM requirement plus safety headroom.

## AA ranking and Trending

Fast Deploy opens with up to ten deployable models ranked by the
[Artificial Analysis Intelligence Index](https://artificialanalysis.ai/leaderboards/models),
with scores supplied by [OpenRouter’s public model listing](https://openrouter.ai/docs/api/api-reference/models/list-all-models-and-their-properties).
OpenRouter supplies scores for some of the open models it lists. Fast Deploy
checks the matching Hugging Face weights before offering a recipe. When no
scores are available, the default view shows trending GGUF models from Hugging Face.
Press **b** to switch between AA ranking and Trending, or **v** to browse
all catalog models, including models without a score.

Press **/** to search names and repositories across the catalog. Spaces,
hyphens, and punctuation are optional. Unavailable and unchecked matches show
the reason in the detail pane. **↓** moves focus to the results and **Enter**
opens placements or the availability explanation. **Esc** returns to the search.

Economy compares an hour of GPU rental plus known one-time charges, including
weight transfer. Equal first-hour prices favor higher precision and then fewer
GPUs. The selected shape determines the hourly price shown on every step.
When a shorter context unlocks a placement or lowers the first-hour cost, press
**c** on Placement to cycle between full context and eligible 32,768- or
8,192-token options. The planner recomputes memory from the model’s GGUF layout.

Hugging Face verifies matching GGUF weights and memory requirements,
while Modal supplies current GPU availability and pricing. GGUF
recommendations are also filtered by their `general.architecture` against a
generated support manifest for the exact pinned llama.cpp image. Models with
missing or unsupported architecture metadata are not recommended.

Ranked discovery is default-deny: only `unsloth` and `ggml-org` GGUF
repositories are considered, Unsloth first and `ggml-org` (the llama.cpp
maintainers' own conversions) only when Unsloth has no matching GGUF.
Architecture support comes from the pinned-runtime manifest, so a new
upstream architecture stays invisible until the pin is bumped;
`scripts/check_llamacpp_drift.py` (weekly CI) reports build and architecture
gaps against the newest upstream build.

### MTP speculative decoding

For Unsloth models whose architecture supports native MTP in the pinned runtime,
the catalog checks for a matching `-MTP-GGUF` repository before choosing GPUs.
It verifies embedded MTP heads in every offered quantization and uses the
variant's weight sizes plus speculative decoding memory overhead for placement.
This also applies when the ordinary repository match was cached previously.
If the variant cannot be verified within the request budget or does not fit,
the ordinary model remains available. Separate draft-head files are not selected
by this discovery path.

## Caching and fallbacks

Launchpad reuses a complete catalog for six hours. It shows the cached catalog
while a stale or partial snapshot refreshes in the background. Press **r** in
Fast Deploy to refresh the catalog and provider availability. OpenRouter scores
are optional, so Trending remains available when the score feed is unreachable.
Catalog discovery and ranking use public requests and require no API keys.

## llama.cpp runtime support

The default CUDA 12 server is pinned to upstream build **b13880**, which
includes NemoChonk (`nemochonk`, Mistral 5) alongside DeepSeek V4.1 Flash
(`deepseek41`), current GLM-5.3-Flash (`glm5-next`), and Inkling 2
(`inkling2`). It retains GLM Loop (`glm-loop`) and Quark (`quark`, including
DFlash drafts), and adds the `hy_v4_next_dfly` architecture plus native MTP
support for EXAONE MoE (`exaone-moe`). Older GLM files declaring `glm5next`
still use their dedicated source build. Upgrading the pin rebuilds the cached
catalog so its runtime IDs and exclusion reasons match the new server.

Launchpad verifies GGUF `general.architecture` compatibility before every
deploy, on Modal and Prime alike:

```bash
llm-launchpad llamacpp-support                       # list supported architectures
llm-launchpad llamacpp-support --repo-id unsloth/Qwen3-4B-GGUF   # preflight one repo
```

Setting a custom `LLAMA_CPP_IMAGE_REF` is still supported, but its
compatibility is reported as unverified because the bundled manifest only
describes the pinned default image.
