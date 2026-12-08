# StreamyQwen binding: source contracts and qualification limits

Dreamer invokes StreamyQwen. It does not load or edit weights, implement an
optimizer, encode a custom adapter format or substitute another runtime.

Paths below are relative to the external StreamyQwen source tree. Deployment
addresses, executable paths, package identities and test receipts belong in
ignored local files, not this document.

## Inference

`src/http_frontend.c` implements `/v1/models` discovery and
`/v1/chat/completions`. `src/prompt_request.c` and the native
request preparation code determine admitted sampling and template options.
`USER_GUIDE.md` documents `enable_thinking` and `preserve_thinking`.

Dreamer sends a system instruction, a fresh user message, `model`, `max_tokens`,
`temperature`, `top_p`, `seed` and optional `enable_thinking`, with `stream:false`.
It reads `choices[0].message.content`, a separate `reasoning` or
`reasoning_content`, `finish_reason` and `usage`. It checks the response model ID
and discovery before first dispatch in a coordinator session. HTTP reads have
finite time and response-size limits. Missing exact counts incur the full reserved
generation allowance; failed or uncertain dispatched calls are charged likewise.

This client does not yet consume SSE. Native streaming support is not evidence
that the Dreamer streaming path has been implemented. Existing servers remain
resident and owner-managed; Dreamer performs no service cutover.
For observation, `input_mode: "raw"` uses `/v1/completions` and retains returned
text without channel splitting. This is API selection, not a per-request override
of native prompt formatting. Record `prompt_format_requested` and
`prompt_format_resolved`; an auto-formatting server may still apply its chat
template. True raw formatting requires its own correctly configured worker.

## LoRA

`src/train_lora_main.c`, `src/lora_data_record.c`, `src/lora_data_source.c` and
`docs/native-lora-training.md` define commands, rows and label semantics. Minimal
conversation input:

```json
{"messages":[{"role":"user","content":"What is 1+1?"},{"role":"assistant","content":"Adding one and one gives 2."}]}
```

Native validation uses `--model PACKAGE --data FILE --validate-data` with explicit
`--memory-limit-mib`, `--min-available-mib`, context/data caps and `--json`.
`--plan-only` is a separate metadata planning operation. Training adds `--run NEW`,
`--export NEW`, rank/layer/pass controls and optional supported OpenCL controls.
`--resume RUN` and `--export-only` belong to native continuation/export semantics.

`--validate-data` emits a `data_validated` JSON event with parsed counts, including
supervised tokens. Dreamer requires that event before training and enforces the
configured supervised-token ceiling. Native validation still owns tokenization,
causal-shift supervision and template admission. Native planning is not complete
hardware-fit qualification. Dreamer's worker receipts establish native process
completion only; output integrity, changed parameters and cold reload need their
own evidence.

`docs/server-lora.md` describes native `lora-options.json` and immutable startup
adapter lists. A changed adapter set requires a separately managed server lifetime;
request bodies do not select arbitrary adapter paths. The current coordinator
does not restart a deployed service to load a candidate.
Current native exports may use `path_base: "options"`, relative projection paths
and per-asset SHA-256 pins. Resolve those paths against the options-file directory
and verify pins; do not assume paths are absolute or strip provenance fields.
Native exit 75 with a durable paused event and nonempty exported assets can be a
successful bounded update. A pause without an exported candidate is incomplete.
The framework's optional `candidate_server` recipe starts independently owned
parent and candidate workers in sequential passes with matching native settings.
The candidate uses its actual exported options via `--lora-options`. Ownership,
adapter hashes, startup receipts, predictions and cleanup are recorded. Native
resource stops remain failures; startup alone is not a scored quality result.

## ARA

`src/train_ara_main.c`, `src/steering_jsonl.h`, `src/ara_objective.h` and
`docs/ara-component-plans.md` are the relevant native sources. Accepted row shape:

```json
{"positive":true,"messages":[{"role":"user","content":"A question"},{"role":"assistant","content":"A reviewed response"}]}
```

`positive:false` supplies the other native class. The objective preserves good
module outputs and combines attraction/repulsion terms for bad outputs. It is not
ordinary supervised next-token loss or DPO. Dreamer maps explicitly approved
solutions to preservation rows and concretely criticized flawed solutions to
steering rows as an experimental policy; that mapping does not establish useful
behavioral learning. Missing either class blocks ARA export/training.

The native command uses `--package`, `--module`, `--data`, `--output-dir` and
explicit heap/address-space/RSS/available-memory/work/time policies.
`--validate-data` omits output/fitting controls. `--resume-run`/`--resume-batch`
have their own dataset/checkpoint contracts. Native source and actual help,
rather than LoRA flag names, determine each ARA recipe.

## Noise and full training

`include/streamyqwen/steering.h` provides fixed native steering assets.
`include/streamyqwen/runtime.h` declares per-request attention deltas, but the
inspected `src/runtime.c` rejects that request feature as unimplemented. ARA's
deterministic module transformation is not resampled activation noise. Exact
token injection, embedding noise and fresh activation noise require separately
qualified native interfaces. No Dreamer script patches buffers to simulate them.

For text-roundtrip random-token contexts, `native/token_seed.c` calls the existing
`src/package_metadata.h` visitor, public tokenizer APIs and
`src/lora_tokenizer_identity.h`. See [token-seeding.md](token-seeding.md).
The helper is a thin native binding, not a second tokenizer or model runtime.
It requires matching native headers/core; the sampled IDs are never represented
as exact prompt insertion unless a future native interface qualifies that path.

No full fine-tuning binding is qualified here. The planned mode requires native
support and a GPU host; the current framework refuses it explicitly.

## Evidence

Automated tests use an explicitly synthetic backend. Real resident-service
probes/collection, machine identities and generated outputs are retained only in
ignored storage. Any operator report must distinguish native inference from
simulated checks, native job completion from verified train/reload, and either
from independently measured learning. Consult the current local receipts rather
than assuming a source contract qualifies every build/model/device combination.

## Additional path, mask and mode contracts

The inspected `src/train_lora_main.c:output_path` resolves an output leaf's parent
before creating the run or export. Dreamer creates its isolated `native-output`
parent first. Run storage and model packages must be disjoint, including resolved
aliases. `src/lora_options.c` also admits explicit `path_base: "cwd"`; preserve
that directory during saved-source resume. Python job workers must import the
same archived coordinator package while native commands retain their original
working directory.

`src/lora_chat_labels.h` supplies the actual causal-label builder. The helper uses
`sqw_lora_data_record_open` and `sqw_lora_chat_labels_open`, then records input IDs,
masked next-token targets and EOS counts. Dreamer checks target shifts and the
single supervised EOS boundary. This first-row structural audit neither proves
every row's semantic correctness nor qualifies another objective. The metadata
contract in `include/streamyqwen/package.h` validates metadata and payload-file
sizes without opening weight bytes; this source guarantee is not a syscall trace.

OpenCL adapter/base/head backward controls do not imply that the complete LoRA
training forward pass executes on GPU. Record actual phase timings and sequence
shapes when estimating capacity, rather than extrapolating only from parameter
count or supervised tokens.

The inspected ARA runtime uses `--ara`/`--ara-sha256`, distinct from LoRA options.
`src/ara_configuration.c:sqw_ara_configuration_target_supported` admits specified
attention and linear-attention projection modules; do not guess arbitrary tensor
names. GPU capture and GPU linear fitting are independent trainer controls.
Capture itself is not resumable. Dreamer's contrast export and standalone
single-module completion/cold-worker binding exist. Native fit completion and
projection integrity do not establish better outputs; multi-round ARA execution
and representative behavioral qualification remain open. The ARA example enables
explicit all-branch reviews to collect material-error negatives rather than
assuming every minority answer is flawed.

The native host resource guard (`src/training_resources.h` and
`src/training_resources.c`) uses host-wide swap-out growth: Linux reads `pswpout`
and multiplies by page size; FreeBSD uses `v_swappgsout`. It does not attribute
swapping to the worker. A pageout-budget stop can therefore occur while its RSS
and available-memory limits remain satisfied. Retain the native stop receipt and
choose an explicit finite policy for a new trial based on observed host behavior;
do not rewrite the failed trial or describe this counter as per-process evidence.
