# StreamyQwen binding contracts

Dreamer invokes SQW's HTTP server, native trainers and metadata/tokenizer APIs.
It does not implement a model loader, tensor operation, gradient or optimizer.
The source references below identify the inspected contracts, rather than a
promise that every SQW build supports them. Pin native binary/library hashes
and requalify bindings after an SQW update. Keep machine-specific receipts and
all model/run data outside Git.

## Resident inference

Source: SQW `src/server_main.c` (configuration/CLI) and
`src/http_frontend.c` (HTTP handling). Dreamer binding:
[`backend.py`](../sqwdreamer/backend.py), [`workers.py`](../sqwdreamer/workers.py).

- Discover the configured model through `GET /v1/models`. Its advertised ID is
  checked; this does not attest weight bytes. The artifact fingerprint is pinned
  separately by the operator.
- Chat uses `POST /v1/chat/completions` with fresh messages per branch, explicit
  sampling parameters, token cap, seed and optional `enable_thinking`.
- Read final text from `message.content` and any exposed reasoning from
  `message.reasoning_content` or `message.reasoning`. Retain the native finish
  reason, token accounting and complete raw response.
- Completion uses `POST /v1/completions`. This alone does not establish bare
  continuation: the server must resolve its prompt format to `raw`.
- Owned workers use the real `--config`, `--check-config` and adapter arguments.
  Shared endpoints are queried without restarting or reconfiguring their service.

## Metadata, token sampling and training masks

Source: SQW `include/streamyqwen/package.h`, `src/package_metadata.h`,
`src/lora_tokenizer_identity.h`, `src/lora_chat_labels.h` and
`include/streamyqwen/tokenizer.h`. Dreamer binding:
[`native/token_seed.c`](../native/token_seed.c) and
[token-seeding notes](token-seeding.md).

The helper uses `sqw_private_package_visit_metadata`, native tokenizer functions,
`sqw_lora_tokenizer_identity`, `sqw_lora_data_record_open` and
`sqw_lora_chat_labels_open`. Compile against the matching headers and core archive.
The metadata visitor's contract permits payload-file size checks without opening
their weight bytes. This source contract is not a syscall-trace qualification.

Random contexts are explicitly text-roundtrip seeds, with sampled and re-encoded
IDs preserved. Exact prompt-token insertion is not claimed. Label inspection uses
the actual native causal-mask builder; Dreamer checks shifted targets, counts and
the supervised EOS boundary. The first-row audit does not prove every row's
semantic correctness or qualify another objective.

## LoRA

Source: SQW `src/train_lora_main.c` (`output_path`, validation, planning, export)
and `src/lora_options.c` (options loader). Dreamer binding:
[`native.py`](../sqwdreamer/native.py), [`engine.py`](../sqwdreamer/engine.py).

Native chat JSONL uses `messages` plus supported template options such as
`enable_thinking`. Dreamer serializes its selected answer objective through this
loader. Rejected outputs are not positive supervision.

The inspected executable provides `--model`, `--data`, `--validate-data`,
`--plan-only`, `--run` and `--export`. Its output-path resolver requires each
leaf's parent to exist; Dreamer creates its isolated `native-output` parent first.
Model and output/storage trees must remain disjoint, including resolved aliases.

Native plans distinguish metadata planning from model execution/device probing.
They are not evidence of full-job fit. OpenCL adapter/base/head backward options
are separate controls; their presence does not imply the complete training
forward pass executes on GPU.

An intentional bounded stop can return exit 75 with a durable `paused` receipt,
completed optimizer steps and exported assets. Dreamer recognizes that specific
case; it does not treat arbitrary failures as successful training. Native exports
remain opaque, hash-verified assets. `--lora-options` loads them in new workers.
The native options loader supports `path_base: "options"` and `"cwd"`; preserve
the corresponding directory semantics. Dreamer also confines assets to the
declared artifact root.

New-data optimizer continuation is not qualified. The explicit cumulative-refit
mode explores with the preceding adapter but trains cumulative selected examples
from the original package with a reset optimizer. It is not warm-start training.

## ARA

Source: SQW `src/train_ara_main.c` (`usage`, validation/capture/fitting/export),
`src/ara_configuration.c` (`sqw_ara_configuration_target_supported`) and
`src/server_main.c` (native `--ara` arguments).

The native trainer uses `--package`, `--module`, `--data` and `--output-dir`.
It accepts positive/negative prompt or chat records, captures through SQW and
fits its own projection objective. Host heap/RSS/availability policies are
explicit. `--validate-data` is metadata-only; it does not qualify teacher capture
or fitting. GPU capture and GPU linear fitting are independent options.

Only admitted attention/linear-attention projection modules are supported;
arbitrary tensor names must not be guessed. The runtime exposes `--ara` and
`--ara-sha256` for native projection assets, distinct from LoRA options.
Captured datasets, native checkpoints and projections have separate resume and
publication rules. Capture itself is not resumable in the inspected trainer.

Dreamer's ARA contrast export exists. Complete train/apply/cold-reload and strand
execution remain unqualified; the current managed candidate lifecycle is LoRA
specific. Do not equate ARA mode selection with a qualified LoRA-equivalent loop.

## Later full fine-tuning

Dreamer currently refuses full fine-tuning. No full-training binding or memory
planner has been qualified here. A later binding must use SQW's actual interface,
require GPU execution, write isolated outputs and demonstrate optimizer recovery
and unchanged originals. No replacement trainer or CPU fallback is implied.
