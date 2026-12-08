# Random-token contexts through SQW

`random_tokens_text` samples ordinary token IDs through a small native adapter,
decodes through SQW, and re-encodes the UTF-8 text through SQW before insertion
into normal inference. It works with chat dreaming, bare continuation and question
discovery. It is explicitly a text-roundtrip condition, not exact insertion of
the sampled IDs into a rendered prompt. The native inference API remains
responsible for chat formatting and final tokenization.

The framework implements no alternative tokenizer. `native/token_seed.c` calls
SQW's metadata visitor, tokenizer functions and canonical tokenizer identity API.
It never loads an executable package or accesses weight tensors. The metadata
visitor's source contract stats payload files without opening/reading weights;
this is an API/source guarantee, not a syscall-trace qualification.

Build the adapter against a matching isolated SQW source snapshot and its native
core archive. The private metadata/identity APIs require requalification when
SQW changes. Using an unrelated installed library with current headers is unsafe.
Use existing compiler/linker dependencies; ask before installing anything missing.
After building that snapshot's `library` target:

```sh
cc -std=c99 -O2 -Wall -Wextra -Werror \
  -I/PATH/TO/SQW/include -I/PATH/TO/SQW/src native/token_seed.c \
  /PATH/TO/SQW/build/lib/libstreamyqwen.a \
  -lm -pthread $(pkg-config --libs libutf8proc) -o local/sqwdreamer-tokenizer
```

The helper protocol is bounded:

```sh
local/sqwdreamer-tokenizer /PATH/TO/PACKAGE sample 71403 16
printf '%s' 'A text fragment' | local/sqwdreamer-tokenizer /PATH/TO/PACKAGE encode
local/sqwdreamer-tokenizer /PATH/TO/PACKAGE labels < local/training-row.jsonl
local/sqwdreamer-tokenizer /PATH/TO/PACKAGE modules
```

Configure a local command as `["/PATH/TO/HELPER", "/PATH/TO/PACKAGE"]`, or an
SSH command as `["ssh", "SSH_HOST", "/PATH/TO/HELPER", "/PATH/TO/PACKAGE"]`.
Hostnames and real package paths belong only in ignored local profiles. The
adapter sends encoded text over stdin and shell-quotes remote arguments.

The `labels` operation accepts one native chat training record and uses SQW's
actual record loader and causal-label builder. It returns input IDs, masked
next-token labels and supervised EOS counts. Set `training.label_inspector` to
the helper/package command to audit the first frozen dataset row before LoRA
training. The default `require_mask_audit: true` refuses training without it.
This structural fixture audit does not establish semantic correctness of every
dataset row or qualify a different training objective.

`modules` enumerates resident two-dimensional tensors admitted by SQW's own
`sqw_ara_configuration_target_supported` filter, with their canonical names and
input/output dimensions. It reads native metadata only. Use those returned names
when preparing ARA recipes; this query does not load weights, capture teacher
activations, fit a projection or qualify runtime application. This operation adds
a dependency on the matching private `ara_configuration.h` contract.

Sampling is uniform with replacement over a documented filtered pool, using a
versioned SplitMix64 generator and rejection sampling to avoid modulo bias.
Exclude native special/added/EOS entries, empty tokens and delimiter-like entries.
Excluding all added entries is conservative and may also exclude ordinary added
tokens. Record the eligible pool policy/size and canonical native tokenizer
identity. Different variants can have different pools: identical random seeds
alone do not establish matched contexts. Use a common recorded context corpus
when designing paired model comparisons and verify target tokenizer admission.

Each seed records sampled IDs, decoded bytes as hex, UTF-8 text, replacement of
invalid UTF-8, re-encoded IDs, isolated-text ID equality, native identity and
eligibility. Control characters (other than whitespace) and re-encoded forbidden
tokens make a seed ineligible; no silent resampling or fallback to concepts is
allowed. Invalid UTF-8 becomes explicit replacement text and is never represented
as exact ID preservation. Even equal isolated-text IDs can change at prompt
boundaries, so `exact_prompt_token_insertion` remains false.

Question discovery receives only seed text and an optional initial thought, not
hashes, RNG integers or token IDs. Inspection retains the full provenance. Direct
observation receives the text itself, without a chosen-topic instruction. All
inference still goes through SQW; generated content remains inert archived data.
