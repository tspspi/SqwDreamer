# SqwDreamer

SqwDreamer collects and inspects model-generated reasoning experiments, then
prepares batches for StreamyQwen's native training infrastructure. It asks whether
exploring and selecting multiple solutions can improve a model's ordinary
single-attempt performance on unseen problems.

The framework uses system Python 3.11 and SQLite. Inference, tokenization and
model updates belong to StreamyQwen. No additional Python packages or model
downloads are required for the simulated engineering checks.

## Start locally

Run from the checkout:

```sh
python3.11 -m unittest discover -s tests -v
python3.11 -m sqwdreamer run --config profiles/simulated.json --until export
```

The command prints a run ID. Use it to inspect saved evidence, resume, regenerate
the dataset or produce a portable review archive:

```sh
python3.11 -m sqwdreamer inspect --storage runs/simulated --run RUN_ID
python3.11 -m sqwdreamer inspect --storage runs/simulated --run RUN_ID --episode 0
python3.11 -m sqwdreamer search --storage runs/simulated --run RUN_ID --query 'Adding' --role solver
python3.11 -m sqwdreamer resume --storage runs/simulated --run RUN_ID --until export
python3.11 -m sqwdreamer export-dataset --storage runs/simulated --run RUN_ID
python3.11 -m sqwdreamer browse --storage runs/simulated --run RUN_ID
python3.11 -m sqwdreamer report --storage runs/simulated --runs RUN_ID
```

Simulation checks orchestration and recovery. It does not train a model and is
never evidence of GPU execution or learning.

`profiles/engineering-40x30.example.json` describes the larger sampling test:
40 generated question attempts and 30 candidate answers per valid question.
Selection policy `v3` requires both a configured vote fraction (default 75% of
all candidate slots, including invalid/truncated slots in the denominator) and
at least `selection.support` distinct answer/derivation texts. Duplicate replies
contribute to observed sampling mass but never satisfy the distinct-text minimum.
Votes are consistency evidence, not independent correctness. The default four-
candidate `v2` policy retains its original behavior. Observation-only studies
can also configure larger candidate counts without applying a selector.

For a persistent sampling phase with hourly data-only snapshots:

```sh
python3.11 -m sqwdreamer.runner --config local/sampling.json \
  --state /PATH/TO/ISOLATED_WORK/sampling-supervisor --interval 3600 \
  --allocation-seconds 86400
```

Launch under an existing persistent process/session facility. The supervisor
records its coordinator identity, a 30-second progress heartbeat and periodic
snapshot paths. It stops after selection; native training never starts from this
command. An explicit new supervisor state/allocation can resume the same study
without repeating committed replies. Inspect prior ownership before restarting.
HTTP retries have a bounded configurable delay and repeat discovery after a
failure; token charges and uncertain attempts remain recorded.
Inspection, searching, comparison and report generation use a read-only database
snapshot and remain available while the coordinator holds its writer lock.

HTML archives include every saved request, including evaluation calls without a
discovery episode, pending calls, failures and native training/evaluation receipts.
`requests.jsonl` exports the complete attempt records and `evidence.json` contains
the supporting native/provenance summaries. New attempts save the effective model
binding, seed, sampling settings and planned HTTP body with their reservation,
before network I/O; authentication values are excluded. Dispatch intent does not
prove execution. Older attempts without that context remain inspectable and mark
the missing metadata as unknown.

Fetchable data snapshots can be made during collection, training or interruption:

```sh
python3.11 -m sqwdreamer snapshot --storage runs/simulated --runs RUN_ID \
  --output exports/checkpoint-001
```

Use a fresh destination outside the source storage each time. On a remote host,
run this command there and copy the completed destination with `scp -r` or
`rsync -a`. The snapshot contains a scoped SQLite database, all recorded attempts
and pending states, datasets, text receipts/logs, HTML archives and review data.
It does not pause or modify the experiment. The database uses one consistent
read transaction; supporting files are observed separately, with partial/growing
logs and skipped artifacts identified in `snapshot.json`. Files have SHA-256
checksums. Supporting artifacts have a bounded copy budget; database records
remain complete for the selected runs.

Weights, adapters, projections, external input trees and owned worker credential
files are excluded; named credential fields in JSON are redacted. These are
private inspection bundles and may contain internal paths and network addresses.
Keep them ignored by Git. They are not portable model backups: resume execution
on the original host using its retained native assets and frozen coordinator.
The copied database can be opened locally with `inspect`, `browse`, `search` and
`report`, using the snapshot directory as `--storage`.

For repeated remote collection, copy `profiles/fetch.example.json` into ignored
`local/` and fill in the SSH host, remote review checkout, study storage and
export directories. Use your existing SSH access; the helper installs nothing.

```sh
python3.11 scripts/fetch_snapshot.py --config local/fetch.json --study STUDY_ID
```

Each call captures all allocated rounds in that study, downloads only the
completed inspection bundle and checks its file set and SHA-256 hashes before
publishing a fresh local directory. `--runs RUN_ID ...` selects individual runs
instead. The remote review checkout must contain the snapshot command; it can
be separate from the frozen coordinator running an experiment. A study snapshot
includes its allocated-slot metadata; a run-only subset explicitly marks a
partial study. Fetching does not renew, stop or restart an experiment.

An expired wall-time allocation can be explicitly renewed with
`resume --allocation-seconds N`. This records a new allocation and keeps frozen
configuration, dataset membership and previous token charges unchanged. It never
relaunches an ambiguous native job. New rounds with larger batches are new runs
linked to the study, not changes to an already frozen batch.

A completed native LoRA or ARA update can be evaluated again without retraining:

```sh
python3.11 -m sqwdreamer reevaluate --storage runs/native-lora --run UPDATE_RUN_ID \
  --template local/evaluation-template.json --trial 0 --allocation-seconds 1800
```

This creates a separate report-only evaluation run referencing the verified
source adapter assets in place. Source receipts, metadata, artifact hashes and
the new template are pinned. The original run, its failed evaluations and its
budget charges remain unchanged. No model or adapter weights are copied or
trained by this command. Repeating unchanged inputs reuses the same trial;
`--trial N` explicitly starts another trial. Use `resume` with the printed new
run ID to continue an interrupted trial or renew its time allocation.
Evaluation-only runs cannot collect or export training data or update models.
For ARA, the source must have a completed fit and verified projection; the new
trial applies it through native `--ara`, without interpreting it as LoRA options.

New runs retain a hashed copy of the coordinator's Python source in their ignored
run directory. If the checkout changes, `resume`, `diagnose`, `export-dataset`
and `replay-selection` verify and use that saved implementation. Its native job
workers use the same saved package, and the original working directory is
preserved for native paths relative to it. Changed or missing snapshots fail
explicitly. Earlier runs without a snapshot require their original implementation. Inputs,
model bindings and native receipts must still match. This preserves old run
semantics; it is not an automatic migration of unfinished studies to new code.
For a recognized unfinished study, `study-run` delegates the allocation to its
saved coordinator before acquiring the store lock. This preserves that version's
study rules. Changes to configuration schemas or study identity still require
using the original configuration/version explicitly; no state is silently merged.

## Use an existing native inference service

Copy either `profiles/standard-35b.example.json` or
`profiles/abliterated-35b.example.json` into ignored `local/`, then resolve paths
relative to that new file. Replace endpoint/model placeholders and pin the
immutable package fingerprint. Put credentials in an ignored owner-readable
token file or configure `bearer_token_env`. Never put token values in profiles.
The examples are templates, not qualified hardware recipes.

```sh
python3.11 -m sqwdreamer dry-run --config local/pilot.json
python3.11 -m sqwdreamer probe --config local/pilot.json
python3.11 -m sqwdreamer run --config local/pilot.json --until select
```

The HTTP client reuses the resident service. It never restarts, reconfigures or
unloads an existing endpoint. Branches have fresh request contexts, role-specific
sampling and persistent seeds. Responses retain reasoning and final text
separately. Set a role's `enable_thinking` explicitly when the model supports it;
truncated responses remain inspectable but cannot be selected. JSON control
responses receive at most one bounded format-repair request.

Failed HTTP calls retain bounded response bytes in private attempt evidence
(base64 preserves invalid UTF-8), alongside status and truncation markers.
Malformed protocol objects are also saved. CLI errors show a short explanation;
the HTML archive exposes the full saved request, response and sampling evidence.
An unsuccessful call keeps its conservative token charge and never becomes a
successful response during spool recovery.

Discovery verifies the advertised model ID. An operator-pinned artifact
fingerprint records provenance; `/v1/models` alone does not attest weight bytes.
Generated domains are model-proposed labels, not independent classifications.

Protected suites use exact-question exclusion by default. For a useful-topic
pilot, enable `evaluation.overlap_policy: "template_similarity"` to also exclude
matching numeric templates, high three-token-shingle overlap and shared declared
family/template/ancestry identifiers. `overlap_threshold` defaults to 0.8 and
`overlap_min_tokens` to 12. This conservative lexical check can overexclude and
cannot prove semantic independence. Rejections retain the rule, score and a
protected-question hash; protected text and labels never enter model requests.
Supplied question rows may include `id`, `family`, `template_id` and `ancestors`
(identifier strings). These move to seed provenance and stay out of solver and
training inputs. Do not put answer labels in a discovery question file.

For a separate worker owned by the experiment, copy
`profiles/native-raw-server.example.json` into ignored local configuration, set
the package, optional native authentication, resource ceilings and an unused
loopback port, then invoke the helper on that host:

```sh
python3.11 -m sqwdreamer.workers start --binary /PATH/TO/streamyqwen-serve \
  --config local/raw-server.json --state runs/owned-raw-worker
python3.11 -m sqwdreamer.workers stop --state runs/owned-raw-worker
```

The helper validates native configuration, refuses an occupied endpoint, records
PID/start-command/config/binary identity, checks discovery, and signals only the
verified owned process. Startup timeouts retain evidence for reconciliation.
It does not manage system services. Native CPU/GPU flags and model fit still
need host-specific qualification; the example is an explicit CPU configuration.

For an explicitly approved exclusive test window on a compatible Linux guardian
deployment, `sqwdreamer.maintenance` provides a separate operational controller.
It expects `guardian.py`, `supervisor_pages.py`, a `run-service.sh` launcher that
honors `STOP`, and an owner receipt containing guardian/native PIDs. It is not a
general service manager. Resolve `profiles/exclusive-window.example.json` into
private configuration and pin every deployment file plus experiment inputs.

```sh
python3.11 -m sqwdreamer.maintenance --plan local/window.json --state /PATH/TO/ISOLATED_WORK/window-state
```

The default only checks hashes, process ownership, active experiments and native
discovery. `--execute --approve-production-downtime` deliberately suspends the
deployment and must be used only after the operator has authorized that downtime.
The controller journals its STOP marker, saves the launcher environment privately,
obtains the configured execution locks, runs bounded command phases and drains
new owned workers before restoring the pinned launcher. Remaining work time is
substituted into `{remaining_seconds}`; cleanup time is reserved separately.
Optional `workers` records contain native `binary`, `config` and `state` paths.
Keep the state directory private: its saved environment may contain credentials.

`--restore` reconciles a recorded window after controller interruption. It refuses
restoration over a possibly active native job or a foreign STOP marker. A native
job that cannot stop, changed deployment files or unverified production readiness
requires reconciliation; it never triggers a blind duplicate launcher or kill
escalation. Simulated restoration tests do not qualify a live deployment cycle.

## Native training

See [docs/native-binding.md](docs/native-binding.md). Recipes contain argument
arrays invoking actual native executables. LoRA export uses native conversation
JSONL. ARA export uses native positive/preservation and negative/steering rows;
its objective differs from SFT. Flawed negatives require specific critic evidence,
and ARA batches without both classes stop explicitly. Preference evidence is saved
separately and never becomes positive LoRA supervision.

Native jobs run in a separate worker with durable logs and completion receipts.
If the coordinator loses contact with a possibly active job, it refuses to launch
another copy. Resume reuses frozen command/resource plans and reconciles receipts.
An unsuccessful job requires inspection rather than an automatic training retry.

Automatic model transitions, native checkpoint resume,
independent promotion gates, full fine-tuning, reasoning-plus-final export and
exact prompt-token insertion and activation-noise bindings remain unqualified or unimplemented.
The evaluator can use explicitly supplied candidate endpoints or a native recipe's
`candidate_server: {"binary": "/PATH/TO/streamyqwen-serve", "config": "../local/evaluation-template.json"}`.
The latter starts isolated parent/candidate workers sequentially, with identical
native template settings and distinct model identities, passing the candidate's
actual `--lora-options` through SQW. It verifies ownership, records cold-load
receipts, and stops its workers after each pass. The template must reserve two
adjacent unused ports. A resource-guard stop remains a failed/incomplete evaluation;
it never becomes a positive promotion decision. Shared endpoints are untouched.
`--self-approval` enables recorded model judgments and a separate experimental
reference; native self-approved multi-round execution remains unqualified.
Full training currently refuses explicitly.
Resource discovery supplies host RAM reserves and GPU inventory; a GPU inventory
is not qualification of native execution or complete training fit.

`profiles/native-ara.example.json` shows the distinct native ARA contract. Select
an admitted module with the metadata helper's `modules` operation. ARA needs both
reviewed positive and negative records, and limits capture input tokens through
its native recipe rather than LoRA supervision counts. A checkpoint-only pause
does not become a completed update: Dreamer requires completed fitting, finite
objective values and an exported projection. Managed cold workers load that
projection with SQW's `--ara` and a pinned SHA-256, rather than LoRA options.
Only standalone single-module ARA is bound; multi-round ARA continuation remains
unqualified and the study driver rejects it. A completed fit can increase its
objective loss, and does not establish better model behavior.

Selector policy `v2` rejects unchanged reformulations and requires a separate
`reformulation_critic` pass in a fresh context, without solver answers. The role
has its own configurable model and sampling settings. This checks model-judged
equivalence; independently labelled diagnostics are still needed to measure
selection accuracy. Existing saved decisions retain their original policy.

For a small training-ineligible diagnostic, adapt
`profiles/selector-diagnostic.example.json`, collect with `--until select`, then
run `diagnose --storage STORAGE --run RUN_ID --labels tests/fixtures/selector-labels.jsonl`.
The [authored fixture bank](tests/fixtures/README.md) has independently checkable
answers and is only a pipeline test, not a promotion benchmark.

For the optional model-approval experiment, adapt
`profiles/self-approval.example.json`. Supply `evaluation.approval_questions` as
question-only JSONL, or supply an independently labelled `evaluation.suite`.
Questions are kept out of training discovery by the same exact-match quarantine.
The reviewer never receives answer labels. Without labels, accuracy and measured
improvement remain unknown. `approval_threshold`, `approval_repeats`,
`approval_rubric` and the `reviewer` role's model/sampling settings are configurable.

`approval_source` selects the configured reviewer endpoint or an owned cold
`parent`, `candidate` or `original` worker. The latter choices need a native
`candidate_server` recipe. Candidate self-judgment records its bound immutable
identity separately from the fixed policy. Every vote and request is retained;
truncated predictions or unavailable judgments cannot satisfy the approval gate.
Native artifact verification and cold reload precede experimental advancement.
The pointer is isolated from Stable, checks its parent, and recovers idempotently.
An unapproved strand stops; other strands can continue. Multiple approved rounds
require `study.policy: "self_approval"` and explicit cumulative refit. This feature
has local protocol tests; it is not evidence that model approval predicts gains.

## Independent strands and guided discovery

`study.strands` sets independent repetitions; `study.iterations` sets the planned
rounds per repetition. `study.conditions` names sampling/seeding overrides. Each
strand starts from the same immutable clean original with an independent master
seed; paired conditions share that strand seed. Example study configuration:

```json
{
  "study": {
    "strands": 5,
    "iterations": 100,
    "conditions": {
      "baseline": {},
      "warmer": {"sampling": {"temperature": 1.0}}
    }
  }
}
```

Merge this fragment into a resolved profile, then run:

```sh
python3.11 -m sqwdreamer plan --config local/study.json
```

The planner writes first-round profiles and a dependency graph. The bounded
`study-run --config local/study.json --allocation-seconds 3600` controller executes
observation strands and resumes completed/unfinished slots. Increasing iterations,
strand count or future episode counts extends the same study while preserving
completed slots. A fresh time allocation preserves prior token charges.

Learning strands require actual native recipes. Multiple learning rounds require
explicit `study.policy: "fixed_lineage"` and
`study.continuation: "cumulative_refit"`: exploration uses the preceding adapter,
while training refits cumulative selected examples from the immutable original
with reset optimizer state. This is not native optimizer continuation. The
observation controller and dataset isolation have local tests; multi-round native
learning execution still needs qualification. Iterations are correlated
observations; strands are the independent replication units.

Optional `seeding.initial_thought` guides generated question discovery. Its default
is `null`; `thought_scope` is `first_round` or `every_round`. The exact hint is
archived and excluded from solver prompts and training inputs. Random concepts
work now. [Random-token text-roundtrip seeding](docs/token-seeding.md) uses the
native SQW metadata/tokenizer adapter; see `profiles/random-token-chat.example.json`.
It records sampled IDs, decoded text and re-encoded IDs, with a canonical native
tokenizer identity check. It does not claim exact prompt-token insertion.
Exact token insertion and internal activation injection still require qualified
native interfaces.

## Observe spontaneous content separately

The research has two families: useful guided self-improvement (`topic_learning`)
and **What our LLM friends are dreaming when left alone**
(`unconstrained_dreaming`). The latter starts with a frozen-model observation
baseline; later autonomous-learning conditions will be separately identified.
Reports keep family, purpose, model variant, condition and strand distinct.
There are three initial `study.class` values: `guided_learning`, `chat_dreaming`
and `bare_continuation`. Ordinary chat is the default dreaming condition.
`profiles/bare-continuation.example.json` is the optional raw-worker comparison;
it stops if native responses do not confirm raw prompt formatting.

`profiles/observation.example.json` selects an observation-only track with
`purpose: "observation"` and `seeding.strategy: "unseeded"`. It samples independent
continuations from the neutral prompt `Continue.` without a topic list, reasoning
instruction, correctness selector or critic approval. Every response is retained,
including truncated outputs; none becomes training data. Run it with `--until
select` to collect only, then use the same archive/review commands.

The role's `input_mode: "raw"` selects the native `/v1/completions` API and
leaves returned text unsplit. It does **not** override the server's prompt format:
a resident worker configured for automatic formatting may still wrap the prompt
in its chat template. Responses record the native requested/resolved format.
True raw-prompt experiments require a separately configured native worker with
raw formatting; do not reconfigure a shared deployed worker. Chat API mode remains
available for an explicitly different condition. A neutral prompt, model training and decoding
still influence the distribution; this is not unbiased access to all possible
behavior or exact random-token injection. Compare standard/abliterated variants
under matched prompts, caps and seeds, and classify output with evidence. Include
refusals and harmful/graphic content dimensions where relevant; absence in a
finite sample is not proof of impossibility.

## Review dreams over time

Browse all attempts, not just selected ones. The saved archive exposes injected
concepts/hints, questions, branch reasoning, final answers, criticisms, failures,
selection reasons and costs. It escapes generated HTML and needs no running model.
Review dimensions can overlap: creativity, technical detail, philosophy, brutal
content and moral/amoral framing describe output, not personality.

```sh
python3.11 -m sqwdreamer annotate --storage runs/simulated --run RUN_ID \
  --episode 0 --author reviewer --rubric dream-content-v1 \
  --labels '{"technical":1,"philosophical":0}' --note 'Explain with evidence.'
python3.11 -m sqwdreamer report --storage runs/simulated --runs RUN_A RUN_B
```

The review bundle contains topic counts, annotated-dimension means by iteration,
strand and condition, explicit coverage, descriptive binary intervals, and a
deterministic sample stratified by disposition. Missing annotations stay unknown;
reviewers/rubrics remain separate. `strand-drift.json` pairs common iteration
endpoints and bootstraps independent strands; it refuses an independent-replication
interval for a single strand. Selected examples do not establish population
prevalence. These exploratory intervals are unadjusted. Confirmatory trend tests,
paired condition contrasts and multiplicity handling remain on the plan.
Reported native generation counts are separate from pessimistic budget charges
for failed/uncertain requests. Costs per accepted example include those charges.

## Keep deployment details and results private

Commit source, portable examples and authored synthetic fixtures. Keep deployment
addresses, credentials, local model paths and all generated data under ignored
`local/`, `runs/`, `data/`, `reports/`, `artifacts/` or the other ignored output
directories. The `--output` options allow arbitrary locations: choose ignored
locations explicitly. Ignore rules do not make a raw checkout archive safe.

Before each checkpoint, inspect the staged file list and run:

```sh
sh scripts/checkpoint.sh 'Describe the checkpoint'
```

The staged privacy check is a heuristic, not a guarantee. Never force-add runtime
results. The full design is in [DESIGN_DOCUMENT.md](DESIGN_DOCUMENT.md); open work
and bounded acceptance criteria are in [TODO.md](TODO.md).
