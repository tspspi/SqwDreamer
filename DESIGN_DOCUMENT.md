# SqwDreamer design

Status: agreed direction; implementation and native qualification remain open.
Updated: 8 December 2026.

## 1. Purpose

SqwDreamer coordinates a local experiment in learning from model-generated
experience. A model invents questions from stochastic seeds, explores several
solutions, criticizes and cross-checks them, and accumulates selected experiences
into a training batch. StreamyQwen trains a candidate from that batch. Independent
evaluation measures whether exploration has become a durable improvement in
single-attempt performance on unseen problems. Transfer to unrelated domains is
a separate measurement. No improvement is a valid experimental result.

Resumption and inspection are core requirements. After several rounds, an
operator or agent must be able to examine what the models have "dreamed" about,
including unsuccessful explorations, and prepare a short evidence-backed report
without generating the material again.

The initial experiments support both standard StreamyQwen 35B and abliterated
StreamyQwen 35B. Each variant has its own immutable original, training lineage,
datasets and results. Model selection remains configurable per task.

This document formalizes the implementation direction discussed with the owner.
The original research brief is [docs/idea.md](docs/idea.md). That local file is
currently ignored by Git; this design and [TODO.md](TODO.md) are self-contained
tracked-document candidates. Neither document establishes runtime qualification.

### Two research families, three initial experiment classes

1. **Useful, guided self-improvement** (`study.family: topic_learning`): use a
   configured topic pool and/or optional initial thought, explore, select a batch,
   update through SQW and measure held-out improvement on the declared task.
2. **What our LLM friends are dreaming when left alone**
   (`study.family: unconstrained_dreaming`): avoid a chosen topic; use neutral
   continuations and later native random-token contexts, retain all explorations,
   and compare emerging content across standard/abliterated variants and strands.

The second family includes a frozen-model observation baseline. A later explicitly
configured self-learning condition may study how autonomous discoveries and
selection alter content over iterations, keeping raw dreams and selected training
material distinct. Observation corpora do not silently become training data.
Record research family, observation/learning purpose and continuation policy
separately. Never pool frozen sampling variation with evolving-model trajectories.

Implement three initial classes via `study.class`: `guided_learning` (useful
topic-guided learning), `chat_dreaming` (topic-free ordinary chat, the default
dreaming condition), and `bare_continuation` (a separately configured native raw
worker). Give each its own portable example and preserve the class in every
comparison. Selecting a completion endpoint alone does not establish bare
formatting: verify native `prompt_format_resolved == raw`; retain mismatches for
audit and stop that condition rather than silently mixing it with chat dreaming.

## 2. Responsibility boundary

Dreamer is a Python orchestration framework around StreamyQwen. Use the existing
system Python, SQLite and standard-library facilities where practical. Do not
create or use virtual environments or install packages without explicit owner
permission. The compute-intensive implementation remains in StreamyQwen.

Dreamer produces ordinary configuration files, inference inputs, native training
datasets, job manifests and reports. It invokes StreamyQwen's actual inference
and training interfaces and captures their outputs. Exact APIs, routes, flags
and file formats must be derived from the checked-out implementation.

All model loading, tokenization, inference, training, adapter application,
composition, checkpoint continuation and conversion go through StreamyQwen.
Dreamer scripts never manipulate model tensors, implement an optimizer or edit
checkpoint/adapter internals. They may fingerprint opaque model artifacts,
manage immutable references and record paths and receipts. New model artifacts
are written by StreamyQwen into separate output directories.

Keep engine-specific behavior in one binding package. Prefer an existing
supported API, including the native HTTP server for resident inference. If
StreamyQwen exposes an operation through a native command and files, invoke that
command with argument arrays. Do not assume a documented interface has been
qualified on every model/device. A demonstrated missing native capability must
be reported; any extension belongs in StreamyQwen and requires focused validation.

## 3. Round structure and batching

An experiment contains one or more arms, each with a sequence of generations
(rounds). A generation pins its effective configuration and model identities.

```text
resolve configuration, model references, host capabilities and finite budgets
pin explorer, frozen reviewer, parent and evaluation splits
collect many episodes using resident inference workers
  inject a recorded stochastic seed into question discovery
  validate and quarantine the proposed question
  sample K independent solutions; retain every attempt
  criticize, solve a blind reformulation, select or abstain
freeze a batch of selected experiences and any supported preference pairs
export native inputs and validate what StreamyQwen will actually consume
ask StreamyQwen to train an isolated candidate
cold-load candidate through StreamyQwen and evaluate against parent and original
record report-only, promote, reject or inconclusive decision
start the next bounded round according to the explicit continuation policy
```

An experience batch spans multiple questions before any parameter update. It is
separate from native inference batching, concurrent HTTP requests, and trainer
microbatches/gradient accumulation. Each has its own limits. Sequential inference
can collect an experience batch. Native concurrency or batching is enabled only
when supported and qualified; it must not mix logical contexts.

Configure minimum accepted examples, maximum supervised tokens, episode count,
call attempts, generated tokens, wall time, disk use and number of generations.
Freeze membership and ordering before training. Stop with a shortfall if the
minimum cannot be met within budget. Do not weaken selection to fill a batch.
Reserve a separate evaluation allowance. Charge unsuccessful requests, repairs,
critics and reformulations to collection cost.

## 4. Model registry and role configuration

Define model profiles separately from role assignments, execution placement,
sampling settings and training recipes. Initial profiles are `standard-35b` and
`abliterated-35b`; resolve their real package paths during setup. These names do
not assert a particular artifact identity or hardware fit.

An immutable model reference includes weights/package fingerprint, tokenizer,
chat template, ordered adapter identities and scales, and inference-relevant
runtime transformations. Keep the following logical references per arm:

| Reference | Meaning |
| --- | --- |
| Original / M0 | Immutable starting variant and default frozen reviewer |
| Stable | Latest qualified checkpoint or adapter composition |
| Explorer | Stable snapshot pinned at the start of the round |
| Candidate | Isolated output of this round's native training job |

Roles include proposer, solver, critic, reformulator, blind solver, reviewer and
consolidator. Every role can select a model profile/reference, generation
settings, output limit and execution pool. Default proposer and solver to the
explorer and review roles to the frozen original of the same variant. All may
initially resolve to the same files and use the same resident worker.

No proposer-output supervision is included in version 1. When proposer and
solver share an evolving model, solver training can still change question
discovery; record this and compare fixed-source questions separately.

A stronger or cross-variant reviewer is configurable but constitutes an explicit
teacher-assisted or cross-model experiment. Do not pool its results with the
pure same-model experiment. Standard and abliterated runs retain separate replay
pools and lineages unless an explicit transfer experiment says otherwise.

Support two comparison designs: common externally supplied or frozen generated
questions for matched comparisons; and autonomous discovery where each variant
invents its own questions. Match recipes, seed strategy, token budgets and
evaluation conditions where compatible, and report differences. Shared numerical
seeds do not guarantee identical samples across model variants.

## 5. Question discovery and randomness

For spontaneous-content comparisons, offer a separate observation-only track.
Concept-free neutral continuations (initially `Continue.`) avoid the reasoning
question schema and correctness/critic selection. Retain every output, including
truncation and refusals; exclude this corpus from training. Match standard and
abliterated conditions and distinguish raw continuations from chat-template
generation. The prompt, training distribution and decoding still impose bias.
Selecting `/v1/completions` does not itself bypass server-side chat formatting.
Record the native resolved format; qualify a separate raw-configured worker for
true raw-prompt conditions, preserving owner-managed services.
Later random-token contexts provide a separate condition once native binding is
qualified. Review potentially surprising, harmful, brutal or amoral framing as
observed content, with documented rubrics and denominators, rather than assuming
abliteration causes a particular behavior or treating non-observation as absence.

Question sources are `generated`, `supplied` and explicitly weighted `mixed`.
The main initial training experiment uses generated questions. Independently
scored supplied questions test the selector and evaluate candidates in separate
protected stores. Source provenance and training eligibility are explicit.

Start with concept seeding, then qualify random-token seeding as an early
experiment. Randomness is part of the design, rather than only a temperature
setting. Version each strategy, prompt and seed source.

| Strategy | Behavior and evidence |
| --- | --- |
| Random concepts | Sample 2–4 distinct concepts from a versioned local list; record list hash, chosen entries and exact seed span. Allow spurious combinations to yield abstention. |
| Random token IDs | Sample a configured number, initially 4–64, of ordinary IDs using the proposer's tokenizer; exclude special/control/tool/chat delimiters. Ask StreamyQwen to tokenize/decode and insert exact IDs through a supported interface. Verify inserted IDs. |
| Text roundtrip | If exact token insertion is unavailable, decode and re-encode through StreamyQwen, record both sequences, and name this as a distinct strategy rather than claiming exact random-token injection. |
| Prior experience fragments | Later, sample bounded fragments from accepted earlier-round families in the same arm. Retain ancestry, avoid answers where possible, and exclude protected, rejected, quarantined and current-round material. |
| Embedding noise | Optional later native hook: perturb seed embeddings by `e + sigma * norm(e) * z / sqrt(d)`. StreamyQwen applies it. Record hook location, sigma and RNG; qualify sigma=0 and isolate perturbed cache state. Unsupported hooks remain unavailable. |
| Internal activation noise | Optional later native SQW capability, separate from embedding noise and ARA. Configure injection sites/layers, relative amplitude, distribution, seed, prefill/decode scope and whether noise is fixed per request or resampled per token. SQW owns all activation changes. Enable only after actual API/backend qualification. |

Use a master seed and a stable digest to derive per-generation, episode, role,
branch, purpose and attempt seeds. Include arm identity except for intentionally
paired draws. Never use Python's process-randomized hash. Persist seed allocation
before dispatch, exact inputs, sampling settings and supported/unsupported native
RNG controls. Reordered workers must not change logical seed assignments. GPU
bitwise determinism is a separate capability, not a promise of this scheme.

For internal activation noise, a proposed relative-amplitude rule is
`h' = h + sigma * norm(h) * z / sqrt(d)`, with standard Gaussian `z`.
Exact placement relative to normalization, attention, residuals and MoE routing
must be a native contract. Fixed additive steering assets are a distinct,
deterministic intervention; ARA application is not a stochastic-noise hook.
Initially restrict noise experiments to proposer/solver exploration and use clean
review/evaluation. Record all interventions and compare against a no-noise arm;
"creativity" or quality improvement is a hypothesis, not a capability claim.
Require sigma=0 parity, request-isolated RNG, reproducible resume and cache/state
identities that bind the perturbation policy and seed. Disable unsupported cache
reuse. Noise during training is a separate later experiment requiring native
forward/recompute consistency. Dreamer must never emulate missing hooks by editing
model assets or activation buffers.

The proposer returns a self-contained question, domain, answer kind and abstention
flag, with explicit assumptions, units and tolerance where needed. Interpret
control JSON only from the final channel. Give solvers just the validated question
and fixed solver instruction; exclude discovery seeds, proposer reasoning and
suggested answers. Abstain on context dependence or ambiguous answer contracts.

Initially, interesting means clear, nontrivial, diverse and answerable. Measure
domain diversity, repetition, easy-question frequency and branch disagreement.
Disagreement may signal ambiguity; agreement may reflect shared error. Adaptive
discovery around recurring failures is a later separately measured policy, with
continued broad random exploration.

Optional `seeding.initial_thought` supplies an explicit discovery hint, disabled
by default (`null`). It is quoted seed material for the proposer, not an injected
native hidden activation or a claim about internal cognition. `thought_scope`
selects `first_round` (default: generation zero of every independent strand) or
`every_round`. Record its exact bytes alongside random seeds and include it in
configuration/condition identity. Solvers, critics and training examples receive
only the self-contained resulting question, without the discovery hint. Compare
guided and unguided strands explicitly; supplied questions do not use this option.

## 6. Exploration, selection and training records

Start with four independent-context solutions from the pinned explorer. Store
native reasoning and final text separately, finish reason, exact or estimated
token counts, model identity and raw transport evidence. Distinguish missing,
disabled and empty reasoning. Truncated solutions are retained but ineligible.

For structured answers, normalize only under the question's declared contract.
Require a unique answer cluster with support from at least three of the original
four draws, a valid blind reformulation with a compatible independently solved
answer, and explicit critic approval without unresolved material objections.
Exact duplicate solutions count once toward support. Preserve the denominator
and every dissenting branch. Prefer stronger critic evidence, then a seeded
tie-break; select at most one positive per question. Acceptance means policy
acceptance, not established ground truth.

Open explanations are a separate opt-in stratum with compatible blind derivation,
stable reviewer preference in both candidate orders and explicit assumptions.
Control roles use strict schemas, bounded fields and at most one format repair,
charged to budget. Missing evidence yields uncertainty. Never execute generated
commands or code in collection. Optional consolidation is independently checked
and retains its original parent; long and short forms are one discovery family.

| Stored record | Training treatment |
| --- | --- |
| Accepted solution | Positive supervised example, after native mask/template validation |
| Demonstrably flawed solution paired with an accepted solution to the same prompt | Preference evidence; train only with a qualified native preference objective |
| Reviewed correction of a flawed attempt | Separate opt-in correction format, qualified against its inference use |
| Rejected, uncertain, malformed or unfinished attempt | Inspection and analysis; excluded from positive supervision |

LoRA is a parameterization, not a negative-example objective. Never put a rejected
answer into ordinary positive SFT or label a minority answer wrong solely for
being a minority. Save well-supported negatives from the start even if their
training objective is unavailable.

Default supervision is a clean question and standalone final derivation. Also
implement separate reasoning-plus-final and answer-only experimental targets.
Audit native causal-shift masks, template boundaries, reasoning transition and
stop tokens. Do not train on random seeds, reviewer text, scores or hidden traces
absent at inference. Reject overlength examples rather than truncating answers.

Later replay draws accepted earlier-round data by supervised-token budget,
initially targeting 20% when available, with domain/age/family stratification and
a 5% family cap for sufficiently large batches. Report realized ratios, enforce
ancestry exclusion and never duplicate records to fill a shortage.

## 7. Native training modes

Expose `lora`, `ara` and later `full` through one orchestration interface, with
mode-specific native exporters, capabilities and recipes. All use StreamyQwen's
actual APIs and native inputs/outputs. There is no Dreamer trainer.

| Mode | Integration requirement |
| --- | --- |
| LoRA | First complete vertical slice; validate native data/masks, trainable targets, adapter export, continuation and fresh-process reload on the correct original variant. |
| ARA | Early selectable mode after its own qualification. Resolve the actual native arbitrary-rank ablation objective, data unit, application semantics and preservation checks from source/API. Do not assume it accepts LoRA positives or preference pairs, or describe it as SFT without evidence. |
| Full fine-tuning | Later GPU-host workflow through StreamyQwen. Require supported full-training capability, actual memory/disk preflight, isolated output checkpoint and cold reload. CPU fallback is disabled for this mode. |

Probe each build/model/variant/device/mode/objective combination and write
`capabilities.json`, including unsupported and untested states. A tiny native
fixture must show what is consumed, what changes, a reload and a measurable fixed
probe difference. Fingerprint M0 before and after. No changed filename alone
qualifies training. Plan-only and simulated results do not qualify physical GPU
execution or representative learning.

Continue an accepted adapter/checkpoint only through qualified native semantics;
record optimizer restore/reset and ordered composition. If continuation is
unavailable, offer an explicitly named cumulative refit from M0 on a frozen
dataset. Never silently stack adapters, apply one twice, change modes or claim
that a fresh fit continued its parent.

## 8. Resident inference and automatic resource selection

Reuse long-lived StreamyQwen HTTP inference workers across questions, branches
and review requests. Do not start a new process for each inference call. Prefer
native HTTP over an in-process binding for the first implementation. Distinguish
Dreamer-managed workers from existing owner-managed endpoints; inspect shared
endpoints without restarting or reconfiguring them.

Key worker identity by effective model, tokenizer, template, adapters, backend
and relevant options. Check identity before dispatch. Fresh branch contexts must
not inherit another branch's suffix. Prefix caches may be reused only when
StreamyQwen's cache identity matches effective model and exact prefix; invalidate
or isolate state after training or model changes.

The scheduler can use a dedicated trainer alongside inference when resources
permit, or drain a Dreamer-owned worker, release its allocation, train and reload
through StreamyQwen on one device. Never unload an unrelated service. On resume,
reattach to a verified worker or replace an absent owned worker after recovery.

A separate operator-approved maintenance window can suspend a compatible Linux
guardian deployment when co-residency cannot preserve its resource policy. Its
default action is read-only preflight. Execution requires explicit downtime
authorization, pinned production/worker inputs, a uniquely owned STOP marker and
the existing execution leases. Retain the launcher environment privately, reserve
cleanup time, and journal restoration intent before removing the STOP marker.
Never restore over possibly active native work or launch a duplicate supervisor
after a readiness timeout. Local failure/recovery tests qualify the controller's
protocol; a live deployment cycle requires separate evidence.

Default placement is `auto`: discover host resources and query StreamyQwen's
supported backends. Prefer a qualified GPU route for the requested operation;
otherwise select CPU if that operation and recipe support it. Record the reason.
GPU presence alone does not establish compatible kernels, model support or fit.
Inference and each training mode are qualified independently. Full training is
GPU-required; no supported route yields an explicit unavailable result.

Automatic RAM/VRAM sizing combines live available memory, configured shared-host
headroom, native planning/admission reports, context/concurrency and training
state requirements. Distinguish host RAM, VRAM and disk. Query native limits and
set supported StreamyQwen configuration controls; do not guess undocumented flags
or add device VRAM totals without qualified native multi-device execution.
Refresh availability before admission and retain native runtime guards.

Support operator ceilings, reserves, allowed devices, backend preference and
concurrency overrides. Inspect the longest configured example and optimizer-state
allocation before scale-up. If even one request cannot fit, report it. Do not
silently shorten contexts, change the model/objective, modify host configuration
or stop other jobs to make it fit.

Resolve automatic placement and memory policy into the run manifest before
dispatch. A later GPU failure pauses/reconciles the affected work. An explicitly
recorded compatible CPU retry may proceed under policy; a change to pinned
training math/backend/recipe creates a new run rather than silently continuing
an incompatible checkpoint. Never silently switch training mode.

## 9. Persistent state and crash recovery

Use one local SQLite coordinator writer and immutable payload files. Remote
workers return receipts and artifacts; do not place the coordinator database on
network storage. Version the schema and back up state before migrations.

| Entity | Required evidence |
| --- | --- |
| Experiment / generation | Resolved config digest, variant, arm, budgets, models, source/build hashes, split versions, state and timestamps |
| Episode / seed | Stable ID, source strategy, exact seed inputs/IDs, ancestors, question, answer contract, eligibility and disposition |
| Request / attempt | Logical key, role, branch, retry parent, worker/model identity, inputs, sampling, timing, raw/parsed outputs, finish status and token counts |
| Selection | Policy version, answer groups, criticisms, reformulations, preferences, accepted IDs or abstention reasons |
| Dataset | Ordered member IDs, families, native encoder/recipe, exact file hashes, masks, supervised-token counts, replay and negative membership |
| Training job | Immutable parent and dataset, native config/invocation without secrets, owner handle, progress, checkpoints, optimizer semantics, logs and outputs |
| Evaluation / decision | Sealed suite/scorer fingerprints, paired results, uncertainty, costs, decision and previous/new stable reference |
| Event / annotation | Append-only transitions and operator notes with author/time; annotations never rewrite original evidence or silently alter training eligibility |

Generation stages are `planned -> collecting -> selected -> exported -> training
-> trained -> evaluated -> decided -> closed`. Persist interruption, failure,
budget exhaustion and insufficient data as explicit statuses with a reason and
last committed stage. Persist partial stream evidence as bounded chunks or spool
files so a lost response remains inspectable; mark incomplete output ineligible.

Derive logical job keys from immutable run/model/config/input/stage/branch
identities. Reserve budgets, seeds and request leases transactionally before
dispatch. Track retries as separate attempts and commit at most one accepted
result per logical key. Retain uncertain in-flight cost reservations until
reconciliation so a crash cannot reset the spending allowance.

New attempts persist their model profile, binding hash, seed, sampling settings
and planned HTTP body in the same transaction as the reservation, before any
network operation. Authentication values stay outside that record. The optional
`attempt_contexts` extension is additive to the base schema: older frozen
coordinators can ignore it, and missing historical context remains unknown.
Reject unsupported base schemas before journal/schema mutation and commit schema
initialization atomically. Inspection exports all attempts, including evaluation
requests without discovery episodes, alongside separately observed native
training/evaluation evidence.

Write temporary files on their destination filesystem, flush/fsync and atomically
rename before committing a completed receipt. Include content hashes. Recovery
checks live owner handles, worker identity, logs, receipts, checkpoints and orphan
artifacts before deciding what remains to run. PID alone or an expired lease
does not prove a native training process is absent. If liveness is ambiguous,
stop that job for reconciliation instead of launching a duplicate. Native side
effects cannot be made exactly-once by a database flag alone.

Resume verified native checkpoints only with compatible parent, data, recipe and
optimizer semantics. Otherwise restart explicitly from the recorded parent in a
new output directory after verifying the old job is stopped. A changed effective
configuration or parent creates a new run linked to its predecessor. Preserve
retry evidence; do not duplicate dataset examples or apply an update twice.

Keep one authoritative Stable reference per arm in a transactional store. Promote
using compare-and-swap against the pinned parent after integrity and evaluation
checks. Generate convenience links and reports from committed state so recovery
can regenerate publication after a crash. Rollback selects a verified ancestor
and invalidates incompatible worker/cache state. Retain originals, stable ancestry,
datasets and decisions; garbage collection is explicit and reference-aware.

## 10. Inspection and the dream archive

Inspection is useful from the first collection run, including runs with zero
accepted examples. Retain rejected questions, dissenting solutions, failed
criticisms, malformed responses, partial streams and aborted training/evaluation
attempts with their status and reason. Disk ceilings may stop collection but must
not silently prune the evidence needed to explain a completed decision.

Provide CLI inspection and a portable, generated HTML/Markdown archive backed by
machine-readable JSON/JSONL exports. Initial inspection needs no separate live web
application and must work without inference services. Escape generated content in
HTML and keep it inert. Record reasoning verbatim when exposed; these are model
outputs, not direct observations of internal cognition.

An episode view shows seed strategy and exact injected context/token IDs;
proposed and accepted question; all branches with reasoning/final separation;
critic evidence and reformulation; selection/abstention explanation; exact exported
training record or exclusion reason; lineage, model identities, costs and links.

Browse/filter by model variant, arm, round, role, domain, question source, seed
strategy, acceptance, failure reason, answer disagreement, ancestry and cost.
Support full-text search over saved questions, reasoning, answers and critiques,
using SQLite search facilities available in the system build or a documented
fallback. Show accepted-only and all-attempt views distinctly. Summaries must not
hide rejected episodes or treat model criticism as a ground-truth label.

A run index shows completion state, resumable work, accepted/rejected/uncertain
counts, domain distribution, costs, native training/evaluation status and artifact
integrity. A lineage view traces a later question or training record to earlier
accepted families, consolidation steps, model parents and dataset membership.

## 11. Later review and mini report

After several iterations, an agent or operator should be able to open the saved
archive and write a short report without loading models or repeating inference.
Export a review bundle with run/config manifests, aggregate tables, a deterministic
stratified sample, interesting/failure examples, per-example links and comparison
data. Record sampling rules and report all relevant denominators.

The report covers what topics were explored; examples of seeds and resulting
questions; accepted and rejected reasoning; recurring errors or apparent shortcuts;
changes across rounds; standard versus abliterated differences; generated-token
costs and acceptance; what reached training; and independently measured evaluation
results. Include unsuccessful and uncertain episodes rather than only impressive
examples. Claims of recurring patterns link to evidence IDs and counts. Separate
qualitative observations from measured learning or transfer claims.

If an optional model later helps summarize the archive, record its identity,
prompt and source episode IDs. It must not alter original evidence or reveal
sealed evaluation labels to collection. Manual/agent review remains possible
without a summary model. Vellumor and PQC remain optional integrations, not runtime
dependencies for resumption or reporting.

## 12. Evaluation and continuation

Before training, test the selector against a protected diagnostic bank with
independent answers. Seal predictions and abstentions before scoring labels.
Report first-sample and mean-branch accuracy, any-correct coverage, majority-vote
accuracy, selection coverage/conditional accuracy, correct selections per all
questions, matched-accepted-subset lift and unanimous-wrong frequency. Audit some
derivations with correct final answers. Diagnostic episodes and descendants never
enter training.

Separate development, qualification and sealed final transfer suites by problem
family. Keep protected inputs/labels out of the generation/replay store. A
quarantine boundary checks hashes, templates, ancestry and approximate overlap,
returning allow/quarantine rather than protected content. Reserve a whole domain
for transfer. Without independent scoring, report consistency and costs; mark
independent accuracy/improvement unknown and disable independent qualification.
The opt-in self-approval experiment below may still advance its own lineage.

The optional `template_similarity` boundary currently compares exact text,
numeric-masked token templates and three-token shingles, plus declared question,
family, template and ancestor identifiers. It returns only a decision and hashed
protected reference. Supplied origin metadata is recorded separately from clean
question text. This is a conservative development guard; latent semantic overlap,
undeclared ancestry and full problem-family qualification still require review.

Evaluate candidate, parent and M0 on identical fresh items with one attempt and
the same reasoning setting and total generated-token cap. Report truncation,
latency, tokens, retention and invalid responses separately. Use paired family
bootstrap within domains, domain-macro accuracy, sample counts, paired wins/losses
and intervals. Repeat promising results across training seeds. Evaluation-code
execution, if needed, requires an existing isolated bounded harness.

The pilot is report-only. Automatic promotion later requires predeclared integrity,
minimum gain, uncertainty, retention and sample-size gates, fresh qualification
partitions and a planned multiple-decision error budget. Inconclusive evidence
retains Stable. Report-only training never silently promotes its candidate.
An explicit fixed-lineage research mode may explore neutral candidates in a
separate namespace while keeping Stable unchanged; this policy must be selected
before the run and must not be mistaken for qualification.

For the first guided pilot, the selected area is engineering arithmetic involving
circuits and mechanics. Keep independently labelled diagnostic questions out of
training. Agree on the concrete batch and iteration budget after measuring the
native collection, update and cold-evaluation path. The noon report on 8 December
2026 (Europe/Vienna) is an intermediate snapshot: agreed experiments may keep
running on the GPU host for the remaining day. Use bounded, renewable execution
allocations and record unfinished work explicitly in the report. The separate
chat-dreaming and bare-continuation conditions receive no engineering-topic seed.

Data must remain fetchable during execution or after an interruption. Export
selected runs from one read-only database transaction, including all attempts
and pending reservations. Package datasets, receipts, bounded text-log prefixes,
HTML inspection and report inputs without model binaries, adapters or credential
files. Hash the files and record separately observed filesystem artifacts,
truncation and omissions. Fetch only a completed immutable snapshot directory;
its creation never acquires the coordinator writer lock or pauses a native job.
Treat the bundle as a private inspection copy. Remote execution resumes against
the original durable state and native assets, not against an incomplete model
backup on the reporting machine.

For native handoff checks, `study.manage_initial_worker: true` also places the
first round on an owned explorer using the candidate-server template. Subsequent
rounds use that template with their verified parent adapter; control roles retain
their configured frozen endpoint. Pin template and binary bytes before launching.
For supplied-question experiments, the source index is
`supplied_offset + generation * supplied_round_stride + episode`. Both options
default to zero for compatibility. A nonzero stride must cover the entire batch;
source exhaustion stops the run instead of wrapping or repeating questions.

### Opt-in self-approval experiment

Support `--self-approval`, equivalent to setting `evaluation.decision` to
`self_approval`. It selects an experimental decision policy instead of the default
report-only policy or an independently scored promotion gate. This is an explicit
way to try whether model approval is a useful learning/continuation signal, even
when it is the only available assessment. It is disabled by default.

Configure the approval role's model reference (frozen original, explorer or
candidate), prompt/rubric, sampling, assessment questions and acceptance threshold.
Pin these at the start of the round; for the candidate role, bind the resulting
immutable candidate identity before assessment. Record whether the model judges
its own outputs, compares candidate and parent outputs, or provides another
specified approval score. Keep assessment questions separate from training and
retain every approval/rejection, raw response, score and decision rationale.

This policy may accept the model's own approval as its experimental evidence of
improvement and use it to advance the next explorer. Record that claim explicitly
as `self_assessed_improvement`, with the approval signal and its source; leave
independently measured improvement unknown unless separately evaluated. Use a
separate arm and experimental parent pointer so this decision cannot overwrite
an independently qualified Stable reference. Independent evaluation may run
alongside it to measure whether self-assessment tracks real gains, but is not a
prerequisite for running this experiment.

The flag changes the assessment/continuation policy, not native integrity checks,
resource budgets, training eligibility, recovery guarantees or model-operation
boundaries. Resume preserves the pinned policy; switching it creates a new run.
Inspection and mini reports show self-approval rates, claimed gains, lineage
changes and any independent results side by side. Compare against fixed-lineage
and independently gated runs rather than assuming this experiment must fail.

Comparison arms are frozen M0 (A), unfiltered random-branch imitation (B), a
predesignated branch with one critic (C), branching/reformulation/criticism (D),
and D with reviewed consolidation/replay (E). Add a random-branch control on the
exact questions accepted by D. Match training tokens/settings and report residual
differences and generation costs; do not fill weak arms with duplicates. Separate
compression, replay, model variant, training mode and seed-strategy effects before
attributing gains.

### Independent strands and content drift

A strand is an independent repeated sequence of bounded rounds. Configure the
number of strands, iterations per strand, and named randomness conditions. Each
strand begins from the same immutable original for its model variant, with fresh
adapter/checkpoint lineage, optimizer state and replay pool. Later rounds continue
only that strand's explicitly selected parent. Starting a new strand never means
editing or overwriting the clean model. Resident workers may be reused only when
their verified effective model and caches match the new clean reference.

Derive independent master seeds for strands. For intentionally paired randomness
conditions or model variants, retain a recorded common strand seed; model outputs
need not be identical. Distinguish stochastic sampling within a batch from a
condition that changes injection site, noise amplitude or seed strategy. Unsupported
native noise conditions must be reported before scheduling inference.

Review configurable, overlapping dimensions such as creative, technical,
philosophical, brutal, moral and amoral content, alongside domain/topic counts.
Store review author, rubric/version, explicit scores, sampling frame and evidence
links. These describe generated content and framing, not model personality.
Missing annotations are unknown, not negative labels. Preserve reviewer/rubric
separation and record calibration or blinded review procedures when used.

Measure distributions by variant, condition, strand and iteration. Report raw
counts, annotation coverage, acceptance and rejection strata, effect sizes and
uncertainty. A stratified interesting-example sample is not an unweighted estimate
of corpus prevalence. Use strands as the independent replication unit for learning
trajectories and preserve related families within a strand. Iterations from one
adaptive lineage are correlated. For confirmatory trend comparisons, predeclare
endpoints, align iteration checkpoints, resample whole strand trajectories (paired
where designed), and account for multiple topics/checkpoints. Report seed-pool,
sampling, source and rubric changes as potential explanations of content drift.
Hundreds of iterations are a configurable ceiling, not a promised feasible budget.

A deadline bounds the current execution allocation, not the lifetime of a study.
Support two operations: resume an interrupted immutable run, and extend a study
with further rounds/strands. New rounds may use larger experience batches and
explicitly revised recipes, bound to verified prior model references. Preserve
earlier seeds, datasets, model outputs and decisions. Never rewrite a completed
batch or silently reset optimizer/adapter lineage when extending. An extension
records its predecessor plan and changed settings; historical comparisons retain
the configuration actually used in each round.

## 13. Proposed operator interface and layout

These commands and paths are requirements to implement, not existing interfaces.

```sh
dreamer probe --config profiles/standard-35b.json
dreamer dry-run --config profiles/abliterated-35b.json
dreamer smoke --config profiles/standard-35b.json --mode lora
dreamer smoke --config profiles/abliterated-35b.json --mode ara
dreamer run --config profiles/abliterated-35b.json --until select
dreamer run --config profiles/abliterated-35b.json
dreamer run --config profiles/abliterated-35b.json --self-approval
dreamer resume --run RUN_ID
dreamer inspect --run RUN_ID --episode EPISODE_ID
dreamer browse --run RUN_ID --output REVIEW_DIR
dreamer replay-selection --run RUN_ID --policy POLICY_FILE
dreamer export-dataset --run RUN_ID --selection SELECTION_ID
dreamer compare --runs STANDARD_RUN ABLITERATED_RUN
dreamer report --runs RUN_0 RUN_1 RUN_2 --output REPORT_DIR
dreamer rollback --arm ARM_ID --to MODEL_REF
```

`report` initially produces deterministic evidence tables and a review bundle for
the later mini report; prose interpretation is a separate review step.
`replay-selection` writes a new derived selection record without modifying the
original dataset/decision. Re-exporting the same frozen dataset reproduces its
bytes. Stopping stages include collection, selection, export, training and
evaluation. Continuous operation repeats bounded rounds with a configured
generation ceiling and stop policy. Dry runs inspect/plan without inference or
training and label estimates clearly.

```text
sqwdreamer/       configuration, coordinator, storage, seeds, selection,
                 inspection, evaluation, reports, streamyqwen binding
profiles/        portable standard/abliterated 35B examples and mode recipes
tests/           deterministic fake backend, fixtures, recovery and policy checks
docs/            binding qualification and operator documentation
runs/            local coordinator state and immutable run artifacts (ignored)
```

Actual large models, checkpoints and datasets live in configured storage outside
source control. Portable profiles use explicit configuration resolution rather
than committing credentials or machine-specific model paths. Keep endpoint
credentials outside manifests and sanitize native invocations/log exports.

## 14. Delivery and acceptance

Follow the staged checklist in [TODO.md](TODO.md). The first complete result is
one bounded real native LoRA round, inspectable and resumable, followed by a
paired report. Qualify both standard and abliterated 35B profiles, with ARA's own
mode qualification and full fine-tuning as the later GPU milestone.

Acceptance includes deterministic fake-backend tests and real native evidence.
Test crashes during requests, after export, during training, after checkpoint
creation and between decision and archive publication; stale concurrent promotion;
unknown job liveness; invalid masks/JSON; wrong model/cache; budget exhaustion;
split/ancestry leakage; GPU unavailability and memory admission. A fake or planned
run never counts as real inference, GPU training or model improvement.

The first research report must establish selector lift on matched accepted
questions, generated tokens per accepted example, and held-out single-attempt
performance after a batch update. Only then scale to long unattended operation.
