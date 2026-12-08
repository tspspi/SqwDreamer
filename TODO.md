# SqwDreamer TODO

Updated: 8 December 2026.

Legend: `[ ]` open, `[x]` done, `[-]` discarded. A design decision marked done
does not mean its implementation or native qualification is complete.

Design: [DESIGN_DOCUMENT.md](DESIGN_DOCUMENT.md).
Local research brief: [docs/idea.md](docs/idea.md), currently ignored by Git.

## Current readiness and first-run gates

Status reconciled against the implementation on 8 December 2026: 103 local tests
pass. Checkboxes below describe their complete requirement; an open compound
item may already have substantial implementation. Local tests and simulated
runs do not establish native model quality or hardware capacity.

- [x] Implement and test observation-study scheduling, independent strands, resume and extension with larger future batches/additional iterations, without repeating completed slots.
- [x] Add configurable larger ensembles and an explicit v3 vote-share/distinct-text policy; test a 30-candidate interrupted batch resuming without repeating saved answers and correct diagnostic denominators beyond four candidates.
- [x] Add a persistent sampling-only supervisor with bounded allocation, recorded process identity, progress heartbeat and periodic data-only snapshots; exercise its subprocess/final-snapshot path with a 30-candidate simulation. Native operation remains a separate qualification.
- [x] Implement and test explicit renewed time allocations while preserving historical run configuration and charged budgets.
- [x] Implement and test cumulative LoRA dataset refit with prior-batch hashes, deduplication and strand isolation; distinguish it from optimizer continuation.
- [x] Test read-only inspection/search while the coordinator holds its writer lock.
- [x] Persist immutable per-attempt dispatch intent (effective model, seed, sampling and HTTP body without authentication values) in the reservation transaction; include it in scoped snapshots and mark missing legacy context as unknown.
- [x] Bind cached clients and discovery receipts to the effective profile, preserving earlier bindings when an alias changes; test in-place changes and return to an earlier binding.
- [x] Show all evaluation/orphan requests and native training/evaluation/provenance evidence in HTML even when no discovery episodes exist; export full request/attempt JSONL and evidence JSON, and exercise this on the preserved partial ARA evaluation without inference.
- [x] Export scoped, checksummed inspection snapshots during an active writer transaction, retaining pending requests, datasets, text receipts/logs and HTML; exclude native model assets and credential files, and mark separately observed/truncated artifacts.
- [x] Fetch a whole allocated study or selected runs over existing SSH access; preserve scoped study metadata and verify the downloaded file set/checksums before publishing locally. Exercise this against a live remote writer without changing its coordinator source.
- [x] Retain bounded HTTP error/malformed-response bytes and invalid native protocol objects as private failed-attempt evidence, with conservative token charges and a failure spool distinct from successful response recovery; expose full saved request/response evidence in inert HTML.
- [x] Add an opt-in protected-question boundary for numeric templates, close lexical overlap and declared family/template/ancestry identifiers; keep protected text/answers out of the model-facing request and give this policy a distinct study identity. Semantic independence and undeclared ancestry remain unqualified.
- [x] Archive the pinned coordinator source for new runs and verify it before run-level resume/diagnosis/export/replay after a checkout update; refuse changed snapshots.
- [x] Preserve the original working directory during saved-source recovery and test that both coordinator and Python job workers avoid importing a different checkout; support native `path_base: "cwd"` within the isolated artifact root.
- [x] Resume a recognized unfinished study under its verified saved coordinator before acquiring the writer lock; test that completed inference is not repeated. This preserves the original coordinator rather than migrating its semantics.
- [x] Mechanically exercise real abliterated-model chat collection, topic-free random-token chat and separately verified raw continuation; archive all outcomes.
- [x] Mechanically exercise an isolated native abliterated LoRA update, changed loss and cold adapter reload; this is not evidence of held-out improvement.
- [x] Mechanically exercise sequential owned parent/candidate evaluation and cleanup; retain resource-guard failures separately.
- [x] Requalify the corrected training/chat serialization and native causal-mask/EOS audit on the actual native loader for both variants (one authored fixture each; not an audit of every generated row).
- [x] Reject unchanged reformulations and require a separate fresh-context equivalence review before blind solving; record selector policy v2 and all review evidence.
- [x] Give copied reformulations one explicitly bounded wording-repair attempt and skip solution-critic calls after failed blind checks; retain the rejected attempt and its reason.
- [x] Verify a real replay passes distinct reformulation, equivalence review and blind solving; retain the subsequent native path failure separately.
- [x] Create the owned output parent required by SQW's native path contract, and reject output aliases or run storage overlapping immutable packages.
- [x] Execute a selected real answer-only batch through native validation, mask audit, planning, one optimizer step and adapter export with the corrected output-parent contract.
- [x] Run a bounded real independent selector diagnostic on the abliterated endpoint with label-separated authored questions, sealed predictions and full failure evidence; this small check does not qualify selector accuracy.
- [x] Complete a separate six-question circuits/mechanics diagnostic: all 24 branches and all six accepted answers match the sealed independent key; retain its limited size and lack of wrong-answer discrimination as explicit limits.
- [ ] Resolve the observed unchanged-reformulation rejection and qualify accepted selections on a broader independent diagnostic before scaling useful-topic learning.
- [x] Compare one observed arithmetic failure with matching question, seed and settings across resident GPU and isolated CPU; preserve both replies and the failed collection. This does not qualify either path's reasoning accuracy or attribute a root cause.
- [ ] Qualify the complete collected-batch -> native update -> cold evaluation -> recorded decision path using the current implementation.
- [x] Add source-linked, report-only reevaluation of a verified native update without retraining or copying weights; test repeat calls, source/policy hash checks, separate budgets and preservation of failed source evaluations.
- [x] Extend source-linked reevaluation to completed native ARA projections, requiring the completed fit, native logs, projection hash and correct adaptation mode; never treat an unfinished ARA checkpoint as a candidate.
- [x] Qualify the preserved candidate through a new source-linked native cold original/parent/candidate evaluation and report-only decision after the strict pageout stop; the one-question mechanical check is not evidence of reasoning improvement.
- [x] Bind native Python job workers to the coordinator package explicitly when embedded outside the checkout; retain worker bootstrap logs and missing-receipt exit metadata without assuming native completion.
- [ ] Exercise learning-strand handoff and recovery across at least two small cumulative-refit rounds; observation-strand scheduling already has local tests.
- [ ] Qualify native learning in an exclusive execution window or another proven arrangement that preserves production: co-resident checks encountered host-wide swap guards and the production supervisor's stricter process-swap restart policy. Prepared exclusive profiles require agreement before deliberate service downtime.
- [x] Implement and locally test a Linux guardian-window controller with read-only preflight, explicit downtime flag, pinned deployment/worker inputs, saved launcher environment, execution locks, bounded phases, owned-worker cleanup and recoverable restoration; live suspension/restoration remains unqualified.
- [x] Return success for an explicitly requested study stage stop, retain its resumable status and clear the stop marker before the next allocation; test that genuine subsequent interruptions still return failure without repeating saved inference.
- [x] Add an optional owned worker for first-round exploration, pin the native binary/template, and retain frozen control-role assignments; later rounds can use the same worker template with their parent adapter.
- [x] Add explicit supplied-question offsets and round strides with recorded source indices and nonoverlapping round slices; preserve existing study identities when these options are unused.
- [ ] Run a representative collection/training pilot to measure usable batch size, memory, throughput and evaluation reserve before committing to a deadline schedule.
- [ ] Jointly select the initial topic/condition and bounded run plan before launching the real experiments.

Frozen-model observation can start before these learning-specific gates pass,
after agreeing its condition and budget. ARA qualification, automatic promotion,
self-approved advancement, activation noise and later full fine-tuning are not
prerequisites for a first explicitly report-only LoRA experiment. They remain
open project work rather than silently implied capabilities.

The requested intermediate report is at 12:00 Europe/Vienna on 8 December
2026. This is a reporting checkpoint, not a shutdown deadline: the agreed pilot
may continue on the GPU host through the remaining day. Execution allocations
remain bounded and renewable; completed slots and evidence survive resumption.
The selected guided-pilot area is engineering arithmetic (circuits/mechanics).
Concrete batch sizes, iteration counts and the measured launch plan still need
joint agreement. Topic-free chat and bare-continuation tracks remain separate.

## 0. Agreed direction

- [x] Formalize the approach and staged implementation in these two documents.
- [x] Choose Python orchestration with SQLite and existing system dependencies.
- [x] Keep all model operations inside StreamyQwen; Dreamer produces native configurations/inputs and records outputs through actual APIs.
- [x] Collect batches across many questions, train once per frozen batch, evaluate, then iterate.
- [x] Support standard 35B and abliterated 35B as separate first-class profiles and lineages.
- [x] Make model assignments, sampling, placement and recipes configurable per task.
- [x] Reuse resident StreamyQwen HTTP workers across inference requests.
- [x] Prefer supported GPU execution automatically, with supported CPU fallback and automatic memory sizing; require GPU for later full fine-tuning.
- [x] Make LoRA and ARA selectable through their actual native interfaces; plan full fine-tuning as a later mode.
- [x] Use generated training questions initially, with separate independent diagnostic/evaluation questions.
- [x] Include explicit concept/token randomness, exact provenance and stable seed allocation.
- [x] Treat resumability, all-attempt inspection and later dream mini reports as core deliverables.
- [x] Allow an explicit self-approval experimental flag and separately labelled lineage/claims, without requiring independent scoring to run it.
- [x] Distinguish useful guided self-improvement from "What our LLM friends are dreaming when left alone", with separate frozen observation and eventual learning conditions.
- [x] Define three initial experiment classes: guided learning, ordinary-chat dreaming (default) and bare continuation, with separate profiles and recorded class identity.
- [-] Implement a second inference runtime, custom tensor manipulation, trainer or optimizer inside Dreamer.
- [-] Start a new StreamyQwen process for every inference request.
- [-] Treat rejected answers as positive SFT examples or consensus as ground truth.
- [-] Present self-approval alone as independently measured reasoning improvement; the opt-in self-approval experiment remains supported.

## 1. Native binding and initial profiles

- [ ] Inspect the authoritative StreamyQwen checkout, applicable instructions, current changes, native APIs/help, loaders, trainers and tests; preserve unrelated work.
- [x] Write a source-cited native binding note with actual inference, LoRA and ARA contracts, and explicitly record the unqualified full-training binding: [native binding](docs/native-binding.md).
- [ ] Resolve actual standard-35B and abliterated-35B packages, tokenizer/templates, fingerprints and allowed storage/hosts.
- [ ] Add portable profiles for both variants with separately resolved local paths and no embedded credentials.
- [x] Implement strict configuration validation, explicit defaults and immutable resolved-config manifests.
- [x] Separate model definitions, role assignments, execution pools, objectives and native mode recipes.
- [ ] Probe reasoning/final separation, finish reasons, token accounting, sampling/RNG controls and effective model identity.
- [ ] Qualify streaming reassembly and preserve interrupted/malformed raw evidence if streaming is used.
- [ ] Produce capabilities.json per native build/model/device/mode/objective, distinguishing unsupported, untested, planned, simulated and measured results.
- [ ] Add native-derived minimal input/output fixtures; do not invent StreamyQwen flags or formats.

Acceptance: both profiles resolve to distinct immutable identities; probe results
show the actual available interfaces without claiming untested model/device fit.

## 2. Durable coordinator and resident workers

- [ ] Implement schema-versioned local SQLite state and immutable hashed payload storage, with one coordinator writer.
- [ ] Store experiments, generations, seeds, episodes, requests/attempts, decisions, datasets, jobs, evaluations and append-only events.
- [ ] Implement stable logical IDs, per-attempt provenance, transactional leases and budget reservation/reconciliation.
- [ ] Implement atomic artifact writes and startup reconciliation of receipts, live processes and orphan files.
- [ ] Reuse resident HTTP inference workers; distinguish Dreamer-owned workers from owner-managed endpoints.
- [ ] Verify worker/model identity and use fresh branch contexts with correctly isolated native caches.
- [ ] Probe host resources and native backend capabilities; implement recorded automatic GPU preference and supported CPU fallback.
- [ ] Size supported native RAM/VRAM/cache/context/concurrency controls from available resources and explicit reserves/ceilings.
- [ ] Add per-device leases, live admission checks and native preflight for the longest request and optimizer allocation.
- [ ] Coordinate drain/unload/train/reload through StreamyQwen when sharing one device; preserve unrelated services.
- [ ] Implement resume that verifies ownership/liveness and never duplicates a possibly active training job.
- [ ] Preserve uncertain in-flight budget reservations across crashes and expose reconciliation reasons.
- [ ] Add transactional Stable references, stale-parent rejection, verified rollback and derived report/link recovery.

Acceptance: interrupted collection resumes without duplicated committed results;
ambiguous training liveness halts dependent work rather than launching a duplicate.

## 3. Randomness and bounded collection

- [ ] Implement stable master/per-purpose/per-episode/per-role/per-branch/per-attempt seed derivation and persistence before dispatch.
- [x] Implement versioned random-concept lists and sampling, recording exact chosen terms and injected spans.
- [x] Qualify optional initial-thought discovery hints, disabled by default, with first-round/every-round scope, exact provenance and exclusion from solver/training inputs.
- [x] Implement random ordinary-token sampling through StreamyQwen tokenizer interfaces; exclude control/special/chat/tool tokens.
- [ ] Verify exact inserted IDs when supported; provide separately labelled text-roundtrip seeding with both ID sequences when needed.
- [ ] Implement generated/supplied/mixed question sources with explicit source provenance and eligibility.
- [ ] Add strict proposer/final-channel schemas, self-contained question validation, abstention and duplicate/quarantine handling.
- [ ] Collect four independent solver branches per question using pinned models and native reasoning/final channels.
- [ ] Persist rejected questions, all branches, failures, truncated streams and repairs with costs and reasons.
- [ ] Implement finite accepted-example, supervised-token, episode, attempt, generated-token, wall-time, disk and generation limits.
- [ ] Separate experience-batch thresholds from native inference batching/concurrency and trainer microbatch controls.
- [ ] Reserve evaluation resources and stop explicitly on insufficient data or budget.
- [ ] Demonstrate bounded real collection for standard and abliterated 35B without training.

Acceptance: inspect a complete episode from its exact random seed through every
branch, including failure evidence; worker order does not change allocated seeds.

## 4. Inspection and archive: available before training

- [ ] Add CLI run/episode inspection and filters by variant, round, domain, seed source, role, disposition, disagreement and cost.
- [x] Add full-text search of saved questions, reasoning, answers and critiques using available SQLite support or a documented fallback (bounded, escaped SQL LIKE search).
- [x] Generate an inert portable HTML/Markdown archive and machine-readable JSON/JSONL exports without live inference.
- [ ] Show seed payload/token IDs, all reasoning/final channels, review evidence, exclusions, training membership and artifact links.
- [ ] Add run indexes with denominators, unfinished work, costs, model identities and artifact-integrity status.
- [ ] Expose lineage links between seeds, earlier families, consolidation, datasets, model parents and decisions.
- [ ] Keep accepted-only and all-attempt browsing explicit; add separate auditable annotations without editing raw evidence.
- [ ] Add deterministic stratified review bundles, including unsuccessful and uncertain episodes, for later agent/operator review.

Acceptance: another session can browse what either model dreamed about from saved
files alone, including a run with no accepted questions.

## 5. Selection and independent diagnostics

- [ ] Implement deterministic replay of stored evidence, with versioned derived selections and no rewriting of original decisions.
- [ ] Implement exact answer normalization, unit/tolerance contracts, unique 3-of-4 support and duplicate handling.
- [ ] Implement fresh-context critics, checked blind reformulations and compatible blind answers; abstain on unresolved objections.
- [ ] Add separately enabled open-explanation selection with reversed reviewer order and stable preference requirements.
- [ ] Save supported preference evidence and reviewed corrections; keep unqualified/negative records out of positive SFT.
- [ ] Build a protected independent-answer selector diagnostic bank, sealing decisions before labels are read.
- [ ] Report first/mean/any-correct/majority results, coverage, conditional accuracy, matched-subset lift and unanimous errors.
- [ ] Audit correct-answer derivations and document selector failure modes before scaling collection.
- [ ] Enforce split, approximate-overlap, template and ancestry quarantine without exposing evaluation content to generation.

Acceptance: compare the selector to a random branch and majority vote on the same
accepted questions; self-consistency alone is never reported as accuracy.

## 6. First native batch update: LoRA

- [ ] Freeze deterministic ordered batch membership and exact dataset/config hashes, including supervised-token counts.
- [ ] Export and inspect native LoRA inputs using the actual loader; audit causal masks, template boundaries and stop tokens.
- [ ] Keep final-with-derivation, reasoning-plus-final and answer-only as distinct objectives.
- [ ] Reject overlength rows and unsupported objectives; never truncate away an answer or silently change the loss.
- [ ] Preflight actual standard and abliterated 35B recipes using available hardware and native resource controls.
- [ ] Run a bounded real native LoRA fixture for each variant; check changed parameters through supported native evidence, fixed probe change and cold reload.
- [ ] Verify immutable originals remain unchanged and adapters load only on the correct model variant.
- [ ] Implement native continuation with explicit optimizer restore/reset and adapter composition semantics.
- [x] Implement explicitly named cumulative refit when native continuation is unavailable; native multi-round execution qualification remains open above.
- [ ] Complete one real batch collection -> selection -> export -> native training -> cold reload -> paired evaluation -> recorded decision.
- [ ] Keep the pilot report-only; require explicit lineage policy for subsequent rounds without automatic qualification.

Acceptance: a real StreamyQwen-produced adapter and independent paired report,
with inspection, interruption recovery and rollback evidence.

## 7. ARA and later full fine-tuning

- [ ] Resolve actual native ARA objective, data units, application sites, preservation checks and continuation semantics.
- [x] Enumerate ARA-admitted tensor names/shapes through SQW metadata APIs and validate authored positive/negative native records for both variants; no capture/fitting/application qualification is implied.
- [x] Execute a bounded native abliterated ARA capture/one-step fit/checkpoint/export fixture and validate its projection through SQW; objective loss increased, so this is not a quality result.
- [x] Bind standalone single-module ARA completion and managed cold-start arguments, with finite-loss/export checks and native projection hashes; native behavioral and multi-round qualification remain open.
- [x] Cold-load the abliterated fixture projection through SQW's native ARA runtime and complete a bounded inference; reconcile the exited owned worker without sending another signal.
- [x] Add an explicit all-branch critic-review option for supported negative/preference collection, preserving positive eligibility rules and recording the setting in study identity.
- [ ] Implement ARA-specific export/configuration through StreamyQwen, with capability validation separate from LoRA.
- [ ] Qualify tiny ARA train/apply/reload probes for standard and abliterated 35B on supported resources.
- [ ] Expose mode selection without assuming identical objectives or dataset schemas across modes.
- [ ] Save preference pairs from initial collection; invoke preference training only when its native objective is supported and qualified.
- [ ] Later: bind actual native full fine-tuning, require an approved GPU host allocation and disable CPU fallback for this mode.
- [ ] Later: preflight full-training weights/gradients/optimizer/activations/scratch and disk using native representation/planners.
- [ ] Later: qualify isolated full-checkpoint write, optimizer continuation, cold reload and unchanged originals for supported variants.

Acceptance: selectable modes report actual supported combinations and native
receipts; an unavailable mode fails explicitly without substitution.

## 8. Iteration and comparative experiments

- [ ] Add development/qualification/sealed-transfer suites, independent scoring and family-level paired uncertainty reports.
- [ ] Implement explicit continuation policies, bounded rounds and predeclared automatic-promotion gates with retention/integrity checks.
- [ ] Allocate fresh qualification partitions and multiple-decision error budgets before automatic promotion.
- [ ] Add isolated fixed-lineage research mode for neutral candidates while preserving Stable.
- [x] Implement `--self-approval` / `evaluation.decision=self_approval` with configurable approval model/source, rubric, sampling, unlabelled assessment questions and threshold; local tests distinguish policy identity from bound candidate identity.
- [x] Implement separate self-approved experimental references with raw judgments, policy/assessment hashes, idempotent recovery and stale-parent checks; local protocol tests verify Stable remains unchanged.
- [ ] Qualify native self-approval assessment, rejection and approved multi-round handoff; local protocol tests do not establish native operation or prediction of real gains.
- [ ] Compare self-approval decisions with fixed-lineage/independently gated runs and optional independent scores; support inspection/reporting without labels.
- [ ] Compare standard versus abliterated 35B on matched questions/conditions and separately on autonomous discovery.
- [ ] Qualify a separate unfiltered concept-free observation track (neutral raw/chat continuation), retaining every response and excluding it from training; compare content, refusals and moral framing across variants.
- [ ] Add an explicitly distinct autonomous-learning condition to the unconstrained-dreaming family, retaining raw dreams separately from selected training experiences and comparing against frozen observation.
- [ ] Implement A–E arms and a random-branch control on exactly D's accepted questions with matched supervised-token budgets.
- [ ] Add reviewed consolidation and bounded earlier-round replay with ancestry, domain, age and family caps.
- [ ] Add prior-fragment seeding and optional native embedding-noise seeding, each as separate qualified experiments before mixing.
- [ ] Later, when SQW exposes it: bind native internal activation noise with layer/site, relative amplitude, distribution, seed, prefill/decode and fixed-per-request versus per-token controls; keep it distinct from ARA and fixed steering.
- [ ] Qualify zero-noise parity, request-isolated RNG/resume, perturbation-aware caches and supported CPU/GPU paths; compare noisy discovery/solving against clean controls without modifying models in Dreamer.
- [ ] Compare random concepts versus random tokens, training objectives and native modes one factor at a time.
- [ ] Repeat promising results across master seeds; separate within-run intervals from training-seed variation.
- [ ] Configure independent strand count, iterations per strand and randomness conditions; initialize each strand from clean M0 with separate optimizer, adapter and replay lineage.
- [ ] Plan paired conditions with common strand seeds and independent seeds across strands; prevent later-round work until its actual parent is bound.
- [ ] Extend studies beyond an execution deadline with additional iterations/strands and revised future batch sizes, preserving immutable historical runs and verified parent/optimizer lineage.
- [ ] Compare topic/content trajectories across strands and iterations using explicit review rubrics, coverage and strand-level uncertainty rather than treating iterations as independent trials.
- [ ] Explore adaptive question discovery around recurring failures while retaining broad stochastic exploration.

## 9. Recovery, correctness and resource acceptance

- [ ] Test malformed JSON/Unicode/streams, disabled or missing reasoning, literal delimiters, unsupported masks and negative leakage into SFT.
- [ ] Test rational equivalence, units, ties, duplicate branches, unanimous wrong answers, invalid paraphrases and reviewer order.
- [x] Test seed stability under reordered workers, deterministic evidence replay and byte-identical frozen dataset regeneration.
- [ ] Test split/ancestry exclusion, replay caps and model/binding changes invalidating cached artifacts.
- [ ] Inject crashes during requests, after export, during training, after checkpoint write and after decision before archive publication.
- [ ] Test unknown liveness, stale leases, budget reconciliation, idempotent committed results and stale concurrent promotion rejection.
- [x] Test self-approval default-off behavior, cached reproducible judgments, policy identity, experimental lineage isolation, stale parents, simulation exclusion and unknown independent improvement when unscored; native crash/qualification tests remain open.
- [ ] Test wrong variants/adapters/cache, failed reload, unavailable GPU, supported CPU fallback and GPU-required full-training refusal.
- [ ] Test memory/disk exhaustion without silent context/model/objective changes or interference with unrelated jobs.
- [ ] Run deterministic simulated positive/negative/inconclusive end-to-end cases, then real native cases labelled separately.

## 10. Review after several dream rounds

- [ ] Export a cross-round review bundle with manifests, aggregates, deterministic samples and stable evidence links.
- [ ] Prepare a short mini report of explored themes, representative questions, rejected branches, recurring errors and shifts across rounds.
- [ ] Compare standard and abliterated outputs without mixing their lineages or hiding different compute budgets.
- [ ] Link each qualitative observation to episode IDs/counts and distinguish it from independently measured improvement or transfer.
- [ ] Include self-approval scores, self-assessed improvement and experimental lineage changes alongside any independent results.
- [ ] Report acceptance, shared errors, generated tokens per accepted example, training costs and held-out single-attempt results.
- [ ] Document reproduction, saved-evidence inspection, dataset regeneration, each qualified mode, resume and rollback commands.
- [ ] Clearly state what ran, what was simulated, what remains unsupported and what findings would falsify the improvement hypothesis.

Acceptance: a later agent session can inspect and report on saved dreams without
rerunning inference, changing models or opening sealed evaluation data.
