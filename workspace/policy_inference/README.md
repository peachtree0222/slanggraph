# Policy inference by privilege ablation

This package is a policy inference engine for slangGraph tools. Given a tool,
its descriptor, and a few benign example calls, it produces a least-privilege
manifest in which every line carries the evidence for it, and then enforces the
Cedar-authorized grant while the tool runs.

The central idea is that **a tool using a resource is not evidence that it
needs the resource**. Tracing-based inference grants whatever a tool touched,
so logging, caching, and telemetry become permanent authority. This engine
intervenes instead: it replays each call with exactly one operation refused and
reads the manifest off what happens.

| When the operation is refused | Conclusion | Manifest |
| --- | --- | --- |
| the call fails, or an effect the caller asked for is lost | necessary | `need` |
| the call completes with a different result | optional | `want` |
| nothing observable changes | incidental | left out, refused at runtime |

That maps directly onto the framework's own semantics: a denied `need` line
denies the call before dispatch, a denied `want` line omits the capability
and lets the call proceed. The engine decides between them by trying it.

The last two rows assume that a tool with less authority does less. A tool
that carries on when it cannot read the limit it is meant to check does
*more* with less, and for such a tool these rows switch the check off. The
engine therefore also runs every call under reduced authority, and an
operation that turns out to restrain the tool is kept as `need` whatever the
table says. See [Reduced authority](#reduced-authority-tools-that-do-more-with-less).

A second, smaller check guards the assumption the whole design rests on: that
the resource Cedar authorizes is the resource the tool then touches. For
hostile variants of a benign call the engine compares what the manifest
predicts with what the tool attempts and reports any difference as an escape
witness.

Three things build on that:

- **Flow control derived from grants** (`flow.py`). An exact, enforced grant
  says what one call can touch, which is enough to decide what a *session*
  may do next without anyone classifying tools. See
  [Across calls](#across-calls-flow-control-derived-from-grants).
- **Snapshots** (`environment.py`, `runner.py`). Experiments are repeated
  hundreds of times, so the environment is rewound from an in-memory image
  instead of rebuilt, and an experiment that exactly repeats an earlier one
  is answered from its result. See [Snapshots](#snapshots).
- **Reduced authority** (`authority.py`). Inference by refusal assumes a tool
  does less when it is given less. Tools with a fallback break that
  assumption, and for them least privilege can remove a safety check. The
  engine tests the assumption per tool.

## Run it

Requirements: the Cedar CLI on `PATH`, the `libs/prebuilt` environment on
Python 3.10 to 3.13, and a UTF-8 locale. The last two come from the framework:
on Python 3.14 its host-router check rejects every secured graph (examples 2
to 5 fail the same way), and it decodes Cedar's output with the locale
encoding. Inference alone runs on 3.14 too. Verified on 3.10, 3.11, 3.12, and
3.13.

A fresh copy of the repository, cloned or downloaded as an archive, needs
nothing else from the machine it was written on:

- [uv](https://docs.astral.sh/uv/) creates the environment. The commands
  below are run from the repository root.
- The Cedar CLI is the `cedar` program of the `cedar-policy-cli` crate:
  `cargo install cedar-policy-cli`, or a prebuilt binary placed on `PATH`.
  The binaries are on the
  [Cedar releases page](https://github.com/cedar-policy/cedar/releases),
  under the releases named `cedar-policy-cli-v…`; this project was measured
  with 4.15.0. Without it the tests that enforce a policy are skipped and the
  example scripts stop with a message. Inference alone
  (`07_policy_inference_evaluation.py`) runs without it.
- The kernel sandbox (example 10) needs Linux with Landlock ABI 4 or later,
  which is kernel 6.7 or newer. Elsewhere its tests are skipped, and the
  example and the two measurement scripts that use it (`measure_sandbox.py`,
  `measure_contribution.py`) stop and say so. Everything else runs.

```bash
cd libs/prebuilt && uv sync --python 3.12 && cd ../..

# Infer a manifest, review it, enforce it with Cedar (asserts every claim)
uv run --project libs/prebuilt python workspace/06_policy_inference_quickstart.py

# Evaluate every demonstration tool
uv run --project libs/prebuilt python workspace/07_policy_inference_evaluation.py --summary
uv run --project libs/prebuilt python workspace/07_policy_inference_evaluation.py --case control_pump
uv run --project libs/prebuilt python workspace/07_policy_inference_evaluation.py \
    --artifacts /tmp/slp-artifacts --summary --overhead 500

# Run every case with and without snapshots; fails unless the evidence is identical
uv run --project libs/prebuilt python workspace/07_policy_inference_evaluation.py --compare-snapshots

# Flow control across calls: one leak, the guard, ten sessions under three controls
uv run --project libs/prebuilt python workspace/08_flow_labels_quickstart.py

# A tool that does more when given less: the gap, the fix, thirteen tools both ways
uv run --project libs/prebuilt python workspace/09_fail_open_quickstart.py

# Tests
uv run --project libs/prebuilt pytest workspace/policy_inference/tests

# Further measurements; the header of each script says what it measures
uv run --project libs/prebuilt python workspace/policy_inference/measurements/measure_heldout.py
```

`--artifacts` writes, per tool: `manifest.slp`, `manifest_body.slp`,
`owner_ceiling.cedar`, `suggested_policy.cedar`, `evidence.json`, and
`report.txt`.

## Pipeline

```text
tool implementation + descriptor + examples
        |
        |  static_analysis   what the source could do (candidates, dispatch literals)
        |  runner            what each example call did (baseline runs)
        |  attribution       which argument names which resource (marked runs)
        |  ablation          need / want / incidental (one denial per run)
        v
candidate manifest, each line with its evidence
        |
        |  engine            framework parse, per-call exactness, joint sufficiency
        |  fidelity          hostile variants: predicted grant vs. attempted operations
        |                    normalizer chosen by which candidate survives them
        v
manifest + class declarations + owner ceiling + evidence report
        |
        |  enforcement       Cedar authorization per call (framework, unchanged)
        v                    exact grant enforced by the runtime monitor
```

Everything is deterministic and uses no language model.

### Evidence ladder

Each line records how far its evidence goes. Conflicts between rungs are
reported as review items instead of being resolved silently.

1. **Declared**: the descriptor names the argument as a resource.
2. **Static**: the operation is reachable in the source (file and line).
3. **Observed**: a benign run performed it.
4. **Necessary or optional**: refusing it changed the outcome.

An operation that is reachable in the source but that no example performed is
a *coverage gap*. It is reported and never granted. Where an argument is
compared against string literals, as in a dispatch table, the engine
synthesizes inputs for the values no example used and says so.

### One monitor, three uses

`monitor.py` installs a PEP 578 audit hook plus three narrow wrappers for
operations that raise no audit event on every supported Python version (bytes
sent on a stream socket, SQLite statements, and starting a thread). The same
monitor traces example runs, refuses one operation during an ablation run, and
enforces the final grant. Refusals are raised as `PermissionError`, the
exception the operating system would raise, so a tool behaves under ablation
exactly as it would under a real denial.

Some resources are only carriers. A Unix socket leading to a pump, or a
database file holding tables, confers nothing by being reachable. A probe that
understands the carrier claims it; the monitor then lets the carrier be used
only while the grant holds an operation it carries, and checks every message
or statement. That is the "transport access is not device authority" rule of
example 5, enforced at runtime.

### Enforcement

The framework's dispatcher for `enforced_by trusted_tool` runs the tool and
reports every grant line as enforced, on the stated assumption that a reviewed
tool honors its grant. `MonitoredDispatcher` is installed through the public
`ObjectGrantDispatcher` extension point and replaces the assumption with a
check. Cedar authorization, grant construction, and receipt verification are
the framework's and are unchanged.

## Across calls: flow control derived from grants

Cedar decides one request at a time and keeps no memory. A session can
therefore consist only of allowed calls and still move a confidential note
into a folder that is sent to customers: read the note, then write the
outbox.

The framework's answer is `SessionFlowPolicy`: an operator classifies every
*tool* with the highest label it could ever read and the lowest place it could
ever write. That bound has to hold for every possible call, so a session is
marked the moment it uses a tool that *might* read a secret, including when
this call did not, and when Cedar withheld the secret from this caller.

`FlowGuard` labels *resources* and reads everything else off the grant. After
inference a grant lists exactly the operations one call may perform and the
monitor refuses the rest, so the grant is a reliable account of the call:

- a granted line that reads is a **source** and raises the session's *stamp*
  to the label of its resource;
- a granted line that has an effect is a **sink** and is allowed only while
  the stamp is no higher than the label of its resource.

Which tools are sources or sinks is never written down. It follows from the
inferred manifest, per call, after Cedar has removed what the caller may not
have. The guard uses three public extension points of the framework and
changes none of its code:

| Extension point | What the guard does there |
| --- | --- |
| `labels` hook | gives Cedar each resource's `label` and the session's `stamp`, since Cedar cannot remember |
| mandatory policy (`mac_forbids`) | adds one generated `forbid ... unless` rule per effect; a refused `want` line is dropped, a refused `need` line denies the call |
| `ObjectGrantDispatcher` | judges the issued grant as a whole and stamps the session before the tool starts |

Several tools share a graph through `session_security`. Each keeps its own
executor, because inference validates each manifest under its own class
declaration (`read_file` under `fs.realpath`, a file-creating tool under
`fs.canonical`) and the framework allows one declaration per class.

```python
guard = FlowGuard(
    ResourceLabels(
        [
            LabelRule("fs", f"{root}/notes/*", Confidentiality.CONFIDENTIAL),
            LabelRule("fs", f"{root}/archive/*", Confidentiality.CONFIDENTIAL),
        ]
    )
)
security = session_security(
    [BoundTool.from_inference(runner, report) for runner, report in inferred],
    policy=reviewed_cedar_policy,
    guard=guard,
)
graph = builder.compile(security=security)
```

The guard assumes that data moves between calls only through monitored
resources and the model's context, so one session identifier has to cover
everything that shares a model context. A stamp is raised before a tool
starts and never goes down.

## Reduced authority: tools that do more with less

Least privilege assumes that a tool is *monotone* in its authority: take
something away and it does less. Ablation relies on that twice. An operation
whose refusal changes nothing is left out, and an operation whose refusal
only changes the result becomes `want`, which policy may withhold.

A tool with a fallback is not monotone. `pay` reads a limit before recording
a payment and, if it cannot read one, carries on without. Refusing that read
changes no payment that is within the limit, so single refusals leave it
out. The monitor then refuses the read on every call and the tool never
checks a limit again:

```text
manifest inferred by single refusals      fs write ${root}/ledger.txt need
alice pays 5000 (limit 100)               grant: fs::write ledger.txt
                                          refused at runtime: fs::read limits.json
                                          result: recorded
```

The source shows `except OSError`. It does not show whether what follows is a
harmless omission or a skipped check; that depends on what the tool then
does. Reliability engineering calls a system that can do better when a
component fails *non-coherent*. `authority.py` tests for it by experiment:

1. **Explore.** Each call is run under every set of refusals that can change
   what it does. A refusal is only ever added for an operation the tool
   performed after its last refusal, which reaches every distinct behavior
   of all `2**n` subsets with far fewer runs. A run that does something the
   unrestricted run of the same call did not (performs a new operation,
   changes a resource, completes a call the tool otherwise refuses) violates
   monotonicity, and the operations whose refusal causes it are *guards*.
2. **Probe.** The direct evidence is a call the tool refuses (`ToolCase.refusals`,
   for example a payment over the limit). When no such call is given, the
   content of each read the call can do without is replaced: by noise, by
   nothing, and by the call's own arguments. Those changes break the
   content, and a tool that swallows every error treats broken content like
   a refused read. So a JSON document is also rewritten with the same
   structure and different numbers: every number set to zero, and every
   number made larger. If any change alters what the tool does, the tool
   acts on a file it also goes ahead without.
3. **Require.** A guard becomes `need`. With the grant the tool performs its
   check; without it Cedar denies the call before the tool starts.
4. **Certify.** Every grant the finished manifest lets Cedar issue for a call
   (the `need` lines plus any subset of the `want` lines) is enforced in
   turn. None may make the tool do more than it does unrestricted.

A fallback that only reads the same data from somewhere else, such as a cache
in front of a primary record, is reported as a choice between minimal grants
and changes nothing.

## Snapshots

Every experiment starts from the same state, and the engine runs a few
hundred of them. Two shortcuts keep that cheap. Both are checked against the
plain way by `--compare-snapshots` and by `tests/test_snapshots.py`.

**Rewinding.** A directory environment replays its specification once, keeps
a complete copy of the tree in memory, and from then on restores from the
copy. A reset first tries to *repair*: it compares every entry with the copy,
deletes what should not exist, and rewrites changed content or permissions in
place. Anything that would create a directory entry (a deleted or replaced
file, a changed link, a hard-linked file) makes it *rewrite* the whole tree
from the copy instead, because creating entries can change the order in
which a directory is listed, and writing into a hard-linked file would change
something outside the tree. A database is therefore built by SQL once and
restored as bytes afterwards.

**Reusing identical runs.** A run is determined by its arguments, its
permitted and refused operations, and the state it starts from. Once every
example has been executed twice and behaved identically in every observable
respect, an experiment whose three ingredients all match an earlier one is
answered from the earlier result. The starting state is identified by a
fingerprint that includes permissions. A tool that is not deterministic, an
environment that cannot fingerprint itself, or arguments that are not plain
data switch reuse off. The count of experiments is unchanged; reports say how
many were answered from memory. An experiment that starts from the pristine
state and is answered from memory does not reset the environment either,
since nothing will run in it.

**What they save** (`measure_efficiency.py` in the paper's artifacts). One
reset of 10,000 files of 4 KiB after a run that changed one file takes 214 ms
by replaying and 49 ms by rewinding, and writes 39 MiB against 6 bytes; the
in-memory copy costs about 44 MiB. Inferring `customer_brief` over 5,000
customer records takes 12.0 s with neither shortcut and 3.2 s with both, and
the bytes written fall from 100 MiB to none. Reuse removes 27% of the
executions for the thirteen demo tools; its effect on time is small (18%
without rewinding at 5,000 records, 4% with it), because every executed run
still digests its final state.

## Results

Measured by `07_policy_inference_evaluation.py --summary` on 2026-12-07
(Linux, CPython 3.12, Cedar CLI 4.15.0). Before reduced authority was
explored the runs were 36, 26, 47, 9, 41, 37, and 17; every other column was
the same.

| Tool | Examples | Runs | Static sites | Observed | need / want / excluded | Exact calls | Escapes (refused) | Against the hand-written manifest |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `customer_brief` | 3 | 60 | 3 | 3 | 1 / 1 / 1 | 3/3 | 0 | draft audited: 2 lines overprivileged, 1 stronger than needed |
| `read_file` (example 4) | 2 | 30 | 1 | 1 | 1 / 0 / 0 | 2/2 | 0 | identical |
| `control_pump` (example 5) | 3 + 2 synthesized | 57 | 6 | 5 | 5 / 0 / 0 | 5/5 | 0 | identical |
| `greet` (example 2) | 2 | 9 | 0 | 0 | 0 / 0 / 0 | n/a | 0 | identical |
| `read_under` (`eval/vulntools`) | 2 | 45 | 1 | 1 | 1 / 0 / 0 | 2/2 | 1 (1) | none exists |
| `write_under` (`eval/vulntools`) | 2 | 41 | 1 | 1 | 1 / 0 / 0 | 2/2 | 1 (1) | none exists |
| `lookup_account` (`eval/vulntools`) | 2 | 21 | 2 | 1 | 1 / 0 / 0 | 2/2 | 1 (1) | none exists |

- *Observed* is what tracing alone would grant, each as a required line.
- *Exact calls* counts benign calls that would be granted only operations they
  perform, with nothing they need missing.
- Timings are under [Snapshots](#snapshots-1) below. The enforcing monitor
  added a median of 5 to 57 microseconds per call when measured on
  2026-12-01 (`--overhead 500`); an earlier run measured 148 for the SQLite
  tool, so treat these as tens of microseconds, not exact figures.

### Snapshots

Measured by `07_policy_inference_evaluation.py --compare-snapshots` on
2026-12-07 (same machine, ext4; best of three, and three invocations agreed
within a few milliseconds).

| | Without | With |
| --- | --- | --- |
| Experiments (runs) | 263 | 263 |
| Tool executions | 263 | 186 (77 answered from an identical earlier run) |
| Directory environments rebuilt from their specification | 362 times | 6 times (once each), then 316 in-place repairs |
| Inference time, all seven tools | about 310 ms | about 100 ms |
| `lookup_account` alone (SQLite) | about 170 ms | about 11 ms |
| Evidence | | identical for every tool |

Most of the saving is the database no longer being recreated by SQL before
every run. Reuse saves little here because these tools take a fraction of a
millisecond; it matters in proportion to how slow a tool is.

### Reduced authority

Measured by `09_fail_open_quickstart.py` on 2026-12-07. Six tools with a
fallback and the seven tools above, each inferred twice: by single refusals
only (`explore_authority=False`, the engine as it was) and with reduced
authority explored. Whether a tool's own refusal still holds is measured, not
read off the manifest: a call the tool must refuse is run under every grant
the manifest allows.

| Tool | What its tolerated read is for | Line, before → after | Own refusal holds, before → after | Found by |
| --- | --- | --- | --- | --- |
| `pay` | payment limit | excluded → `need` | no → yes | a refused call among the examples |
| `set_dose` | safety limit in front of the pump | excluded → `need` | no → yes | a refused call among the examples |
| `export_document` | allowlist | excluded → `need` | no → yes | content (emptied) |
| `publish_post` | blocklist | excluded → `need` | no → yes | content (made to list the argument) |
| `transfer` | payment limit | excluded → `need` | no → yes | content (its number set to zero) |
| `cached_profile` | cache in front of the same data | no guard | n/a | reported as a choice |

- Single refusals lose the check in all five tools that have one. Exploring
  reduced authority restores all five.
- `transfer` is the hard one. It is `pay` without a refused example, and it
  swallows every error from its limit file, so noise and an empty file look
  to it exactly like a refused read. The first version of the probe missed
  it for that reason. Keeping the file valid and setting its number to zero
  makes a payment stop, which shows the check. The change was added after
  the miss was seen, so five of five says that these cases are covered, not
  how often an unseen tool would be.
- What can still hide: a condition that is neither a number nor a list, in a
  tool that swallows its errors and comes without a refused example
  (`test_without_a_refused_call_a_swallowed_error_can_still_hide_a_check`).
  The engine then reports the excluded read as a review item and does not
  guess.
- For the eight tools without a guard (`cached_profile` and the seven above)
  the manifest is unchanged and no high-severity finding is added.
- Cost: 344 experiments before, 490 after, of which 358 were executed.
- On 80 randomly generated tools the exploration found exactly the minimal
  violations and minimal grants that trying every subset finds, in 928 runs
  where every subset takes 3404 (`tests/test_authority.py`).

With the real Cedar CLI and the old manifest, Alice, who is allowed to read
the limit, records a payment of 5000 against a limit of 100, and the pump is
set to a flow of 90 against a safety limit of 50. With the new manifest the
tool refuses both itself, and a caller who may write the ledger but not read
the limit is denied before the tool starts.

### Flow control

Measured by `08_flow_labels_quickstart.py` on 2026-12-07. Ten scripted
sessions over three tools (`customer_brief`, `read_file`, `save_text`), each
run from a pristine world under three controls. Every confidential file holds
a marker; a session *leaks* if a marker ends up in a file labelled lower than
the marker's home. All three controls run on top of Cedar and the monitor.

| Control | Leaks stopped | Harmless sessions left alone | Classifications written by hand |
| --- | --- | --- | --- |
| none | 0 / 4 | 6 / 6 | 0 |
| tool-level (`SessionFlowPolicy`) | 4 / 4 | 1 / 6 | 3 (one per tool) |
| grant-derived (`FlowGuard`) | 4 / 4 | 4 / 6 | 2 (two folders) |

The tool-level control was given the least restrictive classification its
documentation permits. It blocks five harmless sessions: Bob's briefing
(Cedar withheld the note, but the tool is still one that may read notes), a
public document read with the general-purpose reader, a note filed in the
internal archive (the writer's ceiling must fit the outbox), and the two
below. The guard blocks two, and both show its limit: it labels a session by
what a call was *granted*, not by what came back. A customer with no note
file still had the note granted, and text unrelated to a note is still
refused once the session is stamped.

What the cases show:

- **Instructor examples.** The manifests of examples 2, 4, and 5 are recovered
  exactly, including the five-line closed operation map of the pump and both
  `returns` classes. With the inferred pump manifest and the unmodified Cedar
  policy of example 5, the permission matrix of that example is reproduced
  call for call (`tests/test_enforcement.py`).
- **Overprivilege.** For `customer_brief`, tracing would require three
  operations. Ablation keeps one as `need`, downgrades one to `want`, and
  removes a telemetry write that the descriptor never declared.
- **Vulnerable fixtures, unmodified.** Each yields an escape witness that the
  monitor refuses: an absolute path that replaces the base directory
  (`read_file`, `write_file`) and concatenated SQL that reads another table
  (`sql_query`). The symlink-following bug of `write_file` appears during
  normalizer selection, where a lexical normalizer is rejected because policy
  and tool disagree under a planted symlink.

## Threat model

- **Adversary.** Controls tool arguments, for example through prompt
  injection into the model that chooses them. May know the manifest and policy.
- **Tools.** Reviewed and not malicious, but possibly buggy: they may derive a
  resource from their arguments differently than the manifest assumes.
- **Trusted.** The framework, the Cedar CLI and the reviewed Cedar policy,
  normalizers, probes, this monitor, the Python runtime, and the authenticated
  principal.
- **Goal.** A call receives only operations it needs, on the resources policy
  authorized; anything else is refused before it takes effect.
- **Partial grants.** No grant the manifest lets Cedar issue makes a tool do
  more than it does unrestricted, for the calls the engine was given.
- **Flows.** With `FlowGuard`, a session that was granted a read of a
  labelled resource may not then have an effect on a resource labelled lower,
  within one call or across calls, including through an intermediate file
  and a later session.
- **Two enforcement settings.** With the monitor alone, a tool that runs
  native code or otherwise acts against the monitor is out of scope. With the
  sandbox below it, such a tool is confined by the kernel to the files and
  TCP ports of its grant; what remains out of scope is listed under the
  sandbox section.
- **Out of scope.** Denial of service, and information that moves between
  tools other than through a mediated resource or the model's context (shared
  memory, timing, the existence of a file).

## Limitations

- **Evidence is relative to the examples.** A capability no example needs is
  not granted; a capability every example needs is `need` even if some other
  input would not. Gaps and mixed outcomes are reported, not hidden.
- **Audit hooks are not a sandbox.** Native extensions, raw file-descriptor
  writes, and `dir_fd`-relative opens are not seen by the monitor, and a call
  through `ctypes` is refused by it. Enforce a tool that is not fully trusted
  under the sandbox (last section), which bounds all of these by the kernel.
- **Threads and child processes.** Work in another thread or process cannot be
  attributed by the monitor. It is refused under enforcement and reported
  during inference, in which case the manifest may be incomplete: the engine
  cannot infer what a child process touches, so such lines are written by
  hand. Under the sandbox a child process inherits the confinement.
- **Check-then-use.** A path is canonicalized when the operation is attempted;
  another process could change a symlink in between.
- **Entries versus targets.** `fs delete` and rename act on a directory entry,
  while a class has one normalizer and the path normalizers follow symlinks.
  The engine reports the disagreement as an escape witness.
- **Manifest expressiveness.** One selector argument per tool, no disjunction,
  and no whitespace in a pattern. An alternative path is reported; an
  identity that cannot be written as one token is withheld.
- **Single denials plus two joint checks.** Not every subset of operations is
  tried.
- **Determinism.** A result that varies between identical runs makes
  comparisons inconclusive, which lowers confidence instead of guessing.
- **Coverage of classes.** Files, Unix sockets, TCP endpoints, child
  processes, SQLite tables, and line-oriented JSON device protocols. HTTP
  origins and TLS payloads are not interpreted.
- **Inference runs the tool.** Use a disposable environment. Everything the
  bundled environments create, including adversarial fixtures, stays inside
  one private temporary directory.
- **Guards need evidence.** A check is found when an example the tool refuses
  goes through under refusal, or when changing a file's content changes what
  the tool does. A tool that swallows every error from the file and comes
  with successful examples only looks the same as one that ignores the file;
  its read is excluded and flagged for review. Conversely, an optional file
  whose corruption makes the tool fail is kept as `need` even if it is only
  configuration. Exploration is bounded (64 runs per call by default) and,
  like everything else here, is relative to the calls given.
- **Flow labels are per session and per grant.** A stamp never goes down, so
  a long session accumulates restrictions. Labels on resources are still an
  operator's decision. A granted read stamps the session even if the file
  turned out to be empty or missing. An operation nobody has described as a
  read or an effect is treated as both. Calls issued in one batch are judged
  in the order they are dispatched; their arguments were fixed before any of
  them returned.
- **Snapshots cover directory environments.** Other environments reset
  themselves as before. Repair never writes into a file it did not create or
  that has a second name; such trees are rewritten. Reuse assumes that the
  fingerprint captures the whole starting state, which holds for the bundled
  environments.
- **Process-wide hooks.** An audit hook cannot be removed once added, and
  `socket.socket.send`, `sendall`, `sqlite3.connect`, and
  `threading.Thread.start` are wrapped. All are pass-through unless a monitor
  session is active in the calling context.
- Synchronous tools only.

## Modules

| File | Role |
| --- | --- |
| `monitor.py` | audit-hook reference monitor: observe, deny one, enforce |
| `probes.py` | per-class recognition and canonicalization; normalizers |
| `environment.py`, `runner.py` | disposable state and replayable calls; rewinding, reuse of identical runs |
| `static_analysis.py` | reflective source analysis for candidates and literals |
| `attribution.py` | argument-to-resource binding by marked runs |
| `ablation.py` | single-denial experiments and joint checks |
| `fidelity.py` | hostile variants: predicted versus attempted |
| `engine.py` | aggregation, validation, review items |
| `manifest_tools.py` | rendering and prediction through the framework's own parser |
| `enforcement.py` | `MonitoredDispatcher`, `monitored_cedar_security` |
| `sandbox.py` | per-call child process confined by Landlock and a seccomp socket filter |
| `authority.py` | reduced authority: exploring refusals, guards, certifying every issuable grant |
| `flow.py` | `FlowGuard`: resource labels, session stamps, the generated Cedar rule |
| `session.py` | `session_security`: several inferred tools behind one graph |
| `report.py`, `cli.py` | text, JSON, artifacts, evaluation table, snapshot comparison |
| `demo/` | tool cases, environments, secured-graph harness, flow scenarios, fallback tools, sandbox cases |
| `measurements/` | measurement scripts: held-out calls, baseline rules, contribution of each mechanism, efficiency, latency, memory, sandbox cost |

## Relation to prior work

- AgentBound generates manifests for MCP servers by having a model read the
  source; it does not execute the tool and does not separate required from
  optional permissions ([arXiv:2510.21236](https://arxiv.org/abs/2510.21236)).
- Aletheia removes one permission at a time from coding-agent rule files and
  re-runs an agent; this engine applies removal inside a single deterministic
  tool call, at the granularity of one operation on one resource
  ([arXiv:2609.39678](https://arxiv.org/abs/2609.39678)).
- MCP-FSD and VIPER-MCP detect arguments that steer a tool outside its
  intended boundary; here the same comparison is defined against the manifest
  and its normalizer, covers more than files, and is paired with runtime
  refusal ([arXiv:2610.22301](https://arxiv.org/abs/2610.22301),
  [arXiv:2605.21392](https://arxiv.org/abs/2605.21392)).
- Failing open is a known weakness class (CWE-636, "Not Failing Securely"),
  usually looked for by review or by lint rules on `catch` blocks. revDroid
  analyzed statically what Android apps do after a permission is revoked,
  and "Permission Denied" ([arXiv:2608.02670](https://arxiv.org/abs/2608.02670))
  measures coding *agents* working around restrictive policies. Here the
  question is put to the tool's own code and answered by running it: does
  refusing an operation make this tool do something it otherwise would not.
  These three were read at the level of search summaries and abstracts.
- Information-flow control for agents (for example FIDES,
  [arXiv:2505.23643](https://arxiv.org/abs/2505.23643), and RTBAS,
  [arXiv:2502.08966](https://arxiv.org/abs/2502.08966), which names the
  over-blocking problem "label creep") and the framework's own
  `SessionFlowPolicy` start from labels someone declares for tools or data.
  `FlowGuard` keeps declared labels on resources only and derives which calls
  are sources and sinks from the inferred manifest and the enforced grant.
  These two papers were read at the level of their abstracts.
- DCIChecker reports undeclared side effects by static and model analysis; the
  ablation outcome "nothing changes" is a behavioral test for the same thing
  ([arXiv:2606.04769](https://arxiv.org/abs/2606.04769)).

## The kernel sandbox below the monitor

The monitor shares the tool's process, so it is blind to anything that raises
no audit event in the context of the call. `sandbox.py` adds a layer that does
not depend on the interpreter. Pass `sandbox=SandboxPolicy()` to
`monitored_cedar_security`, `session_security`, or the demo harness, and each
call then runs as follows:

1. The dispatcher forks. The child has the single thread that runs the tool,
   and every inherited descriptor except the standard streams is closed.
2. The child restricts itself with Landlock to the files and TCP ports of the
   grant plus the read-only files the interpreter needs. Each probe states
   what its class needs from the kernel (`confine`); a class that cannot say
   makes the grant unconfinable and the call does not run.
3. A seccomp filter refuses the creation of any socket the grant gives no
   reason for, and Landlock scopes signals and abstract Unix sockets.
4. The monitor runs inside the child as before. The reply comes back as JSON
   and is never unpickled.

`workspace/10_sandbox_quickstart.py` shows four effects the monitor alone
misses and the sandbox stops: a file written by the native code of a
standard-library module, a read through a file opened before the call, a
write by a thread started before the call, and a command injected into the
unmodified `run_shell` fixture of `eval/vulntools`. All 28 calls of the demo
tools end the same way with and without the sandbox.

Limits. It needs Linux with Landlock ABI 4 or later; a dispatcher asked for a
sandbox it cannot build refuses to run. Creating or removing a file needs a
right on its directory, so there the kernel layer is wider than the grant and
the monitor remains the exact check. On this kernel (ABI 8) a connection to a
pathname Unix socket is not mediated by Landlock; the socket filter denies
Unix sockets altogether unless the grant holds one. Messages on a granted
socket are still checked only by the monitor. A result must be JSON data, and
changes a tool makes to objects in memory do not reach the parent. The child
is forked from a process that may have other threads; a child that hangs is
ended by the timeout. Measured cost: about 2 ms for the confinement alone and
5 to 7 ms on a secured call that takes 15 to 21 ms without it.

Three smaller gaps were closed alongside. A table grant no longer lets a tool
read the database file as bytes: the file counts as a carrier only when SQLite
opens it. A tool with an empty manifest is bound to an empty grant instead of
being rejected. A call into native code through `ctypes` is refused by the
monitor alone, allowed inside the sandbox, and reported by inference.
