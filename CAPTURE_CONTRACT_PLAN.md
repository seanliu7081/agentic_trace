# Capture-aware contracts: implementation plan (zero-shot version)

*2026-12-02. Plan only: nothing here is implemented and no code was changed. Numbers marked "my estimate" or
"target" were not measured. Section 11 lists what I did not check.*

*Revised the same day at your request to keep only the zero-shot parts. Removed: capture tables from
simulation as a run-time input, the learned capture model, fitted error quantiles, and the learned contact
policy. Simulation sweeps remain only as a test of the system; nothing from them goes back into it.*

Contents: 0 summary · 1 what the evidence says · 2 the claim · 3 design · 4 milestones and gates ·
5 evaluation rules · 6 schedule and compute · 7 risks and fallbacks · 8 decisions for you · 9 code map ·
10 out of scope · 11 not checked

---

## 0. Summary

**What.** A new mode, `--placement v4_capture`, built on the frozen `v3_trace` P2.2 (build `2262a4b5`).
Transit stays as it is. The contact side gets one new idea: before a contact motion runs, the executor
compares the error of its target with what the contact can tolerate, both computed from the scene in front
of the robot, and closes the gap locally (re-aim, look, touch) instead of sending the problem back to the VLM.

**The zero-shot rule.** Every number used at run time comes from one of three places: the current scene's
measurements, the robot's own model, or the sensor's specification. Nothing is fitted to a set of objects,
so the system has no "evaluation must resemble calibration" condition, exactly like P2.2.

**Why.** In P2.2 the VLM is a slow outer loop for local error correction. 9 of 12 failures hit the 600 s cap,
failed episodes average 16.3 stops, each stop costs a 13 s model call, and model time is 65.5 % of the wall
clock (section 1).

**The scientific claim.** A contact motion succeeds when the error of its target is smaller than the
*capture region* of the contact. Both can be estimated per object from its own measured geometry, their
ratio predicts success, and acting on it makes the system faster and safer without training anything
(section 2).

**Four parts.**

| Part | What it does | Where its numbers come from |
|---|---|---|
| Anchors | The VLM points at the feature a contact is about. The executor measures it and shifts the VLM's poses, before contact and again from the wrist view. | RGB-D of the current scene |
| Look-ahead ends | TRACE ranks its candidate end poses by whether the arm can finish the contact motions that follow. | The robot's kinematics |
| Analytic capture | Per axis, how much target error this contact tolerates. | The feature's measured extents and the gripper's or payload's extents |
| Budget loop | If the error exceeds the capture, take the cheapest local action that reduces it; never refuse. | The two numbers above |

**Milestones.** M0 retrospective measurement on existing logs → M1 test rig and sweeps → M2 anchors at
parity → M3 analytic capture, look-ahead ends and the budget loop → M4 final evaluation. About 6 to 8 weeks
of work (my estimate). RSS Stage 2 is due 2027-04-16.

**First result.** M0 needs no new runs and no model calls: about 3 to 4 days (my estimate) to know whether
success in the existing 100 episodes falls off with target error at the scale the geometry predicts.

**Decisions I need from you** are in section 8. The ones that block work are D1 (flag name), D2 (the schema
and prompt change) and D3 (a sealed test set).

**Relation to the RSS Stage-1 paper** ("Make Errors Harmless, Not Small", `rss_stage1_paper/main.tex`,
commit f74d45b). The paper states the tolerance-matching rule and tests it on P2.2 with H1 to H5. This plan
is the next system: it computes how much error a contact absorbs and acts on that number. It does not
change the paper's text or its tests, and it keeps the paper's "nothing is trained". To avoid a clash, this
plan numbers its predictions P1 to P4.

| The paper | This plan |
|---|---|
| Tolerance of a decision, δ | For a contact decision under compliance: the capture half-width, computed per object (3.4) and checked offline (M1) |
| H2, noise injection at σ = 0, 1, 2, 4 cm on three tasks | The full error-to-success curve per kind and geometry, as a test (M1) |
| Predicted residual failure: a rotation about an axis nobody measured (stove knob) | A touch or a small test motion measures it before the stroke (3.5) |
| Predicted residual failure: a tolerance only vision can meet (centring on a plate) | Re-measuring the anchor from the wrist view (3.3) |
| Predicted residual failure: the VLM's latency | Fewer calls, because local corrections stay local (P4) |
| H4 soundness audit over the 100-episode logs | Same offline rebuild tool as M0 |
| H3 optional test, replaying contracts with flipped types | Same scripted-segment source as the M1 rig |

---

## 1. What the evidence says

### 1.1 P2.2 full run (100 episodes, `runs/v3_trace_p2_2_libero10_full_20261201T162500Z`)

| Fact | Value | Source |
|---|---|---|
| Strict success | 88/100 with the revised plate rule, 78/100 with LIBERO's rule | `COMPARISON.md`, notes in `rss_stage1_paper/main.tex` |
| Failures ending on the 600 s cap | 9 of 12 | `FAILURES.md` |
| Failures by cause | stove knob 4, drawer not flush 2, placement 3, others 3 | `FAILURES.md` |
| Stops or refusals before the first success | mean 4.9, median 4 (87 of 88 successes had at least one) | my count from `events.jsonl`, 2026-12-02 |
| Stops in failed episodes | mean 16.3 | same |
| Model time | 65.5 % of wall clock, 13.0 s per call, 14.2 calls per episode | `main.tex` notes, `COMPARISON.md` |
| Executed segments | 659 transit, 2,230 contact-profile | my count |
| Segments with a counted collision (your rule) | transit 2 of 659, contact 90 of 2,230 | my count from `review/collision_onsets.jsonl.gz` |
| Transit refused | 109 of 659 segments | my count |

### 1.2 What six earlier contact designs taught (from `OVERVIEW.md` section 5)

1. **Rule chains over-reject.** `unified` fixed most geometric defects of `v2` and fell from 10/30 to 6/30.
   Stacked geometric gates on a 5 mm map multiply false refusals.
2. **Learned contact policies lost to the compliant base law three times** (`lrl` M1, `lrl` M1E, `ucs` G1:
   42.1 % against 49.2 %).
3. **Entry and compliance carry most of the result.** The GCP Step 1A drawer policy kept 44/50 with its depth
   and torque inputs masked.
4. **Hand-off error is bimodal.** In the `lrl` dev runs 18 of 52 attempts chose the wrong face or axis and all
   18 failed (`agentic_steering.md`). Part of the error is a wrong hypothesis, not a metric offset.
5. **Letting the VLM author the contact poses works best so far.** Same 25 episodes, same VLM: code-authored
   contact layers scored 1 to 9 of 25 (`v2` 9, `ucs` 3, `ucs_r1` 4, `portal` 1); `v3_trace` scored 10 to 21.

### 1.3 Rules this plan takes from that history

- **R1. No vetoes.** Capture estimates rank and inform. A contact the VLM asks for is always executed in the
  end (section 3.5).
- **R2. The VLM keeps authorship** of contact strategy and poses. The executor only re-anchors them and adds
  information.
- **R3. Hand-write only what is exact** (kinematics, geometric extents, bookkeeping). Where no exact
  expression exists, the quantity is treated as unknown and sensed with a touch or a test motion. It is not
  guessed.
- **R4. Nothing is fitted to a set of objects.** Run-time numbers come from the current scene, the robot's
  model, or the sensor's specification.
- **R5. Every contact attempt is logged** from M2 on, for analysis only.

---

## 2. The claim

### 2.1 Terms

| Term | Meaning |
|---|---|
| Contact episode | The consecutive segments of one batch that serve one contact: usually a transit to the pre-contact pose, the contact motions and the gripper commands. |
| Anchor | The feature a contact episode is about (a handle, a rim, a knob, a spot on a plate), given by the VLM as a pixel, with the position it believes the feature has and the kind of contact. |
| Kind | One of the five families already in `src/contact_contracts.py`: `pick`, `place`, `push_pull`, `turn`, `planar_push`. |
| Anchor frame | Origin at the measured 3-D point; z along the local surface normal; x along the main direction of the local patch. |
| Target error | How far the feature may be from where the plan assumes it is, per axis of the anchor frame. A bound, not a fitted distribution (3.4). |
| Capture region | The set of target errors from which the episode still succeeds. Whitney's example: a chamfered hole captures a peg whose lateral error is smaller than the chamfer. |
| Capture ratio | Target error divided by the capture half-width, worst axis. Below 1 the budget is closed. |

In the paper's notation, a decision d must be owned by a component whose error ε(d) does not exceed the
tolerance δ(d). For a contact decision executed under compliance, δ(d) is the capture half-width and ε(d) is
the target error. The paper assumes δ; this plan computes it per object and tests the computation.

### 2.2 Three regimes

| Regime | Condition | What absorbs the error | What is claimed |
|---|---|---|---|
| Transit | clearance > map error | margin (TRACE) | a geometric check on the observed map, as in P2.2 |
| Contact, budget closed | capture region > target error | compliance and a guarded stop | bounded force and a sensed stop, as in P2.2; no success guarantee |
| Contact, budget open | capture region < target error | sensing shrinks the error; if it cannot, the VLM is told once and decides | the same; the open budget is reported |

No statistical guarantee is claimed anywhere. Safety in contact rests on the bounded lead, the force stop
and the guards, which are unchanged.

### 2.3 Predictions, written before any run

Thresholds are my targets. They are fixed here so that the results decide, not the reading of them.

| # | Prediction | Test | Refuted if |
|---|---|---|---|
| P1 | The capture ratio, computed from each object's own measured geometry, predicts contact-episode success across kinds and objects. | Rig trials on procedural objects and unseen fixtures (none of them used to set any number): AUROC ≥ 0.75; pooled success ≥ 80 % for ratio < 0.5 and ≤ 30 % for ratio > 2. | AUROC < 0.65. The sweep says which way: if success does not fall with injected error, metric error is not what limits contact; if it falls but at another scale, first-order geometry is too crude. |
| P2 | Turning the entry so the widest capture axis lines up with the largest error axis raises success. | 400 paired starts per kind, aligned against misaligned, nothing else changed: ≥ +10 points first-attempt success. | Difference inside the confidence interval of zero. |
| P3 | Information beats retrying. | Experiment B of `agentic_steering.md`, 400 identical starts per kind, four arms with equal time, force and call budgets: direct; fixed retry; probe then ignore the reading; probe then use the reading. Arm 4 beats arm 1 by ≥ 10 points and beats arm 3. | Arm 3 equals arm 4: the probe helped by nudging the part, not by informing. |
| P4 | The loop makes the system faster and safer at no cost in success. | Sealed episodes, paired against P2.2 re-run at the same VLM setting: model calls −30 %, wall time −20 %, success not lower (5-point margin), contact segments with a counted collision 4.0 % → ≤ 2.5 %. | Calls and time unchanged, or success lower. |

P1's target is lower than a fitted model would reach, because the analytic capture ignores what compliance
adds (sliding on rims). I expect it to be conservative: it will predict some failures that compliance saves.

---

## 3. Design

### 3.1 What changes and what does not

| Stays as in P2.2 | Changes |
|---|---|
| TRACE and the transit executor (`src/traceplan`, `tracemotion.py`) | TRACE end ranking gets one extra term (3.6) |
| The compliant contact law, guards and stop events (`V3Motion._contact`) | It is called with re-anchored targets |
| The VLM loop, batches, checkpoints, `measure` | Segments may carry an `anchor`; one new report type |
| The map and payload handling | — |
| Nothing is trained | — |

All new code sits behind the flag. `v3_trace` is not edited, so P2.2 stays reproducible.

### 3.2 Interface: anchors

Each segment gets one more field, `anchor`, null or:

```json
{"id": "a1", "kind": "pick", "view": "external", "pixel": [311, 274], "believed_xyz_m": [0.02, -0.21, 0.94]}
```

- Segments that share an `id` form one contact episode. Only the first needs the full object.
- The VLM keeps writing world-frame poses exactly as today (rule R2).
- The executor lifts the pixel with calibrated RGB-D and shifts every target of the episode by
  `measured − believed`. Translation only in the first version; orientations are kept.
- The size of that shift is the VLM's metric error for this feature, measured at run time on every episode.
  No simulator truth is needed for it.
- If the lift fails (no depth, robot in the way), the believed position is kept and the anchor is marked
  unmeasured.

Draft of the prompt paragraph (general, no task content; needs your approval, D2):

> anchor is null or {id, kind, view, pixel, believed_xyz_m}. Give an anchor whenever a target is defined by
> a physical feature you intend to grasp, push, turn, touch or release onto: point the pixel at that feature
> on the CURRENT image and state where you believe it is. Segments sharing an anchor id are one contact
> episode. The harness measures the pointed feature, shifts every target of the episode by (measured −
> believed), re-measures from the wrist view before contact, and may make one guarded touch. It reports the
> shift. Write targets as you do now; do not pre-correct.

Implementation note: `v3_protocol.py` patches the vendored prompt by string replacement and all schema fields
are required. `v4_protocol.py` should own a copy of the schema and prompt, add `anchor` as a nullable object,
and validate it before handing the rest to the vendored `validate_contract`.

### 3.3 Anchor estimation and refinement (`src/atrace/anchor.py`)

| Step | When | How | Reuses |
|---|---|---|---|
| Lift | At declaration | Pixel → 3-D point, normal, main direction, a local point patch kept as the template, and the feature's extents along the anchor axes | `v3_measure._measure_one`, `_normal`, `_crossview` |
| Refine | After the transit, before the first contact motion | Register the template to the fresh wrist-view depth; shift the remaining targets | `gcp_tracking.ReferenceDepthTracker` (adapted) |
| Touch | Only if the budget loop asks | Guarded move along one axis until contact; set the anchor along that axis from the contact position | `V3Motion._contact` with its stall and force stops |
| Track | During the episode | Same registration when the part or object moves | same tracker |

Refinement is geometric and label-free: no model call, no segmentation call.

### 3.4 Capture and error, both from the scene (`src/atrace/capture_geom.py`)

**Analytic capture.** Per axis of the anchor frame, the slack between what the gripper or payload needs and
what the feature offers. All inputs are measured on this object, now.

| Kind | Axis | Capture half-width |
|---|---|---|
| `pick` | finger closing axis | (finger opening − feature width) / 2 |
| `pick` | across the pads | (pad width + feature extent) / 2 − a minimum overlap |
| `pick` | approach | (finger depth − feature depth) / 2 |
| `place` into a cavity | each lateral axis | (opening extent − payload extent) / 2 |
| `place` onto a support | each lateral axis | (support or goal extent − payload footprint) / 2 |
| `push_pull`, `planar_push` | on the face | (face extent − pad contact extent) / 2 |
| `push_pull`, `planar_push` | direction of the stroke | the lateral allowance of the constrained mode, min(2 cm, 0.35 × stroke) |
| any kind | an axis that ends on a guarded stop | the stroke length: the stop absorbs the error |
| `turn` | grasp on the knob | as `pick` |
| `turn` | rotation axis | no exact expression: treated as unmeasured until a test motion measures it (rule R3) |

The payload's extents come from the attached payload model P2.2 already keeps; the gripper's from the robot
model.

**Target error bound.** Per axis, the sum of terms the robot can compute for this anchor:

| Term | From |
|---|---|
| Pixel footprint at the viewing range | camera intrinsics and range |
| Depth uncertainty at that range | the sensor's specification (in simulation: the depth image's resolution) |
| Disagreement between the two cameras, when both see the feature | the cross-view check `measure` already runs |
| Registration residual after a refinement | the tracker's own residual |
| After a touch along an axis | the commanded lead at the moment of contact, at most 5 mm |
| Unmeasured anchor | the believed-to-measured shifts seen so far in this episode; if none, unbounded on that axis |

**The discrete part of the error.** A wrong face or axis (fact 4 in 1.2) is not a metric offset. The VLM's
1 to 3 alternatives are treated as hypotheses; a guarded touch or a small test motion that distinguishes them
is one of the loop's actions.

### 3.5 The budget loop (`src/atrace/budget.py`)

Before the first contact motion of an anchored episode:

1. Compute the capture ratio per axis.
2. If it is below 1 on every axis, execute. There is no tuned threshold.
3. Otherwise take the local action that most reduces the worst ratio per second:

| Action | Typical cost (my estimate) | Effect |
|---|---|---|
| Re-aim (apply the latest anchor) | 0 s | removes the believed-to-measured error |
| Wrist re-look and registration | 0 to 2 s | error from centimetres to millimetres |
| Guarded touch along the worst axis | 1 to 2 s | a few millimetres along that axis |
| Rotate the entry about the approach axis | 2 to 4 s | puts the widest capture axis on the largest error axis (P2) |
| Next VLM alternative | 0 s | changes the hypothesis |
| Ask the VLM | 13 s | new strategy |

4. Caps: at most 3 local actions or 10 s per episode.
5. If the budget is still open: send one typed `budget_open` report (ratio, limiting axis, error and capture
   in millimetres, actions tried; facts only) and let the VLM decide. If the VLM issues the same episode
   again, it is executed. This is rule R1: one report at most, never a refusal, so no deadlock.

Touches default to anchors on fixtures and supports (`push_pull`, `turn`, `place`). For `pick` on free
objects the default is visual refinement and alignment, because a touch moves a light object. Both defaults
are switches, so the choice can be tested.

### 3.6 Look-ahead ends

When TRACE plans the transit of an anchored episode, the contact motions that follow are already known.
Each equivalent end is scored by whether the arm can complete those motions from the posture it would arrive
in (continuous IK, joint margins, reach), reusing the stroke checks of `ucs.WholeStrokeSampler`. The score
orders the ends; it removes none. This targets the joint-limit and reach-limit loops (27 contact stops in
the full run; the T06 and Stock drawer failures).

### 3.7 Logging (`capture_log.jsonl`, from M2)

One record per anchored episode: anchor (pixel, believed, measured, refined), the relative plan, the error
terms, the capture half-widths, the ratio, local actions, stop events, finger gap, checkpoint verdict, time,
and simulator truth when `--stage-truth` is on. The records are for analysis and for testing P1 on real
closed-loop runs. Nothing is trained on them.

---

## 4. Milestones and gates

Each milestone ends with one measurement. Verification policy for the whole plan: unit tests for new modules
once, one real end-to-end run, then the gate. No review rounds.

### M0. Retrospective capture curves from the existing 100 episodes (3 to 4 days)

No new runs, no model calls, no interface change. It reads logs only and changes no P2.2 code, so the
paper's confirmatory episodes stay valid for the paper's tests. The offline rebuild written here is also
what the paper's soundness audit (H4) needs, so the two should share it.

- `src/capture/retro.py`: for every episode of the full run, rebuild the scene offline and replay the
  recorded states. `rec/free_body_motion.npz` holds every free body's pose and velocity and every mechanism
  joint at each control step; `rec/telemetry.jsonl` holds the arm joints every second step; `events.jsonl`
  holds every segment and its result.
- For every gripper close, release and push or turn: the true offset between the hand and the object or part
  in the hand frame, and the true outcome (object follows the hand for ≥ 2 cm; part joint progresses;
  object ends in the goal region).
- Kinds are assigned from what physically happened next (analysis only; the VLM did not declare them).
- Make the P2.2 scorer self-contained under `scripts/` (it imports from run folders that were deleted).

**Gate G0 (go or no-go on the premise).** For `pick`, which has the most samples: success falls with the
offset along the closing axis, and the offset at 50 % success is within a factor of 2 of the analytic value
(opening − width) / 2. If success does not depend on the offset, stop and report: the premise fails where it
should be easiest to see.

### M1. Test rig and sweeps (about 1 week)

A test bench. Its results score the system and feed nothing back into it.

- `src/capture/rig.py`: run the frozen P2.2 contact code (`V3Motion.execute`) on `StageSim` layouts with a
  scripted source of segments in place of the VLM, restoring a snapshot between trials. First attempt: the
  full harness with a stub model and a stub segmenter. Fallback: a light shim like `eval_stroke.Hand`.
- `src/capture/families.py`: the five kinds with exact success and forbidden-contact predicates (from
  `contact_contracts.CONTACT_GOALS`, `StageSim.part_travel`, `robot_contacts`, and the relative-object
  predicates of the GCP environments).
- Plan templates: run P2.2 once on the dev tasks (30 tasks, also the baseline for G2 and G3), cut out the
  VLM's contact episodes, express them in the true anchor frame.
- `src/capture/sweep.py`: kind × geometry instance (procedural drawers, doors, knobs, panels, cavities,
  overhang bins, table objects, plus the unseen fixtures; about 40 per kind) × template × 300 injected errors
  (box ±4 cm, ±20°, half of them within ±1.5 cm, ±8°). Records success, forbidden contact, time.
- The analytic capture of 3.4 is written and frozen before the sweep is looked at.

Size: about 100 thousand trials, around one hour per full sweep on about 128 processes (my estimate from
14 ms per control step).

**Gate G1 (P1).** Every trial is a test, since nothing was fitted: AUROC ≥ 0.75 and the pooled
success-against-ratio curve as in P1. If it fails for some kinds, the loop stays off for those kinds, which
then run exactly as in P2.2, and the miss is reported. If it fails for every kind, drop the budget loop and
keep anchors and look-ahead ends, which do not depend on the ratio.

### M2. Anchors at parity (about 1 week)

- `src/atrace/v4_protocol.py` (schema and prompt copy with `anchor`), `src/atrace/anchor.py`,
  `src/atrace/v4_capture.py` (subclass of `V3Motion` and a copy of `run_v3_trace`), the log of 3.7.
- Flag `--placement v4_capture --capture-parts anchor[,lookahead,budget,touch]`.
- All run-time code is in `src/atrace`, which the build hash already covers. There are no weight files.

**Gate G2.** Dev tasks, one start each, same VLM setting, paired with the P2.2 dev run:
- success not lower by more than 2 of 30;
- an anchor declared on ≥ 80 % of contact episodes;
- report the distribution of the believed-to-measured shift (the first run-time measurement of the VLM's
  metric error) and the change in `measure` calls.

### M3. Analytic capture, look-ahead ends and the budget loop (1.5 to 2 weeks)

- `src/atrace/capture_geom.py` (3.4), `src/atrace/budget.py` (3.5), the look-ahead term in the TRACE end
  ranking (3.6), the guarded touch, the `budget_open` report.

**Gates G3.**
- G3a (P3): four arms on 400 identical starts per kind in the rig.
- G3b (P2): 400 paired starts per kind.
- G3c (system, dev): 30 tasks × 3 starts, paired with P2.2: calls −25 %, wall time −15 %, success not lower.

If G3c fails while G3a and G3b pass, the loop works in isolation but not inside the system; look at where
the VLM and the loop disagree before going on.

### M4. Final evaluation (2 to 3 weeks)

- Freeze the build and the success rule before anything is run.
- Sealed Libero10-Collision episodes, once, `v4_capture` and P2.2 both run fresh (D3). This is P4.
- The LIBERO-90 held-out tasks that are still sealed, 3 starts each.
- One external benchmark: SafeLIBERO, which has published numbers for trained and zero-shot systems.
- P1 once more on the closed-loop logs of these runs, with the ratios the system itself computed.
- Ablation: parts switched off one at a time (anchors only; + look-ahead; + budget loop with look; + touch).
- Real robot: a capture-range measurement for two kinds (known entry offsets, ≥ 20 trials per level),
  compared with the analytic value, and three tasks × 10 trials (D5).

---

## 5. Evaluation rules (fixed for every gate)

**Sets.**

| Set | Content | Use |
|---|---|---|
| Procedural | generators in `scenes.py`, `ucs_scenes.py`, `gcp_env.py` | rig tests only |
| Unseen fixtures | `short_cabinet`, `short_fridge`, `slide_cabinet`, `window`, `faucet`, `basin_faucet` | rig tests only |
| Dev tasks | 20 LIBERO-90 tasks in KITCHEN_SCENE1, KITCHEN_SCENE10, LIVING_ROOM_SCENE3, STUDY_SCENE2, plus the 10 LIBERO-goal tasks | development, gates G2 and G3c |
| Held-out scenes | LIBERO-90 tasks in KITCHEN_SCENE2, 5, 7, 9, LIVING_ROOM_SCENE4, STUDY_SCENE3, 4 that no version has run | M4 only |
| Libero10-Collision, existing 100 | all seen by now; M0 analyses them; 75 of them are the paper's confirmatory set for P2.2 | regression only for `v4_capture` |
| Sealed | new Libero10-Collision episodes (the paper's protocol already plans fresh drawer, microwave and plate episodes; these must be a separate draw), SafeLIBERO | M4 only |

Development on the dev tasks can still shape design choices, as it did for P2.2's constants. That is the
only way object data touches the system, and it is why the final numbers come from sealed sets.

**Counting.**
- The number of starts is fixed before a run; none is skipped; success is unconditional, with a 95 % Wilson
  interval.
- Comparisons are paired on identical starts.
- Success is LIBERO's rule at any control step, as you defined it; the 10-step hold is reported beside it.
  The rule is frozen with the build.
- Collisions by your rule and by the benchmark monitor.
- Caps: 600 s wall time and 50 model calls. Successes within 200 s are also reported.
- VLM setting: `gpt-6.2-astra`, effort high, for every system in a comparison.
- Tests: paired exact sign test, one-sided, α = 0.05, Holm-corrected over the primary comparisons
  (P1 to P4). A comparison that does not reject is reported as undecided.

**Controls.**
- Anchor shuffle: apply another episode's shift. It must hurt.
- Ratio shuffle: assign each trial another trial's ratio. AUROC must fall to chance.
- "Probe, ignore the reading" (arm 3 of P3).

**What proves the result besides the two of us.**
- Thresholds written in this file before the runs.
- A sealed set whose seeds the developer never sees.
- An external benchmark with other groups' numbers.
- The real robot.
- If the paper goes through RSS Stage 1, the Extension Charter fixes the experiments from outside.
- `capture_log.jsonl` released with the paper, so the ratio can be recomputed by others.

---

## 6. Schedule and compute

| Weeks (my estimate) | Work |
|---|---|
| 1 | M0; M2 started in parallel (they do not depend on each other) |
| 2 | M1; M2 finished |
| 3 to 4 | M3 |
| 5 to 7 | M4 |

RSS dates: Stage 1 due 2026-12-04, Stage-1 decision 2027-02-05, Extension Charter 2027-02-26, Stage 2 due
2027-04-16.

**Compute.** Rig sweeps on CPU processes (up to about 240). Harness runs on GPUs 0 to 3: the P2.2 full run
did its 75 new episodes in about 45 minutes with 8 workers, two per GPU. No training runs.

**Model calls (my estimate).** P2.2 used 1,420 calls for 100 episodes. Dev runs for templates and gates:
about 4,000. Final evaluation with both systems on 100 sealed episodes, held-out tasks and a SafeLIBERO
subset: about 8,000 to 10,000. Total about 13,000 (D4).

---

## 7. Risks and fallbacks

| Risk | Sign | Fallback |
|---|---|---|
| Metric error is not what limits contact | G0 fails, or the sweep shows success flat in injected error | Report it. Keep anchors and look-ahead ends; move effort to the VLM's contact strategy. |
| First-order geometry is too crude | The sweep shows success falling with error but G1 misses | Loop off for the kinds that miss; report measured against analytic capture as the finding. |
| The analytic capture is too conservative | Many probes on contacts that would have succeeded; G3c time target missed | Probe only on axes without a guarded stop; lower the action cap. |
| The budget stays open and nothing local closes it | Frequent `budget_open` reports for some kind | That kind is reported as a measured limit of the zero-shot system. A learned policy would go there; it is out of scope here. |
| The VLM points at the wrong feature | Large shifts with failures; wrong-face share as in fact 4 | Hypothesis actions in the loop; the VLM's checkpoint stays the judge of outcomes. |
| The rig cannot run the P2.2 contact code outside the full harness | First days of M1 | The light shim; in the worst case sweeps through the full harness with a stub model, slower. |
| The loop turns into a rule chain | Growing list of special cases in `budget.py` | Hold to "ratio below 1" and the action table of 3.5; a case the table cannot express is reported, not patched. |
| Touches disturb objects | Objects displaced in G3a | Touch only fixtures and supports; lower the touch force stop. |
| Anchors change the VLM's behaviour for the worse | G2 fails | Anchor optional per segment; fall back to P2.2 behaviour when it is null. |
| The real arm has no wrist force sensor | Hardware (D5) | `gcp.JointTorqueObserver` for the force stops, or add a sensor; measure its dead band first. |
| Someone has published the capture idea for VLM agents | Prior-art check (section 11) | Narrow the claim to the measurements and the loop. |

---

## 8. Decisions for you

| # | Decision | My recommendation |
|---|---|---|
| D1 | Flag name and that `v3_trace` stays untouched | `--placement v4_capture`; yes |
| D2 | The `anchor` field and the prompt paragraph of 3.2 | Approve or rewrite the paragraph before M2 |
| D3 | Sealed test: new Libero10-Collision episodes (who generates them), and SafeLIBERO as the external benchmark | 10 new episodes per task from seeds I do not see; SafeLIBERO yes |
| D4 | Model-call budget of about 13,000 | Yes, spent mostly in M4 |
| D5 | Real robot: which arm and force sensing, and when | Measure capture ranges on the real arm early (cheap, no VLM needed); full tasks in M4 |
| D6 | The `budget_open` report before a contact whose budget stays open | On by default, tested by ablation |
| D7 | Whether the RSS Stage-1 text mentions this plan | Leave H1 to H5 as they are two days before the deadline. At most one sentence in the outlook saying the tolerance will be computed as a capture region. |
| D8 | Order against the paper's own experiments (H1 to H5 on P2.2) | Build the offline rebuild once and use it for both the paper's audit and M0; the paper's switches and noise injection run on the frozen P2.2 build, so they do not wait for this plan |

M0 needs none of these and can start at once.

---

## 9. Code map

**New, run time (`src/atrace`, covered by the build hash).**

| File | Content | Milestone |
|---|---|---|
| `v4_protocol.py` | schema and prompt with `anchor` | M2 |
| `anchor.py` | lift, refine, touch, track, re-anchoring of targets | M2 |
| `v4_capture.py` | executor and VLM loop for the new mode | M2 |
| `capture_geom.py` | analytic capture and the error bound | M3 |
| `budget.py` | the loop and the `budget_open` report | M3 |

**New, offline tests (`src/capture`, `scripts`).**

| File | Content | Milestone |
|---|---|---|
| `src/capture/retro.py` | offline rebuild of recorded episodes, offsets and outcomes | M0 |
| `scripts/score_run.py` | self-contained copy of the P2.2 scorer | M0 |
| `src/capture/rig.py`, `families.py`, `sweep.py`, `report.py` | rig, predicates, sweeps, tables and plots | M1 |
| `tests/test_anchor.py`, `test_budget.py`, `test_capture_rig.py` | unit tests | with each |

**Reused.**

| Existing | Used for |
|---|---|
| `src/atrace/v3_trace.py` (`V3Motion`), `v3_measure.py` | base contact law, pixel lifting |
| `src/contact_contracts.py` | the five kinds and their goals |
| `src/atrace/gcp_tracking.py` (`ReferenceDepthTracker`) | anchor refinement and tracking |
| `src/atrace/ucs.py` (`WholeStrokeSampler`) | look-ahead end ranking |
| `src/atrace/gcp.py` (`JointTorqueObserver`) | a real arm without wrist force |
| `src/lrl_train/sim.py` (`StageSim`), `scenes.py`, `ucs_scenes.py`, `gcp_env.py` | the rig and its geometry |
| `scripts/run_episode.py --suite --stage-truth`, `scripts/stage_truth.py`, `suites/` | dev tasks with truth labels |

---

## 10. Out of scope

- **Anything fitted to a set of objects:** capture tables from simulation as a run-time input, a learned
  capture model, fitted error quantiles, learned contact policies. They were in the first draft of this plan
  and were removed to keep the system zero-shot.
- Changes to the TRACE planner beyond the end ranking of 3.6.
- Contact poses authored by code (rule R2).
- Bimanual, dynamic, deformable or fluid tasks.
- Faster VLM calls; the plan reduces their number, not their duration.

---

## 11. Not checked

- **The rig.** Whether `V3Motion` runs on `StageSim` without the full harness. It reads many harness
  attributes (map, checker, controller model, recorder hooks).
- **Offline rebuild for M0.** I confirmed what the recordings contain. I did not rebuild an episode. The
  P2.2 scorer did rebuild end states for all 104 episodes, so the scene loading exists.
- **The tracker.** `ReferenceDepthTracker` was written for GCP; its fit for anchor refinement is assumed.
- **Feature extents.** That a single pixel plus the local patch gives the feature's width and depth well
  enough for the formulas of 3.4. Thin handles and cluttered rims may need the text-queried mask P2.2
  already uses.
- **The sealed set.** The paper's protocol says fresh episodes will be generated; I did not run the
  Libero10-Collision generator. Which LIBERO-90 held-out tasks are still unseen is also open.
  `v3_trace` development ran `KITCHEN_SCENE7_open_the_microwave`, which is in a held-out scene.
- **SafeLIBERO.** Availability and whether it loads in this harness.
- **Prior art.** The 2026-12-02 search covered typed transit and contact. It did not look for capture
  regions in VLM agents. Closest known neighbours: Whitney's part-mating theory, preimages (Lozano-Pérez,
  Mason, Taylor 1984), belief-space planning.
- **The real arm.** Which robot, which sensors, when.
- **Every time and cost figure** in this file is an estimate.
