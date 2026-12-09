# Why the threshold-tightening results look like "no adaptation"

Investigation of the S0 threshold ablation (`figures_legacy/threshold_*`, `experiments/results.csv`,
`experiments/analysis/threshold_*.txt`), 2026-12-04.

## Verdict

The pipeline is sound: the overrides took effect and every cell was scored against the
thresholds it claims. The results are what this exemplar, reward table and metric produce.
Three properties of the setup decide the outcome before any learning happens:

1. **RDMSim is memoryless given the action.** Each step's monitorables are a fresh draw
   that depends only on the topology chosen. No policy can beat the better fixed action on
   any per-step rate, and every arm's rates are fixed by one number, its RT share.
2. **The reward table asks for always-MST.** Solved exactly against the true dynamics, the
   reward-optimal policy is always-MST at every f (RT share 0.000 to 0.111). The table also
   barely changes as thresholds tighten, so tightening gives the planner almost nothing new
   to react to.
3. **The metric differs from DeltaIoT's.** The DeltaIoT ABL4 judged *mean* MEC/RPL against
   the threshold. Here the main metric is the *per-step* satisfaction rate. On the mean
   criterion, no policy at all can satisfy all three NFRs for f ≤ 0.854. That covers half of
   the factors run.

So most of what looks anomalous is a property of the setup, not a bug. Section 5 lists what
could be changed and what each change would buy.

---

## 1. What was checked and is correct

| Check | Evidence | Result |
|---|---|---|
| `-Dthresholds` reached the JVM | `thr_links/thr_bw/thr_ttw` in results.csv: 105→131.25, 3600→2880, 2700→2160 | ✔ |
| Satisfaction was scored at the tightened thresholds | `threshold_mixture.txt`: fixed_mst and fixed_rt reproduce the analytic per-action rates at every f, worst residual 0.015 (seed noise ≈ 0.01–0.03) | ✔ |
| Thresholds were constant within each run | `ThresholdOverride.assertUnchanged` runs every step; no run aborted | ✔ |
| The f = 1 cells (reused from the main grid) match the new cells | The static arm takes the identical action sequence at every f (RT share 0.091, mean links 108.578 at all six levels), so the same binary and CRN stream produced both | ✔ |
| Every arm lies on the MST–RT mixture line | All residuals ≤ 0.015 | ✔ (this is also the root cause; see §2.1) |

---

## 2. The components that produce the result

### 2.1 The environment has no state to adapt to

`generateMonitorables` draws `raw_links ~ U[24,174]` under MST and `U[150,249]` under RT,
then sets bandwidth = links × U{20..30} and time-to-write = links × U{10..20}. Nothing
carries over between steps, so `P(s'|s,a) = P(s'|a)` (docs/ABLATION.md §1 already records
this).

Consequences:

- Every per-step rate, including joint satisfaction, is
  `(1−ρ)·rate_MST + ρ·rate_RT`, where ρ is the RT share. *When* an arm chooses RT has no
  effect on outcomes; only *how often* it does matters.
- The joint ceiling is therefore always-MST: 0.255 at f = 1, 0.168 / 0.091 / 0.035 / 0.018 /
  0.007 as f tightens. No adaptive method can exceed it. The learners all sit on it because
  they all converge to RT share ≈ 0–0.1.
- "Pareto front" comparisons between arms carry no information. Every arm is on the same
  line, so none can dominate another; they differ only in where they sit on it.

### 2.2 MON1 conflicts with MON2 and MON3 through one variable

Active links drive all three NFRs. More links satisfies MON1 but raises bandwidth and
write time. RT satisfies MON1 on 100% of steps but MON2 on only 7% (f = 1). MST satisfies
MON2 on 81% and MON3 on 93%, but MON1 on only 46%, because the 105-link threshold sits near
the middle of MST's 24–174 range. Choosing MST therefore means accepting MON1 failure on
about half the steps.

### 2.3 The reward table does not encode NFR satisfaction, and ignores the thresholds

`domains/RDM.POMDP` (states: index = 4·[MC fail] + 2·[MR fail] + [MP fail]):

| State | S1 all ok | S2 MP✗ | S3 MR✗ | S4 MR,MP✗ | S5 MC✗ | S6 MC,MP✗ | S7 MC,MR✗ | S8 all✗ |
|---|---|---|---|---|---|---|---|---|
| R(·, MST) | 39 | 40 | 38 | 16 | **43** | 28 | 13 | 1 |
| R(·, RT) | **43** | 31 | 28 | 26 | 28 | 16 | 23 | 11 |

- **It is not monotone in satisfaction.** S5 (bandwidth violated) pays MST 43, more than
  S1 (all satisfied) pays MST (39). V(S5) = V(S1) = 43. The planner has no reason to aim for S1
  specifically.
- **It scores the current state, which the previous action caused.** R(s,a) reads as
  "appropriate corrective action in state s", which only makes sense when the state persists.
  In RDMSim the next state is a fresh draw, so this immediate term is a per-state bias that
  has no effect on outcomes.
- **Tightening barely changes it.** Under MST, tightening mostly converts S1 outcomes
  (39) into S3 outcomes (38). The expected reward of always-MST falls only from 38.5 to 33.9
  between f = 1 and f = 0.8, and it stays far above always-RT (21.8 → 17.8).

Solving the true MDP (dynamics from `experiments/truth.py`, this reward table, γ = 0.9):

| f | Q(MST) − Q(RT) per state, S1…S8 | Optimal RT share | Optimal joint |
|---|---|---|---|
| 1.0 | **0.0**, 13, 14, −6, 19, 16, −6, −6 | 0.000 | 0.255 |
| 0.95 | 0.7, 14, 15, −5, 20, 17, −5, −5 | 0.000 | 0.168 |
| 0.9 | 1.1, 14, 15, −5, 20, 17, −5, −5 | 0.008 | 0.090 |
| 0.85 | 0.9, 14, 15, −5, 20, 17, −5, −5 | 0.044 | 0.034 |
| 0.825 | 0.5, 14, 15, −6, 20, 17, −6, −6 | 0.073 | 0.017 |
| 0.8 | −0.1, 13, 14, −6, 19, 16, −6, −6 | 0.111 | 0.006 |

The reward-optimal policy is always-MST, except for RT in S4/S7/S8, states MST rarely
produces. Two details explain the shape of the RT-share figure:

- **In S1 the choice is a near-exact tie at f = 1** (Q-gap 0.02): the 4-point immediate
  bonus for RT cancels MST's 4-point future advantage. Any error in the learned model
  tips S1 towards RT.
- **As f tightens, S1 disappears and S4/S7/S8 appear**, where the table prefers RT.

The per-step logs confirm this. RT is chosen almost only in those states (5 seeds pooled):

| | RT rate in S1 | S3 | S4 | S7 | S8 |
|---|---|---|---|---|---|
| CC λ=0, f = 1 | **0.39** | 0.03 | – | – | – |
| MIP λ=0, f = 1 | 0.06 | 0.00 | – | – | – |
| Bayes λ=0, f = 1 | 0.03 | 0.00 | – | – | – |
| CC λ=0, f = 0.8 | 0.48 | 0.01 | **1.00** | 0.66 | 0.22 |
| MIP λ=0, f = 0.8 | 0.14 | 0.00 | 0.89 | 0.21 | 0.08 |
| Bayes λ=0, f = 0.8 | 0.05 | 0.00 | 0.13 | 0.03 | 0.03 |

This produces the U-shape in `threshold_response/rt_share`. RT share starts high because
of the S1 tie, falls as S1 vanishes (f = 0.9–0.85), then rises as S4/S7/S8 appear. The
agents are adapting, but to the reward table's per-state preferences, which have no effect
on NFR outcomes in this environment.

### 2.4 The observations do not move with the thresholds

`POMDP.getObservation` bins each monitorable into thirds of capacity: links 100/200,
bandwidth 3000/6000, write time 2000/4000. These cut points are fixed. Within the
100–200 bin the planner cannot see whether MON1 is met at 105 or at 131. Thresholds reach
the learners only through the state label used in the Dirichlet counts.

As a result, the static arm (frozen model) behaves identically at every f. That is
correct, but it means static is a constant reference line in every threshold figure, not
a competitor.

### 2.5 How each learner's model behaves on a stationary stream

- **The update is state-agnostic.** `updateTransitionBelief` adds +1 to
  `[every s][a][s']` because the current state is uncertain. This is inherited unchanged
  from the DeltaIoT connector (`DeltaIOTConnector.java:581`). The learned model therefore
  converges to `P(s'|a)` for every s. That happens to be the truth in RDMSim, but the model
  cannot represent state-dependent dynamics.
- **CC never settles.** mean γ ≈ 0.39 at every f, so CC forgets about 40% of its model every
  step. Its model stays close to the flat reset prior, which is enough noise to flip the S1
  tie. CC's higher RT share, and its higher MON1, comes from this noise. It is not better
  adaptation.
- **MIP:** γ ≈ 0.09–0.12. **Bayes:** γ = 0. Both learn a sharp model and resolve the S1 tie
  towards MST, which leaves them nearly on always-MST.
- **S0 has no deviation, and no RDMSim scenario changes during a run.** The deviation
  ranges are fixed for the whole run. The surprise machinery, which is SMiLe's whole
  advantage in DeltaIoT, has no change to detect.

### 2.6 λ = 2 is near-greedy for the learning arms

The learning arms' mean |Q-gap| is about 7–11, so at λ = 2 the softmax gives
P(worse action) ≈ 1/(1+e^{gap/λ}) < 1% in most states. Only static (gap ≈ 0.6–1.1) mixes
substantially at λ = 2 (RT share 0.387). Most λ = 2 − λ = 0 differences for the learners are
therefore within ±0.01 (`threshold_paired/lambda_*`). λ = 2 was chosen from the static arm's
elbow, not the learners'. The DeltaIoT ABL4 also fixed λ (at 1.0), on a reward scale of 0–90
with a different Q-gap.

### 2.7 Per-step rate vs mean criterion

The DeltaIoT paper's Table VI says that MIP satisfies both NFRs at level 17/0.17 because
`mean_MEC ≈ 16.3 < 17` and `mean_RPL ≈ 14.6% < 17%`. That is a **mean** criterion. The rate
figures here use a **per-step** criterion. `figures_legacy/bars/MON1` plots the mean, which is why
it seems to contradict the rate figures.

On the mean criterion RDMSim does have a non-trivial answer. All three NFRs hold on average
only if the RT share lies inside a band (ρ ≥ (L − 99.5)/99.4 for MON1, and
ρ ≤ (B − 2483)/2498 for MON2, which is the binding upper limit):

| f | MON1 ≥ | MON2 ≤ | Feasible RT share | Arms meeting all three on the mean |
|---|---|---|---|---|
| 1.0 | 105.0 | 3600 | [0.055, 0.447] | static λ0/λ2, CC λ0/λ2, BF λ0/λ2 |
| 0.95 | 110.5 | 3420 | [0.110, 0.375] | none (CC 0.055–0.068, static λ2 0.387) |
| 0.9 | 116.7 | 3240 | [0.172, 0.303] | none |
| 0.85 | 123.5 | 3060 | **empty** | infeasible for any policy |
| 0.825 | 127.3 | 2970 | **empty** | infeasible for any policy |
| 0.8 | 131.2 | 2880 | **empty** | infeasible for any policy |

The band closes at **f ≈ 0.854**. The factors were taken from DeltaIoT's ABL4 ratios
(17/20 = 0.85, 16.5/20 = 0.825, 16/20 = 0.8). DeltaIoT could still meet those levels; RDMSim
cannot meet them with any policy.

### 2.8 Why the static arm can look better than the learning arms

The learning arms beat static at the objective the planner is actually given. Mean reward
earned per step (from the per-step logs, R(current state, action), 5 seeds, λ = 0):

| f | static | Bayes | SMiLe-MIP | SMiLe-CC | always-MST | reward-optimal (§2.3) |
|---|---|---|---|---|---|---|
| 1.0 | 38.11 | 38.41 | 38.41 | 38.28 | 38.45 | 38.48 |
| 0.9 | 36.75 | 37.74 | 37.71 | 37.64 | 37.74 | 37.76 |
| 0.8 | 33.00 | 33.98 | 34.06 | 34.14 | 33.96 | 34.53 |

Learning closes the gap to the reward optimum, and the gap over static widens as f tightens.
But the reward optimum is close to always-MST, and always-MST averages 99.5 links, below the
105-link MON1 threshold. The better an arm learns, the closer it gets to a policy that fails
MON1 on the time-average criterion.

Static plans on the MR-POMDP++ expert prior, which is wrong about RDMSim. Its Q-values are
therefore nearly tied (mean |Q-gap| 0.57 against about 9 for the learners), and it picks RT on
9.1% of steps. That mistake lifts its mean links to 108.6, just over 105, which is why it
passes MON1. On the per-step joint rate it is worse than the learners (0.242 vs 0.258).

In DeltaIoT the reward table (all-ok 87/90, the wrong action 30, both NFRs failed 0) agrees
with the NFR verdict, so a better-learned model earns more reward *and* satisfies more NFRs.
Here the two disagree. Note too that DeltaIoT had no frozen-model arm. Its baseline "None" was
plain Bayesian updating from a flat prior, which corresponds to our Bayes arm, not to static.

---

## 3. The three observations, answered

**"At f = 1, MIP does not satisfy MON1 at λ = 0."** MIP's RT share is 1.5%, so its MON1 rate
(0.476) is always-MST's (0.463) plus 1.5% of RT's advantage. Its mean of 101 links falls
short of the 105 threshold. This is the reward-optimal behaviour (§2.3). MON1 can only be
bought with RT steps, and RT steps cost MON2 and MON3.

**"At λ = 2, SMiLe-CC is on the front, not MIP."** All arms are on the same mixture line
(§2.1). CC sits further along it towards RT because its constant forgetting (γ ≈ 0.39)
keeps flipping the S1 tie (§2.5). On the mean criterion this happens to put CC inside the
feasible band at f = 1 and MIP outside it (§2.7). That is an accident of CC's noise. The
reward does not ask for it.

**"At f = 0.95 every method fails all MONs, though barely tightened."** f = 0.95 already
moves every threshold by 5%, which removes a third of always-MST's joint satisfaction
(0.255 → 0.168). No method meets all three on a per-step basis even at f = 1, because the
ceiling is 0.255. On the mean criterion, f = 0.95 needs RT share ≥ 0.11. CC's share drops
to 0.055 there, because tightening removes the S1 tie states where its RT choices came
from. Nothing else reaches the band.

---

## 4. Why DeltaIoT behaved differently

| | DeltaIoT (ACSOS repo) | RDMSim (this repo) |
|---|---|---|
| Actions | DTP / ITP: change a link's transmission power by ±1 (`DeltaIOTConnector.performDTP/ITP`), so the effect persists | MST / RT: set the topology; the outcome is redrawn fresh each step |
| State carries over | Yes, so the current state predicts the next and state-reactive control has value | No, `P(s'|s,a) = P(s'|a)` |
| Reward | 4 states; all-ok 90/87, both-fail 0/0, corrective action 80/50 vs 30. Monotone in satisfaction | 8 states; all-ok 39/43, single-fail up to 43. Not monotone |
| Success criterion | mean/median MEC, RPL vs threshold | per-step satisfaction rate (main figures) |
| Tightening range vs feasibility | 0.75–0.85 still feasible for a good controller | mean-feasible only for f > 0.854 |
| Non-stationarity for SMiLe | link failures, p_c ablation | none within a run |
| λ in ABL4 | fixed at 1.0 | {0, 2}, near-greedy for the learning arms |

In DeltaIoT, tightening narrows a feasible region that only a state-tracking controller can
stay inside, so the methods separate. In RDMSim the best per-step policy is a constant, and
the best mean policy is a constant mixing ratio. Neither depends on tracking state, so the
methods cannot separate on this axis.

---

## 5. Addressable, or an observation?

**Already correct:** the harness, the threshold override, the CRN pairing and the f = 1
reuse. No rerun is needed to fix a bug.

**Structural to RDMSim, and reportable as findings:**
- With a memoryless environment, adaptation reduces to choosing an RT share. The
  joint-rate ceiling is always-MST, and the learners reach it.
- Tightening below f ≈ 0.854 makes the NFRs jointly infeasible on the mean for every policy.

**Within our control, if a study that discriminates between methods is wanted:**

| Option | What it changes | Cost | Expected effect |
|---|---|---|---|
| A. Judge on the time average (done for the violins, §6.1) | Add the §2.7 band to the threshold response figures too, computed from existing results.csv | No rerun | Matches DeltaIoT's criterion. Shows CC/BF/static meeting all three at f = 1 and none beyond. Honest, but the cause is CC's noise, not its design |
| B. Restrict f to the feasible range | e.g. f ∈ {1, 0.98, 0.96, 0.94, 0.92, 0.90} | ~3 h rerun | Separates arms on the mean criterion while a feasible band still exists |
| C. Satisfaction-aligned reward | e.g. a monotone R(s) as in DeltaIoT (all-ok ≫ one fail ≫ all fail), or a reward on the next state | Edit RDM.POMDP, rerun the grid | Removes the S1 tie and the arbitrary per-state RT bias. Under memoryless dynamics the optimum is still a single constant action, so this cleans the results but does not make adaptation matter |
| D. Add temporal structure | A scenario that switches mid-run (e.g. a deviation onset at t = 500), or a persistent topology effect | New ScenarioOverride / CRNStream code; the paper's framing changes | The only change that gives SMiLe/MIP something to detect, and that could reproduce the DeltaIoT-type separation |
| E. λ matched to the learners' Q-gap | e.g. λ ∈ {0, 5, 10} | Rerun | λ becomes a real treatment for the learning arms. It still only moves ρ along the mixture line |

---

## 6. Facts from the source papers

Sources: the RDMSim exemplar paper (Samin et al., arXiv 2105.01978) and the MR-POMDP++
paper (Samin, Garcia Paucar, Bencomo, Sawyer, *Towards Priority-Awareness in Autonomous
Intelligent Systems*, SAC '21, doi 10.1145/3412841.3442007). MR-POMDP++ was the
decision-maker originally applied to RDMSim.

### 6.1 NFRs are judged on the time average

RDMSim §IV: "bandwidth consumption should be **on average** less than or equal to 40%… the
time to write data should be **on average** less than or equal to 45%… the number of active
links should be **on average** greater than or equal to 35%". MR-POMDP++ also reports
*average* satisfaction levels over the run. The DeltaIoT paper judged mean and median
MEC/RPL the same way.

**Evaluation rule from now on:** a run satisfies an NFR if its time average over all
timesteps meets the threshold. The per-step satisfaction rate is a secondary,
distributional measure. The violins (`figures_legacy/violins`, `figures_legacy/threshold_violins`) now
label each arm with the mean of its per-run averages, ✓/✗ against the threshold, and how
many runs' own averages meet it. The per-step rate is kept only in the hover text.

### 6.2 Our model is MR-POMDP++'s model

| Component | Ours (`domains/RDM.POMDP`) | MR-POMDP++ (SAC '21) |
|---|---|---|
| States | 8, index = 4·[MC✗] + 2·[MR✗] + [MP✗] | Table 1, same order |
| Prior transitions | factored product of per-NFR conditional tables | Table 3: P(MC′=T \| state, action) reproduced exactly for all 16 rows; MR and MP tables are on their gitlab |
| Reward | 8×2 single table | Table 2: a 3-vector per (s, a), scalarised by weights from Optimistic Linear Support |

**Our single reward is an inconsistent slice of their vector.** The MST row is exactly the
R_MR column. The RT row takes S1 from R_MR (43), S2 from R_MP (31), and S3–S8 from R_MC.
The three columns never differ by more than 2 points in any (s, a), so collapsing to a single
reward loses almost none of MR-POMDP++'s design. That supports the decision not to use the
multi-reward machinery.

A consistent scalarisation (equal weights) is:

| | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 |
|---|---|---|---|---|---|---|---|---|
| MST | 39.39 | 40.00 | 38.50 | 16.00 | 43.50 | 28.00 | 13.50 | 1.33 |
| RT | 41.67 | 32.00 | 28.00 | 26.00 | 28.00 | 16.00 | 23.00 | 11.00 |

The one material difference is S1 RT: 43 now, 41.67 here. That 1.33-point drop turns the S1
near-tie (§2.3, Q-gap 0.02) into a 1.35-point preference for MST. It would remove most of
SMiLe-CC's RT choices at f = 1, so the paper should state which table is used.

### 6.3 MR-POMDP++'s own behaviour and results on RDM

- **Topology choice:** OLSAR chose MST 95.2% of the time under stable conditions and 99.8%
  under detrimental ones; DESPOT chose MST 92.9% (SAC '21 Figs. 4–5). Our learners' MST share
  of 85–99% matches this. **Near-constant MST is the published reference behaviour on RDM,
  not an anomaly of our setup.**
- **What their satisfaction numbers measure:** the SLAs are on *belief* probabilities:
  P(MC=True) ≥ 0.70, P(MR=True) ≥ 0.85, P(MP=True) ≥ 0.75. The reported averages are
  0.873 / 0.907 / 0.875 (stable) and 0.876 / 0.904 / 0.881 (detrimental).
- **Our static arm reproduces those numbers.** It plans on their expert model and never learns.
  Its mean belief probabilities are MC 0.885, MR 0.873, MP 0.875 at λ = 0, so it passes their
  SLAs at every f. Yet its *measured* MR is 0.52 at f = 1. The learning arms correct the model
  towards the measured dynamics, so their MR belief falls to about 0.47, and every learning arm
  fails the belief SLA. **A belief-based SLA rewards an uncalibrated expert model.** We should
  not adopt it; evaluate on measured monitorables (§6.1). The paper should also say that
  MR-POMDP++'s published satisfaction levels are belief values, not measured outcomes.
- **Their environment:** disturbances deviated the *transition probabilities* by up to 12% for
  5–15 random timesteps (the 9–12 deviation ranges in configuration.json carry this over). Under
  those expert transition tables the state persists slightly (P(MC′=T) is 0.90 from MC=T and 0.85
  from MC=F under MST). RDMSim's monitorable generator, which our harness uses as ground truth,
  has no such persistence (§2.1). `RDMTransitionProb`, which implements their perturbation, is
  still in the repo but unused by the planner.

Two recommendations:
- **For the paper:** report the threshold study as an observation (A, plus the §2.1–2.3
  explanation), and state the contrast with DeltaIoT explicitly. Persistent state and a
  monotone reward are what make tightening discriminate between methods.
- **To reproduce the DeltaIoT finding:** only D can do that. C alone cannot, though C is
  worth doing alongside D.

## 7. Joint-satisfaction reward

The decision taken after §2.3: keep one scalar R(s,a) over the same 8 per-step MON states.
The states stay Markov, each judged off the previous timestep as in DeltaIoT. Time averages
are used only in the analysis. What changes is that the reward is built for meeting all three
NFRs at once.

### 7.1 The table

It follows the structure of DeltaIoT's Table I:
- All three met: high for both actions, with a slight edge for MST, the cheaper action.
- One NFR failing: the action that corrects it gets 70 and the other gets 20. RT corrects
  MR (links); MST corrects MC (bandwidth) and MP (time to write).
- Two failing: 40/0 where one action corrects both, 30/30 where they conflict.
- All three failing: 0.

| State | MON status | MST | RT |
|---|---|---|---|
| S1 | all met | 100 | 90 |
| S2 | MP✗ | 70 | 20 |
| S3 | MR✗ | 20 | 70 |
| S4 | MR✗ MP✗ (conflict; unreachable on these distributions) | 30 | 30 |
| S5 | MC✗ | 70 | 20 |
| S6 | MC✗ MP✗ | 40 | 0 |
| S7 | MC✗ MR✗ (conflict; unreachable) | 30 | 30 |
| S8 | all✗ | 0 | 0 |

Where the files are:
- The table is in `domains/RDM.POMDP`.
- The earlier table is kept unchanged in `domains/RDM_legacy.POMDP`, selected with
  `-Ddomain=RDM_legacy.POMDP` or `run_ablation.py --domain RDM_legacy.POMDP`.
- Every `runSummary.txt` records `domain` and both reward rows.
- `results.csv` has a `reward` column (`joint` / `legacy`).
- Joint cells default to `experiments/cells_joint`, `results_joint.csv` and
  `manifest_joint.json`, so they never mix with the legacy grid.

### 7.2 What it should do (exact MDP, γ = 0.9, soft value iteration)

Under memoryless dynamics the future term of Q(s,a) does not depend on s. A state-dependent
reward is therefore the only thing that can make the policy depend on the state. This table
gives a corrective controller: RT when links fail (S3), MST otherwise. Its RT share is
ρ = q/(1+q), where q = P(links fail | MST). That share is set by the environment, so it does
not move with λ.

| f | Legacy table | Joint table |
|---|---|---|
| 1 | λ=0: ρ = 0, mean links 99 → MON1 ✗ | ρ = 0.35 at every λ; time averages 134 / 3352 / 2011 → all ✓ |
| 0.95 | MON1 ✗ for λ ≤ 5 | ρ = 0.37 → all ✓ |
| 0.9 | MON1 ✗ for λ < 10 | ρ = 0.38; bandwidth average 3424 > 3240 → MON2 ✗ |
| ≤ 0.875 | MON1 ✗ | MON2 ✗ |

Two outcomes are expected, and are not defects:
- **f = 0.9 overshoot.** The corrective controller's ρ lies just above the upper edge of the
  feasible band (0.303, §2.7). Tighter thresholds make links fail more often under MST, so
  the controller plays RT more, at exactly the point where bandwidth allows less.
- **f ≤ 0.854.** No RT share meets all three averages (§2.7), so every policy must fail at
  least one.

A 200-step smoke cell (S0, f=1, SMiLe-MIP, λ=2) behaved as predicted:
- ρ = 0.385;
- RT on 96% of S3 steps and on 0–6% of the steps in every other state;
- time averages 130 / 3294 / 1969, all met.

### 7.3 Pilot results (S0, f ∈ {1, 0.9}, λ ∈ {0, 2, 10}, 5 seeds, 1000 steps)

- Source: `experiments/results_joint.csv`; the reports are in `experiments/analysis_joint/`
  and the figures in `figures/`. All 180 cells completed.
- The mixture-line check passes: the largest residual is 0.007, so the environment
  side is unchanged.

| Arm | ρ (f=1 / 0.9) | Time averages at f=1 (links / bandwidth / time to write) | Runs meeting all three averages (f=1 / f=0.9) |
|---|---|---|---|
| Bayes, SMiLe-CC/BF/MIP, every λ | 0.34–0.35 / 0.35–0.38 | 133–135 / 3325–3375 / 1998–2032 | 5/5 / 0/5 (MON2 ✗) |
| static λ=0 / λ=2 | 0.00 / 0.01 | 100 / 2483 / 1493 | 0/5 / 0/5 (MON1 ✗) |
| static λ=10 | 0.22 | 121 / 3021 / 1815 | 5/5 / 5/5 |
| fixed MST | 0 | 100 / 2483 / 1493 | 0/5 / 0/5 (MON1 ✗) |
| fixed RT | 1 | 199 / 4981 / 2995 | 0/5 / 0/5 (MON2, MON3 ✗) |
| fixed random | 0.51 | 150 / 3763 / 2254 | 0/5 / 0/5 (MON2 ✗) |

Reading:
- **Every learner matches the exact-MDP prediction**:
  - At f=1: ρ ≈ 0.34, and all three NFRs are met on average in every run.
  - At f=0.9: ρ rises to 0.35–0.38 and bandwidth averages 3355–3442, which is above 3240. This is the predicted overshoot. Time to write and links still pass.
- **λ barely matters** under this reward: ρ moves by at most 0.02 across λ. As §7.2 predicted, the corrective policy is set by the environment, not by the softmax temperature.
- **The static arm is the exception, not the rule.**
  - Its prior transition model barely ever predicts that links will fail, so at λ ≤ 2 it almost never plays RT and fails MON1.
  - At λ=10 the softmax noise pushes ρ to 0.22. That lands inside the f=0.9 feasible band [0.172, 0.303], so it is the only arm that meets all three NFRs at f=0.9.
  - This comes from exploration noise combined with a miscalibrated model. It is not a learnt behaviour, and it should not be read as static outperforming.
- **Per-step joint satisfaction is the wrong yardstick for this reward.**
  - Fixed MST has the highest per-step all-three rate (0.26 vs 0.18 for the learners), yet it fails MON1 on average.
  - The reward is built for time-average satisfaction, so the verdicts above use `joint_avg_met`.

### 7.4 Threshold study under the joint reward (S0, all six f)

- Arms: static, Bayes, SMiLe-MIP and SMiLe-CC at λ ∈ {0, 2}, plus fixed MST and fixed RT, 5 seeds each.
- The f=1 and f=0.9 cells come from the pilot.
- Source: `experiments/analysis_joint/threshold_response.txt` and `figures/threshold_response/`.

Every verdict below uses the run's time average (mean over all timesteps) against the threshold. Since this run, all reports and figures judge that way. The per-step rates stay in the CSV as raw data only.

| f | Links threshold / learners' mean | Bandwidth threshold / learners' mean | Time-to-write threshold / learners' mean | Learner runs meeting all three | RT shares that can meet all three |
|---|---|---|---|---|---|
| 1 | 105 / 133 ✓ | 3600 / 3325–3334 ✓ | 2700 / 1999–2003 ✓ | 40/40 | 0.060–0.448 |
| 0.95 | 110.5 / 134–137 ✓ | 3420 / 3341–3428 | 2565 / 2009–2054 ✓ | 36/40 (Bayes 3/5 per λ) | 0.115–0.376 |
| 0.9 | 116.7 / 134–138 ✓ | 3240 / 3359–3442 ✗ | 2430 / 2017–2063 ✓ | 0/40 | 0.176–0.304 |
| 0.85 | 123.5 / 135–139 ✓ | 3060 / 3388–3471 ✗ | 2295 / 2032–2083 ✓ | 0/40 | none |
| 0.825 | 127.3 / 135–139 ✓ | 2970 / 3388–3471 ✗ | 2228 / 2034–2082 ✓ | 0/40 | none |
| 0.8 | 131.3 / 135–138 ✓ | 2880 / 3376–3462 ✗ | 2160 / 2026–2077 ✓ | 0/40 | none |

- **The learners meet MON1 on average at every f.** As links fail more often under tighter thresholds, the reward makes them play RT slightly more (0.34 → 0.36–0.39).
- **Static and fixed MST fail MON1 at every f.** Their mean is 99.5–100.4 links. Static's prior seldom predicts a links failure, so at λ ≤ 2 it almost never plays RT.
- **Bandwidth is the failing NFR from f = 0.9 on.**
  - The learners' RT share stays at about 0.35–0.39, the share the corrective rule produces.
  - That is above the bandwidth-feasible maximum of 0.304 at f = 0.9.
  - From f = 0.85 on, no RT share meets all three NFRs.
- **λ barely matters.**
  - The learning arms beat static by +33 to +39 links at λ ∈ {0, 2}. The gap is significant at every f, and it widens slightly as f tightens.
  - At λ=10 the gap is only +13 to +15, because exploration noise pushes static's own RT share to 0.22.

## 8. Review: SMiLe-MIP vs SMiLe-CC under tightened thresholds

Question: under the joint reward, SMiLe-CC's bandwidth average is lower than SMiLe-MIP's at every f ≤ 0.95. Does that mean MIP is not superior on tightened thresholds, and is it a product of the parameter setup?

Method:
- Per-step logs of every threshold-study cell (`state_transitions.txt`, `gamma.txt`, `surprise*.txt`, S0, 5 seeds, λ ∈ {0, 2}).
- Differences are CRN-paired by seed, with 95% t-intervals.
- Reward per step is R(s_t, a_t) from the joint table: the quantity the agents optimise.

### 8.1 What the agents are asked to do does not change with f

Exact value iteration on the true per-action state distributions (γ = 0.9) gives the same optimal policy at every f: **RT only when links alone fail (state index 2), MST otherwise.**
- In that state, Q(RT) − Q(MST) is +36.5 to +40.9.
- In every other state it is between −9 and −64.

Tightening changes only how often each state occurs. It does not change the decision rule. That rule's RT share (about 0.35) already overshoots the bandwidth-feasible maximum at f ≤ 0.9 (§7.2). So at f ≤ 0.9, an arm that follows its reward **less** faithfully can get a lower bandwidth average.

### 8.2 MIP follows the reward better than CC; CC's lower bandwidth comes from missed corrections

Paired MIP − CC, λ = 0 (λ = 2 is the same in sign and size). A `*` means the 95% interval excludes 0.

| f | Reward / step | RT share | P(RT \| links failed) | P(RT \| other) | Links | Bandwidth (Gbps) |
|---|---|---|---|---|---|---|
| 1 | +0.05 | 0.000 | 0.000 | +0.001 | +0.0 | −0.2 |
| 0.95 | +0.17 | +0.007* | +0.020* | +0.007* | +0.8* | +24* |
| 0.9 | +0.20 (λ=2: +0.37*) | +0.011* | +0.027* | +0.010* | +1.3* | +31* |
| 0.85 | +0.33 (λ=2: +0.48*) | +0.013* | +0.032* | +0.014* | +1.6* | +43* |
| 0.825 | +0.30* | +0.011* | +0.029* | +0.014* | +1.5* | +39* |
| 0.8 | +0.33 (λ=2: +0.35*) | +0.016* | +0.038* | +0.017* | +1.6* | +42* |

At f = 0.8 the comparison against the optimal rule over 5,000 steps is:

| Arm | Misses (links failed, played MST) | False RT (other states) | Total errors |
|---|---|---|---|
| Bayes | 0% of 1795 | about 160, mostly in rare states 0, 1, 3, 6 | about 3.2% of steps |
| MIP | 2% | about 60 | about 1.9% |
| CC | 6% | about 9 | about 2.5% |

- **MIP makes the fewest policy errors and earns the most reward.** Its reward is never below CC's, and is significantly above it at λ = 2 for f ≤ 0.9. Versus Bayes the reward difference is not significant at any f.
- **CC's bandwidth advantage comes from missing links failures.** CC detects a links failure 2–4 percentage points less often, so it plays RT less. That helps bandwidth only because the reward's own optimum overshoots the bandwidth band.
- **The effect is small.** 1–1.6 links, 24–43 Gbps, 0.7–1.6 percentage points of RT share. It never changes a verdict: MIP and CC both meet all three NFRs in 5/5 runs at f ≥ 0.95 and in 0/5 at f ≤ 0.9.

So "CC beats MIP on reduced thresholds" holds only on bandwidth, and only because CC executes the reward less faithfully. On the agents' objective, MIP ≥ CC.

### 8.2a Why more reward cannot mean more NFR passes in this study

If the reward's optimum met the NFRs, the arm that follows it best would pass most. Under tightening it does not:
- The optimal rule's RT share is about q/(1 + q), where q = P(links fail | MST). q rises as the links threshold rises, so the rule plays RT more often as f falls.
- The RT shares that meet all three averages (`truth.feasible_band`) shrink from the top, because the bandwidth threshold falls.

λ = 2, 5 seeds:

| f | Feasible RT share | Bayes RT share | MIP RT share | CC RT share | Runs meeting all 3 NFRs (Bayes / MIP / CC) |
|---|---|---|---|---|---|
| 1 | 0.060–0.448 | 0.341 | 0.339 | 0.339 | 5 / 5 / 5 |
| 0.95 | 0.115–**0.376** | **0.369** | 0.352 | 0.346 | **3** / 5 / 5 |
| 0.9 | 0.176–**0.304** | 0.381 | 0.363 | 0.351 | 0 / 0 / 0 |
| 0.875 | 0.209–0.269 | — | — | — | not run |
| ≤ 0.85 | none | 0.386–0.391 | 0.372–0.376 | 0.358–0.363 | 0 / 0 / 0 |

Reading the table:
- Reward per step at λ = 2 ranks MIP ≥ Bayes ≥ CC at f ≤ 0.9. CC is the lowest at every f ≤ 0.95.
- From f = 0.95 down, following the reward more faithfully pushes the RT share further above the band, so it makes bandwidth worse.
- At f = 0.95 the optimum sits on the band's edge. Bayes follows it most closely and is the only learner to fail (2/5 runs, on bandwidth).
- At f = 0.9 every learner overshoots. CC is closest to passing only because it misses corrections.
- At f = 1 every learner passes, and at f ≤ 0.85 no policy can. So no level in the study can turn better reward-following into more passes.

This is a property of the reward, not of the learners. With per-step states, R(s, a) can say "repair links now" but not "keep average bandwidth under budget". A table whose optimum lands inside 0.18–0.30 at f = 0.9 would have to play RT only some of the time after a links failure, and a per-step reward optimum does not do that. In this setting:
- NFR pass rates measure the reward table.
- Reward per step (or regret against the exact optimum) measures the learner.

### 8.3 Why: the forgetting rate, set by p_c and each signal's scale

SMiLe sets γ = m·S/(1 + m·S), with m = p_c/(1 − p_c) = 1 at p_c = 0.5. Each update mixes the counts towards the flat prior by γ. The three signals have unrelated scales, so one shared p_c gives each method a very different forgetting rate.

| Arm | γ p10 / median / p90 (steps 10+) | Mean γ | Steady-state model |
|---|---|---|---|
| Bayes | 0 | 0 | all observations |
| SMiLe-MIP | 0.006–0.009 / 0.045–0.052 / 0.18–0.26 | 0.08–0.10 | about 10–20 effective observations |
| SMiLe-CC | 0.20 / 0.33 / 0.63 | 0.38 (25–30% of steps above 0.5, no decay over the run) | about 2–3 effective observations on top of the flat prior: nearly uniform |
| SMiLe-BF (main grid only, before the 8.4 fix) | 0.50 / 0.50 / 0.55 | 0.51 | see 8.4 |

S0 is stationary. The only "change" is the mismatch between the prior and the truth at t = 0, and Bayes also corrects that early. So in this study any forgetting is pure estimation noise, and the arms rank by forgetting exactly as they rank by model quality:

| Arm | Belief on true state (f = 1 / 0.9 / 0.8) | Belief on "links failed" when it has (f = 1 / 0.9 / 0.8) |
|---|---|---|
| Bayes | 0.67 / 0.71 / 0.80 | 0.93 / 0.90 / 0.92 |
| MIP | 0.66 / 0.70 / 0.78 | 0.89 / 0.84 / 0.86 |
| CC | 0.64 / 0.67 / 0.74 | 0.84 / 0.78 / 0.80 |
| static | 0.27 / 0.17 / 0.10 | 0.13 / 0.13 / 0.13 |

The mechanism that links forgetting to RT share:
- The observation bins are fixed thirds of capacity (links 100 | 200, bandwidth 3000 | 6000, time to write 2000 | 4000) and ignore the NFR thresholds.
- The links threshold (105 → 131) sits inside the 100–200 bin. So the observation cannot say whether MON1 is met, and the belief leans on the predicted next-state distribution.
- Under MST, P(links failed) is 0.54–0.61. A sharp model (Bayes) puts ambiguous observations there and plays RT: no misses, but false RT in rare states. A flat model (CC) does the opposite. MIP sits between.
- Tightening widens the ambiguous part of the bin, which is why the MIP–CC gap grows as f falls.

**So yes, the MIP–CC ordering is largely a consequence of p_c = 0.5 applied to signals on different scales.** The comparison measures "less vs more forgetting" rather than "which surprise signal". It is plausible that the ordering moves if p_c is set per measure.

### 8.4 Implementation points that affect the comparison

1. **BF had a floor at γ = p_c. Fixed; SMiLe-BF cells must be rerun.**
   - `bayesFactorSurprise` already returns log S = log max(eps, P_flat) − log max(eps, P_curr), which is finite.
   - `RDMSimConnector.updateTransitionBelief` then clamped that log: `logSurpriseBF = max(eps, log S)`. That forced S_BF ≥ 1 and γ_BF ≥ m/(1+m) = 0.5.
   - In the usual case the current model predicts better than the flat prior, so log S < 0, and that whole range was lost.
   - In the joint-reward S0 cells:
     - γ_BF has median exactly 0.5000 and minimum 0.5.
     - 72% of steps sit at the floor.
     - The logged `surpriseBF.txt` sits at exp(1e-6) on 72–77% of steps.
   - SMiLe-BF was in effect a constant-forgetting learner. The clamp is now removed: γ uses the log Bayes factor as returned. CC was already correct, because it clamps S before the log: `log(max(eps, S))`.
   - Smoke check after the fix (S0, f = 1, λ = 2, seed 222, 300 steps, steps 10+):
     - S_BF falls below 1 on 75% of steps, with median 0.63.
     - γ_BF has median 0.39, minimum 0.24 and mean 0.41.
     - It reaches 0.5 or more on 25% of steps.
     - So γ_BF now varies, but at p_c = 0.5 it is still about as high as CC's (§8.3). Per-measure calibration of p_c (8.5) applies to BF too.
   - Effects:
     - Every SMiLe-BF result run before this fix is invalid, in both `cells/` and `cells_joint/`.
     - The fix does not change this study, which ran only MIP and CC.
     - `surpriseBF.txt` is also written by the other arms, but only as a log there. Their γ and their results do not change.
2. **MIP's confidence bounds are unused.** `calculateAndStoreMIP` computes the Theorem 1 interval and logs it to `MIPBounds.txt`, but γ uses the raw |MI_t − MI_{t−lookback}|. Ordinary shrinkage of MI as counts grow therefore registers as surprise. If MIP is meant to react only to changes outside the expected band, γ should use the distance outside it.
3. **CC is dominated by its scale.** CC is a KL divergence between Dirichlets: about 125–145 at the first steps, median 0.5 later. With m = 1 the first updates reset the model almost fully, and then γ stays around 0.33.
4. **Thresholds and observations are misaligned.** Because the bins ignore the thresholds, tightening also degrades observability. The study varies "tighter NFRs" and "less informative observations for the NFR boundary" together. This also explains part of static's collapse: its frozen observation model is calibrated to 35/40/45.

### 8.5 What the threshold study can and cannot claim

Supported:
- Learning beats the frozen model by a wide margin at every f: about 18–23 reward per step, and +33 to +39 links.
- Bayes, MIP and CC are equivalent on the pass/fail criterion at every f.
- MIP tracks the reward-optimal policy most closely among the SMiLe variants.

Not supported:
- "MIP is superior under tightened thresholds", and its reverse.
- The design cannot test surprise-based adaptation: S0 is stationary and the reward-optimal policy is the same at every f, so there is no change to adapt to.
- Any learner ranking on NFR pass rates at f ≤ 0.95. There, the reward's optimum lies at or beyond the bandwidth edge of the feasible band (8.2a). A better learner of this reward passes less, not more.

A fair test of the surprise signals needs five things:
1. A mid-run change: a scenario switch, or thresholds changed during the run.
2. p_c calibrated per measure. Either equalise the stationary mean γ, or sweep p_c and report each measure at its best.
3. A decision on whether MIP should use its bounds. The BF floor is fixed (8.4), so SMiLe-BF can now join the comparison once its cells are rerun.
4. Observation bins tied to the thresholds in force, so tightening does not also blur the observations.
5. NFR comparisons only at threshold levels where the reward's optimal policy lies inside the feasible band (f ≈ 1 for S0). Below that, compare learners on reward or regret.

## 9. Why DeltaIoT's tightening result does not transfer, and where MIP's reward edge comes from

Two questions:
- DeltaIoT showed MIS gaining under tightened NFRs (Table VI, level 17/0.17). Why does RDMSim not show the same asymmetric benefit?
- MIP earns at least as much reward as the other learners here. Why?

Analysis scripts are kept outside the repo: `reward_decomp.py`, `advantage_decomp.py` and `pc_sweep.py` (§9.6). Both read `state_transitions.txt`, `qvalues.txt` and `gamma.txt` from `experiments/cells_joint`.

### 9.1 What produced the DeltaIoT result

Source: `L4Project/output_dir/results/abl4_nfr`, seeds 222–224, 500 steps. Further seeds were run outside this archive. In those, MIS repeatedly beat the other measures at 17/0.17.

**Each DeltaIoT run ends in one of two regimes:**
- low: MEC 16–17.7 with RPL 12–15%;
- high: MEC 24–25 with RPL 7–8%.

Only one run falls between them (BF, 20.3). A level's mean is therefore set by how many of its seeds land in the high regime:

| Runs ending with MEC > 20 | 20/0.2 | 17/0.17 | 16.5/0.165 | 16/0.16 | 15/0.15 | Total |
|---|---|---|---|---|---|---|
| MIS | 1 | **0** | **0** | 1 | 1 | 3/15 |
| no_surprise | 1 | 1 | 1 | 1 | 1 | 5/15 |
| CC | 1 | 1 | 2 | 1 | 1 | 6/15 |
| BF | 2 | 1 | 3 | 1 | 1 | 8/15 |

**The regime is decided at t = 2–3 and then held for all 500 steps.**
- On seed 223 at 17/0.17, MIS's MEC runs 31 → 28 → **16.9** and then stays at about 16.5. CC's runs 33 → 28 → **23.0** and then stays at about 25.
- Link power settles within the first 50 steps.
- CC switches its action mix entirely after step 300, and its MEC does not move.

**Tightening matters because the threshold sits inside the start-up transient.**
- At t = 3–5, MEC is about 19–20.
- At threshold 20 that state counts as satisfied, so nothing triggers a correction.
- At 17 it counts as violated, so a controller that reacts makes a correction.
- DeltaIoT's power changes persist, so that early correction holds the run in the low regime.

This is why MIS gains nothing at the baseline thresholds (mean MEC 19.2 vs 18.9 for no_surprise) and a lot at 17. The asymmetric benefit is **early basin selection in a system whose state persists**: MIS reliably takes the early correction.

Two caveats from the archived seeds alone:
- At 16.5 the MIS mean (16.63) exceeds its own threshold.
- On seed 223 at 16 and 15, MIS also lands in the high regime.

### 9.2 Why RDMSim cannot produce it

Every ingredient of that mechanism is missing in RDMSim.

1. **No persistence, so no regimes.**
   - Every step's monitorables are drawn fresh, so P(s′|s,a) = P(s′|a) (§2.1). An early decision cannot fix a run in place.
   - Every run's time average converges to the mixture set by its RT share.
   - Across seeds the spread is about 1–2 links, not DeltaIoT's 8-unit split in MEC.
2. **The optimal rule never changes.** Exact value iteration gives the same rule, RT iff state index 2, for every scenario S0–S6 at both f = 1 and f = 0.9.
   - The rule depends only on c = γ(E[V|MST] − E[V|RT]), MST's future advantage. c ranges from 9.7 to 16.8.
   - The rule would flip only if c crossed 0 or 50.
   - So neither tightening the thresholds nor switching scenario mid-run changes what the agent should do.
3. **The learned model enters only through state estimation.**
   - The decision reacts to the current state. The learned dynamics serve only as the prior that interprets ambiguous observations, for example links in the 100–200 bin (§2.4).
   - The model therefore has little leverage on outcomes.

### 9.3 Where MIP's reward edge comes from

Each decision is scored against the full-observability optimum. Regret per step is Q\*(s, a\*) − Q\*(s, a) = |D[s] − c| when the action is wrong, with D = R(·, RT) − R(·, MST). Belief and true state are aligned as logged: the belief on row t−1 drives the decision on row t. λ = 0, 5 seeds:

| f | Arm | Reward / step | Regret / step | from missed links failures | from unneeded RT |
|---|---|---|---|---|---|
| 0.9 | Bayes | 60.39 | 1.19 | 0.55 | 0.64 |
| 0.9 | MIP | **60.49** | **1.08** | 0.93 | 0.15 |
| 0.9 | CC | 60.29 | 1.37 | 1.35 | 0.02 |
| 0.8 | Bayes | 53.42 | 0.72 | 0.01 | 0.71 |
| 0.8 | MIP | **53.73** | **0.50** | 0.28 | 0.22 |
| 0.8 | CC | 53.40 | 0.91 | 0.88 | 0.03 |

At f = 1 all three are equal, with regret 0.72–0.76.

Paired 95% intervals:
- **MIP − CC:** regret is lower at f ≤ 0.9 for both λ. For example, f = 0.8, λ = 2 gives −0.47 [−0.71, −0.22]. Reward is higher at λ = 2: +0.37 at f = 0.9 and +0.35 at f = 0.8.
- **MIP − Bayes:** never significant. The closest case is f = 0.8, λ = 0: regret −0.22 [−0.46, +0.02], reward +0.31 [−0.16, +0.77].

The chain from surprise signal to reward:

1. **False alarms under stationarity.** γ stays flat over the whole run at f = 0.8:
   - CC: median 0.33, with 90% of steps above 0.2.
   - MIP: median 0.05–0.08, with 17–25% of steps above 0.2.

   The difference is structural.
   - CC measures the distance of the current model from the flat prior. That distance is large whenever the model has learned anything, so CC reads learning as surprise.
   - MIP measures the change in information gain over the lookback window. That change stays small on a stationary stream.

   MIP does not decay to zero either: its own forgetting keeps the effective sample at about 10–20 observations, so the information gain per update never vanishes.
2. **More forgetting makes the prediction flatter, and the belief under-confident.**
   - When links have really failed, the mean belief that they have is 0.915 for Bayes, 0.858 for MIP and 0.800 for CC (f = 0.8).
   - Expected calibration error of P(links failed): Bayes 0.016–0.018, MIP 0.043, CC 0.072–0.078. Bayes is calibrated.
   - In MIP's 0.2–0.4 belief bin, links have failed 48–49% of the time. In CC's, 90–99%.
3. **The planner partly offsets this.**
   - A flatter model makes MST and RT look more alike, so the planner plays RT at a lower belief. The planner's implied c, fitted from `qvalues.txt`, is lower for flatter models: at f = 0.8, Bayes 5.4, MIP 5.0, CC 4.1.
   - For MIP the offset almost cancels its under-confidence. For CC it does not, so CC's regret is almost entirely missed corrections.
4. **Against Bayes, a tie is the ceiling.**
   - The world is stationary, Bayes's model converges to the truth (prior strength 1, true state labels), and its observation counts are not forgotten. So Bayes's belief is the exact posterior, and no policy on the same observations beats it in expectation.
   - The regret measure above uses full-observability values. That slightly penalises Bayes's extra RT: its lower planner c may be correct for the POMDP. Realised reward is the unbiased judge, and on it MIP and Bayes tie.
   - §9.6 qualifies this: across the p_c sweep, the best point on the regret curve is a forgetting level near γ ≈ 0.1, not γ = 0. On reward the advantage over Bayes is not significant.

Planner Q-values are not compared across arms: each arm computes them under its own learned model. They are only used here to read each arm's implied RT threshold. At near-certain beliefs, Bayes's Q-values sit 20–25 below the exact full-observability optimum, as partial observability should cost, and its action gap is right (38 vs 36.5).

### 9.4 How to state the result

- **RDMSim (stationary):** MIP costs almost nothing when nothing changes. It matches Bayes, the optimum for a stationary world. CC pays a steady cost from false alarms: 0.3–0.5 more regret per step than MIP at f ≤ 0.9.
- **DeltaIoT:** MIS gains when an early correction has lasting effects.

Together the claim is that MIP adapts when it matters and costs almost nothing when it does not. This is stronger and more defensible than "MIP wins on NFRs everywhere".

The caveat: every MIP-vs-CC comparison above uses p_c = 0.5 for both. If a lower p_c removed CC's false alarms, the gap might close. §9.5 tests that.

**Update after the sweep (§9.6):** at matched forgetting the gap does close, and CC and MIP lie on one regret curve. MIP's RDMSim advantage is that its signal goes quiet under stationarity at the default p_c, a level CC reaches only with p_c cut by an order of magnitude. It is not better timing. The "adapts when it matters" half still rests on DeltaIoT alone.

### 9.5 p_c sweep

**Question:** at a matched forgetting rate, does MIP still beat CC? If not, MIP's edge is only that p_c = 0.5 happens to give it less forgetting.

**Design:**
- S0, f ∈ {0.9, 0.8} (where the arms separate), λ = 0, 5 seeds (222–226).
- SMiLe-CC and SMiLe-MIP at p_c ∈ {0.05, 0.1, 0.25, 0.5, 0.75}.
- The p_c = 0.5 cells and the Bayes anchor (γ = 0) already exist.
- 80 new cells, about 1.4 h at `--jobs 4`.

At the observed median surprise (CC about 0.5, MIP about 0.05), m = p_c/(1 − p_c) gives these median γ values:

| p_c | 0.05 | 0.1 | 0.25 | 0.5 | 0.75 |
|---|---|---|---|---|---|
| CC median γ | 0.026 | 0.053 | 0.14 | 0.33 | 0.60 |
| MIP median γ | 0.003 | 0.006 | 0.017 | 0.05 | 0.14 |

So CC at p_c ≈ 0.1 forgets about as much as MIP at 0.5, and the two ranges overlap from 0.05 to 0.14.

**Analysis:** plot regret, reward and P(RT | links failed) against each cell's realised mean γ (CSV `mean_gamma`), one curve per measure, with Bayes at γ = 0.
- **One shared curve:** forgetting *level* explains the ordering. MIP's advantage then reduces to its quieter signal at a shared p_c.
- **MIP below CC at equal mean γ:** MIP's *timing* of forgetting is also better, a property of the signal itself.

In a stationary world both curves should approach Bayes as p_c → 0. (§9.6: true for MIP. Feedback keeps CC from getting there.)

**Run:**

```
python experiments/run_ablation.py --scenarios 0 --learning smile-CC,smile-MIP,bayes --lambdas 0 \
    --baselines none --threshold-factors 0.9,0.8 --p-c 0.05,0.1,0.25,0.5,0.75 --jobs 4
```

**Mechanics:**
- `--p-c` crosses only the `smile-*` arms, so Bayes runs once.
- Cells at a non-default p_c go under `cells_joint/tfX_Y/pcX_Y/`.
- The CSV gains a `p_c` column, and the driver warns if a cell's `runSummary.txt` records another p_c.
- `analyse.load_rows` keeps only p_c = 0.5 by default, so the sweep does not leak into the main figures or the threshold study. Pass `p_c=None` to read it.

### 9.6 p_c sweep results

All 80 cells ran, and every `runSummary.txt` records the p_c it was given. The analysis script, `pc_sweep.py`, is kept outside the repo like the others. It scores each cell as §9.3 does: true-advantage regret, realised reward, and the rate of RT when links have failed (hit) and when they have not (false RT). Each cell's γ is the mean of its `gamma.txt`. All runs are S0, λ = 0, 5 seeds, sorted by realised mean γ:

| f = 0.8 | p_c | Mean γ | Regret / step | Reward / step | Hit | False RT |
|---|---|---|---|---|---|---|
| Bayes | – | 0 | 0.72 | 53.42 | 0.999 | 0.046 |
| MIP | 0.05 | 0.003 | 0.72 | 53.42 | 0.999 | 0.046 |
| MIP | 0.1 | 0.005 | 0.71 | 53.43 | 0.999 | 0.045 |
| MIP | 0.25 | 0.017 | 0.61 | 53.56 | 0.994 | 0.036 |
| MIP | 0.5 | 0.098 | **0.50** | **53.73** | 0.981 | 0.020 |
| CC | 0.05 | 0.111 | 0.55 | 53.72 | 0.983 | 0.023 |
| CC | 0.1 | 0.156 | 0.55 | 53.68 | 0.977 | 0.017 |
| CC | 0.25 | 0.247 | 0.72 | 53.55 | 0.958 | 0.009 |
| MIP | 0.75 | 0.264 | 0.75 | 53.51 | 0.954 | 0.006 |
| CC | 0.5 | 0.378 | 0.91 | 53.40 | 0.944 | 0.003 |
| CC | 0.75 | 0.531 | 1.09 | 53.25 | 0.932 | 0.003 |

At f = 0.9 the order is the same: Bayes 1.19; MIP 1.22 → 1.08 (p_c 0.05 → 0.5) → 1.25 (0.75); CC 1.15, 1.09, 1.25, 1.37, 1.40.

**1. One shared curve. The measure adds nothing at a matched forgetting level.**
- Regret depends on realised mean γ alone, and CC, MIP and Bayes fall on the same curve.
- A fit of regret on γ and γ², with seed fixed effects and a MIP indicator, puts the MIP term at +0.03 ± 0.13 (f = 0.9) and +0.05 ± 0.12 (f = 0.8). That is zero.
- Paired comparisons at matched γ agree:

  | Comparison | Mean γ | f | Regret | Reward |
  |---|---|---|---|---|
  | MIP 0.5 − CC 0.05 | 0.10 vs 0.11 | 0.9 | −0.07 [−0.14, +0.01] | +0.07 [−0.01, +0.15] |
  | MIP 0.5 − CC 0.05 | 0.10 vs 0.11 | 0.8 | −0.05 [−0.19, +0.09] | +0.01 [−0.17, +0.19] |
  | MIP 0.75 − CC 0.25 | 0.26 vs 0.25 | 0.9 | +0.01 [−0.06, +0.07] | |
  | MIP 0.75 − CC 0.25 | 0.26 vs 0.25 | 0.8 | +0.03 [−0.03, +0.09] | |

So MIP's edge over CC in §9.3 is entirely its lower forgetting level at the shared p_c = 0.5. RDMSim gives no evidence that MIP's *timing* of forgetting is better. A stationary world has no change for that timing to catch, so this is not evidence against it either.

**2. CC cannot reach low forgetting; MIP can.** The forgetting level each measure can reach is where the two differ structurally.
- The median surprise implied by γ = mS/(1 + mS) is not fixed for CC. It rises as p_c falls (f = 0.8):

  | p_c | 0.75 | 0.5 | 0.25 | 0.1 | 0.05 |
  |---|---|---|---|---|---|
  | CC median S | 0.31 | 0.50 | 0.85 | 1.50 | 2.22 |
  | MIP median S | 0.09 | 0.06 | 0.02 | 0.01 | 0.01 |

- Less forgetting gives a sharper model. CC measures the sharpened model's distance from the flat prior, so a sharper model makes CC more surprised.
- This feedback keeps CC's γ at 0.11 or above even at p_c = 0.05. The open-loop prediction in §9.5 was 0.026.
- MIP's surprise falls with its own forgetting. At p_c ≤ 0.1 it is indistinguishable from Bayes (regret 0.71–0.72 vs 0.72).
- So the prediction in §9.5 that both curves approach Bayes as p_c → 0 holds for MIP only.

**3. Moderate forgetting sits slightly below Bayes.** The curve has its lowest point near mean γ ≈ 0.1 at both f, and is reached by MIP at 0.5 and by CC at 0.05–0.1.
- The trade is visible in the hit and false-RT columns. Forgetting flattens the belief, so the agent plays RT less often. It loses a few hits but drops false RTs faster: 0.046 → 0.020 at f = 0.8.
- Bayes's regret is mostly false RTs (§9.3: 0.71 of 0.72 at f = 0.8). Its planner's implied c (5.4) is below the full-observability c (9.10), so it plays RT at lower beliefs than full-observability scoring rewards.
- Mild under-confidence therefore offsets a planner that is too eager to play RT.
- The effect is not established:
  - MIP 0.5 − Bayes, reward: +0.09 [−0.22, +0.41] at f = 0.9 and +0.31 [−0.16, +0.77] at f = 0.8.
  - Pooling both f gives regret −0.17 ± 0.14 and reward +0.20 ± 0.23. The pooled interval treats the two f levels as independent, but they share seeds, so it is optimistic.
- The quadratic term is significant only at f = 0.8 (+2.6 ± 1.7). Most of the curve's shape is its rising right arm.
- Treat §9.3 item 4 accordingly: on realised reward no arm beats Bayes significantly, but a forgetting level near 0.1 is the best point on the curve, not γ = 0.

**4. NFRs do not change.** The time-average verdicts are the same in every cell: MON1 is met and MON2 (bandwidth) fails.
- More forgetting lowers the RT share slightly, which brings mean bandwidth down: 3462 → 3372 at f = 0.8.
- Every cell stays far above the thresholds (3240 at f = 0.9, 2880 at f = 0.8), as §8.2a predicts: the RT share that maximises reward lies outside the feasible band.
- p_c cannot turn reward-following into NFR satisfaction on this exemplar.

**What this means for the claim (§9.4):**
- The finding to report is "CC's signal does not go quiet under stationarity", not "MIP times its forgetting better".
  - At the shared default p_c, CC keeps forgetting at a high level (γ ≈ 0.33–0.38) and pays for it with missed corrections. MIP settles at γ ≈ 0.1, the best region of the curve.
  - CC can match MIP only by tuning p_c down by an order of magnitude. Even then its own feedback keeps it from reaching Bayes-like behaviour.
- That property is real and useful: MIP needs no per-system p_c calibration to avoid false alarms.
- It is a statement about the signal's *level* under stationarity. Whether MIP also forgets at better *moments* needs a non-stationary test (DeltaIoT, or a mid-run switch in RDMSim) with CC's p_c matched to MIP's γ before the switch.
