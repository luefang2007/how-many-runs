# how-many-runs

**How many dispersed Monte Carlo runs does it take before you can claim a landing rate you would trust?**

Elodin's `apollo-lander` example flies Apollo 11's powered descent, from landing-radar
lock-on to touchdown, as a software-in-the-loop Monte Carlo campaign. This repository
takes that example and asks what a campaign of N runs lets you say about its landing
rate. It applies the method of my working paper,
[*What can a handful of initial conditions certify?*](https://doi.org/10.5281/zenodo.23632672),
which asks the same question of robot-policy evaluations. It contains:

- `mccert/`, a small library that reads an `elodin monte-carlo` campaign and writes a
  certificate: the landing rate the record supports at a stated confidence, with every
  planned run accounted for;
- the plans, settings and records of 33 campaigns, 11,111 simulated descents in all
  (`campaigns/`, `results/`);
- `analysis/landing_radar.py`, which reads Apollo 11's landing-radar record for the
  altitude error the lunar module flew with;
- `analysis/compute.py`, which recomputes every number of sections 1 to 6 from those
  records;
- `experiments/eagle_inertia/`, 14 more campaigns (2,256 flights) that fly the example on
  Eagle's moments of inertia and with a port of Luminary 099's attitude autopilot, with
  their forecasts, scripts and records.

Built on Elodin 0.21.1: the released command-line tool and Python package, and the
example's files from commit `e4351a1`, 11 commits after the `v0.21.1` tag (nothing under
`examples/apollo-lander/` differs between the two). Sections 1 to 6 use the example's
plant, flight software and soft-landing criterion unchanged; section 7 changes the plant,
and in one arm the guidance, in a working copy. Below, a descent *lands* when
it meets that criterion: it touches down at no more than 3 m/s vertically and 1 m/s
horizontally, within about 20° of upright, with propellant left.

![How many runs certify a landing rate?](figures/certificate_en.jpg)

## Short answers

**Does the nominal descent match Apollo 11?** It reproduces what its reference
trajectory was built from: touchdown 465.7 s after lock-on against 467 s, altitude
within 229 m RMS on a descent from 11.8 km. That shows the guidance tracks its
reference; it is not an independent check, and the altitude the reference was fitted
to is in fact the landing radar's slant range ([6](#the-examples-altitude-file)). Of
the quantities the reference was not built from, propellant left (303 kg against 317)
and throttle-down (103 s against 98) are close; pitch (11° RMS apart) and the crew's
eight forward-speed callouts (missed by factors of 0.15 to 3.3) are not. Those callouts all come after Armstrong took over
by hand, so no automatic guidance should match them. ([1](#1-does-the-nominal-descent-match-apollo-11))

**How many runs?** For "P(soft landing) ≥ p at 95% confidence" with no failure in the
record: 59 runs for 95%, 299 for 99%, 1,109 for 99.73%, 2,218 for 99.865%. To be
allowed to stop the moment the claim is decided: 88, 449, 1,670, 3,342. ([3](#3-how-many-runs))

**The count is the easy part.** Those sizes hold only if each run is an independent
draw of what varies from flight to flight, the stopping rule was fixed before anyone
looked, and every planned run is in the count. The stock campaign breaks the first
condition. It samples four controller gains along with the dispersions, 7 of its 30
runs fail, and the 7 are its 7 lowest attitude gains. Re-flown 300 times, its runs
carry about as much information as 31 independent ones. ([2](#2-what-the-stock-campaign-measures))

**What 3,400 runs say.** With the gains fixed at the example's defaults, 3,400 of
3,400 dispersed descents landed softly: P(soft landing) ≥ 99.91% at 95% confidence.
One of them had to be flown twice: a guidance exchange timed out the first time, the
flight came out different, and the runner scored it as a pass. Counted as first flown,
with that run against the claim, the bound is 99.86%. ([4](#4-the-certificate-for-the-default-design))

**What they do not say.** No failure turned up anywhere in this dispersion box: not in
3,400 random draws, 68 chosen corners or a 54-flight search for the worst corner. But
whether a descent lands softly depends on when the ground arrives. In the last minute
the lander's horizontal velocity swings with a 33-second period. In the 48 descents I
traced, the speed is over the limit for most of the last ten seconds and comes under it
one to two seconds before touchdown. The 13 dispersions move the touchdown time by
0.6 s in all. One input they leave out moves it by about 2.2 s a metre: tell the flight
software it is 1 m higher than it is, and 0 of 48 descents land. I wrote down what each
of 21 such errors would do before flying them, and the count of failures came out as
written at every one. ([5](#5-what-a-clean-record-does-not-say))

**The same campaign with that input drawn.** Make the error a fourteenth input, normal
with a standard deviation of 0.5 m (the size is my assumption), and fly 600 fresh
draws. I forecast 66 failures; the flight had 65. Read the way the certificate above
is read, that record puts P(soft landing) between 86.9% and 91.2% and refutes the 99%
claim after 7 runs. The design, the criterion and the method are the same. The population
is not. ([5](#a-fourteenth-input))

**Is one metre realistic?** Apollo 11's record answers half of that. The lunar module
flew with two altitude errors. At radar lock-on its computer put it 2,200 ft (670 m)
higher than it was; once the crew enabled the radar's updates, that was gone within
about 30 seconds, nearly six minutes before touchdown. Near the ground the radar's
readings scattered by at least 0.58 m RMS, a little more than its specified accuracy.
Neither error put that landing at risk as flown. Replayed through the example's
guidance they fail none of 192 flights, and noise of the specified size fails none of
192 more. What the record cannot show is how much of the error lasted, and here that
decides a landing. At one size, 0.5 m, on the same 48 descents, an error drawn anew
every two seconds fails none of 192 flights, one with a correlation time of 20 s fails
12, and one held for the whole descent fails 22.
([6](#6-the-altitude-error-apollo-11-flew-with))

**Where does the swing come from?** From the example's attitude loop. The guidance nulls
horizontal speed through a proportional loop (0.25 per second) that acts by tilting the
lander, and the PD that tilts it has a natural frequency of 0.239 rad/s, set against a
pitch inertia 2.6 times Eagle's. Two loops of one speed, one inside the other, ring
together. Give the lander Eagle's inertia (Apollo 11 Mission Report, Table A-I) with the
gains unchanged, and each peak of the swing is 40% of the one before instead of 68%: the
1,008 flights of the altimeter sweep all land, where 304 fail as shipped. With a port of
Luminary 099's attitude autopilot (on/off jets, the trim gimbal, its own rate estimates)
the swing is gone, and one metre of error moves no touchdown by more than about 0.01 m/s,
where as shipped it moves every one by 0.36 to 0.41 m/s. So that sensitivity is the
example's, not Eagle's. ([7](#7-where-the-swing-comes-from))

**So how many runs before you can trust a landing rate?** 299 clean runs for 99%,
2,218 for three sigma, provided they are independent draws for one fixed design and
every planned run is counted. Whether to trust the rate is a second question, and more
runs do not answer it: 3,400 runs certified 99.9% over a population that leaves out an
input of which one metre fails every descent tested. What showed that here was not a
larger campaign. It was a paired sweep of one input the spec does not have, 48
descents at 21 values, 15 minutes of flying against the certificate's 55. Grounding
that input in Apollo 11's record then changed what has to be modelled: less how large
the error is than how long it lasts. Asking why the error mattered at all led to the
example's own tuning: on Eagle's inertia it hardly does.

## 1. Does the nominal descent match Apollo 11?

`results/nominal` is one run with every parameter at the example's default. The record
is the LM telemetry shipped with the example (radar range and gimbal angles every two
seconds), the Mission Report's event table and touchdown conditions, and the crew's
voice callouts from the Apollo Lunar Surface Journal (`analysis/apollo11_record.py`).
Times are seconds after the example's start at GET 102:37:53.

| | simulated | Apollo 11 |
| --- | --- | --- |
| **Used to build the example's reference trajectory** | | |
| Touchdown | 465.7 s | 467 s |
| Altitude, RMS difference over the descent | 229 m | |
| ... worst stretch, 60 to 120 s | 546 m RMS, 877 m at most | |
| ... from 120 s to high gate | 57 m RMS | |
| Altitude at high gate, 219 s | 2,202 m | 2,173 m |
| Descent rate at high gate | 35.1 m/s | 38.1 m/s |
| Vertical speed at touchdown | 0.47 m/s | 0.52 m/s |
| **Not used to build it** | | |
| Throttle-down | 103 s, after dips at 65 s and 76 s | 98 s |
| Propellant remaining | 303 kg | 317 kg usable |
| Pitch, RMS difference | 11.0°, 26.7° at most | |
| Pitch at touchdown | 6.9° | 0.8° |
| Forward speed at the crew's 8 later callouts | 0.15 to 3.3 times the callout | |
| Horizontal speed at touchdown | 0.72 m/s | 0.64 m/s sideways, none forward |

So the answer has two halves. The descent is Apollo 11's in altitude against time,
because the guidance tracks a reference fitted to Apollo 11's altitude against time
(more exactly, to the landing radar's slant range, which the example takes for
altitude: section 6); a close match there shows the tracker works, and is not
independent evidence about the plant. Where the record was not used, agreement is mixed: propellant and throttle-down
are close, attitude and forward speed are not. The nominal run reproduces selected
quantities of the record. It does not validate the simulated trajectory against the
flight.

Two cautions about the second half. From 102:43:22 (P66) Armstrong was flying the
rate of descent by hand and steering past a crater, so no automatic guidance should
reproduce the last 140 seconds. And the callouts carry transcript timing errors of up
to about 13 s; allowing for that, 5 of the 8 forward speeds are still outside what the
simulation does.

What matters for the rest of this file is the last minute. Every soft-landing verdict
is decided there, and there the simulated lander does something the record does not
show: its downrange velocity swings through zero three times, with a 33-second period
and a damping ratio of 0.12 (peaks of 2.9, 2.0 and 1.4 m/s). The touchdown speed is a
sample of that swing.

![Does the descent match Apollo 11?](figures/fidelity_en.jpg)

## 2. What the stock campaign measures

The example's own campaign (`campaigns/stock/spec.toml`, copied unchanged) is one
30-run Latin hypercube over 17 variables. Thirteen are dispersions: the state at
lock-on, mass properties, engine, gravity. Four are the guidance and autopilot gains.

It lands 23 of 30. All 7 failures touch down too fast horizontally (1.18 to 1.76 m/s
against the 1.0 limit), and they are exactly the 7 runs with the lowest attitude gain:
the highest failing gain is 0.03696, the lowest passing one 0.03750.

![Why did 7 of 30 landings fail?](figures/anatomy_en.jpg)

Three follow-up campaigns say what that 23/30 is made of.

**The rate is a property of the gain box.** `gainbox` flies each of the 30 sampled
gain sets on 10 fresh, independent draws of the 13 dispersions. 23 sets land 10 of
10, 6 sets land 0 of 10, one lands 2 of 10. The intraclass correlation is 0.967: by
the usual design-effect arithmetic the 300 runs carry about as much information as 31
independent ones. Pooling all 300 as if they were independent gives an interval of
[72.2%, 81.9%]. Counting gain sets instead, 30 units with one flight each, gives
[57.7%, 90.1%], 3.3 times wider. Even that is not exact: the 30 gain sets are one
Latin hypercube, not 30 independent draws (section 3).

**The edge is sharp.** `cliff` sweeps the attitude gain from 0.030 to 0.045 with
everything else at its default, the same 20 dispersed descents at every level. Every
descent fails at 0.037 and below and lands at 0.038 and above; no level has a mixed
outcome. Nothing breaks at the edge. The touchdown speed falls smoothly, about 0.1 m/s
for every 0.001 of gain (median 1.05 m/s at 0.037, 0.94 at 0.038), and at one gain the
20 descents differ by only about 0.1 m/s, so they cross the fixed 1.0 m/s limit almost
together. The median crosses it at a gain of 0.0374, 6.4% below the default of 0.040.
The edge belongs to the whole loop, not to the gain alone: with guidance
exchanged at the 24 Hz the example's documentation describes, 8 of the 20 descents
land at 0.037, and the median crosses the limit at 0.0371 (`cliff_24hz`, section 5).

**A hypercube repeats it, less exactly than I predicted.** `hypercubes` is eight fresh
30-run Latin hypercubes over the same 17 variables. Each puts exactly 7 of its 30 runs
under an attitude gain of 0.037, and before the run I wrote that each would therefore
fail 7, give or take one. They failed 6, 5, 9, 7, 8, 7, 7 and 9. The spread (standard
deviation 1.4) is 0.6 of what independent sampling at the same rate gives (2.3), so
stratifying does make the count steadier than a rate over independent runs. But the
edge is not a function of the attitude gain alone: among these 240 runs one lands with
an attitude gain of 0.0316 and one fails at 0.0383, because the other three gains move
it.

A landing rate is a statement about one design. The gains are chosen by the team; they
do not vary from flight to flight. Sampling them with the dispersions answers a
different question (what share of this gain box lands), and a hypercube answers it with
almost no run-to-run variation, which makes the number look more settled than a rate
over independent runs would. It is a good question to ask while tuning: sweeping the
gains is how the edge shows up at all. What does not follow is reading the share as a
landing rate. Everything below fixes the gains (`campaigns/designs.toml`) and draws
only the 13 dispersions (`campaigns/population.toml`), independently.

## 3. How many runs

### One design, independent runs

The simulator is deterministic; the chance is in the draw of the inputs. Each drawn
run passes or fails, so n independent runs with k failures give an exact one-sided
(Clopper-Pearson) lower bound on the landing rate. The smallest campaigns that can
certify a claim at 95% confidence:

| P(soft landing) ≥ | no failure | 1 failure allowed | 2 allowed | stop at any time, no failure |
| --- | ---: | ---: | ---: | ---: |
| 95% | 59 | 93 | 124 | 88 |
| 99% | 299 | 473 | 628 | 449 |
| 99.73% (three sigma) | 1,109 | 1,756 | 2,330 | 1,670 |
| 99.865% (three sigma, one side) | 2,218 | 3,513 | 4,662 | 3,342 |
| 99.9% | 2,995 | 4,742 | 6,294 | 4,512 |

The last column is the betting test in `mccert.sequential`; another anytime-valid
test would give other counts. `python -m mccert plan --claim 0.99 --expect 0.999`
prints a row of this table and the plan below for any claim.

### Three ways the table is misused

**Sizing for zero failures.** The smallest campaign passes only if nothing fails, and
that needs the true rate to be far above the claim. For the 99% claim and 299 runs:

| true landing rate | 299 clean runs happen | runs for a 90% chance to certify 99% |
| --- | ---: | ---: |
| 99.5% | 22% of the time | 2,546, allowing 17 failures |
| 99.9% | 74% | 473, allowing 1 |
| 99.99% | 97% | 299 |

**Looking early.** If you recompute the fixed-size bound after every run and stop the
first time it clears the claim, a design whose true rate is exactly the claim gets
certified 7.5% of the time by twice the planned size, 14.8% by five times and 24% by
twenty times, where the certificate says 5% (computed exactly, for the 95% and the
99% claim alike). `mccert.sequential` is a betting test whose error rate holds at
every look; over the same horizons it stays under 3.6%. Its price is the last column
of the table: 449 clean runs instead of 299.

**Counting runs that are not independent.** This is the paper's subject. When runs
share something that was drawn once (a gain set, a vehicle, a terrain map, a batch of
sensor noise), the unit is the shared draw. With m such clusters and an intraclass
correlation up to ρ, the number of clusters a claim needs, however many runs each
cluster gets:

| P(soft landing) ≥ | ρ ≤ 0.01 | ρ ≤ 0.1 | ρ ≤ 0.5 | ρ = 1 |
| --- | ---: | ---: | ---: | ---: |
| 95% | 2 | 8 | 30 | 59 |
| 99% | 5 | 32 | 150 | 299 |
| 99.73% | 13 | 113 | 555 | 1,109 |

Thirty gain sets with ρ near 1, as in section 2, can never certify more than 90.5%, at
any number of flights per set. The same arithmetic applies to the split in
`campaigns/population.toml` between what is redrawn every descent (state at lock-on)
and what is fixed once a vehicle is built (mass, engine, throttle response). A rate over
both is a rate over independently built vehicles; a rate for one vehicle needs a
campaign with the vehicle held fixed.

A Latin hypercube is the limiting case: all n runs come from one draw of a stratified
design, so it is one cluster. Its estimate of the rate is good; the binomial bound on
it is not guaranteed. `mccert.lhs` computes exactly how wrong it can be for pass
regions that depend on two inputs together. Use independent draws for the campaign
that carries a claim, or several independent hypercubes read as clusters.

### What "trust" adds

A count certifies a rate over a population. Before the count means anything, five
things have to be true, and each is checked or enforced here:

| | in this repository |
| --- | --- |
| The design is fixed and the population is what varies between flights | `campaigns/designs.toml`, `campaigns/population.toml` |
| The sample was fixed before the results were seen | `scripts/make_plans.py`: every plan regenerates from its seed, and no plan is redrawn |
| Runs are independent, or the dependence is modelled | independent draws; `mccert.clusters`, `mccert.lhs` otherwise |
| The stopping rule is declared | `claim.toml`: `method = "fixed"` or `"sequential"` |
| Every planned run is accounted for | `mccert.campaign`: pass, fail or unaccounted, and unaccounted counts against the claim |

## 4. The certificate for the default design

`campaigns/certify` is 3,400 independent draws of the 13 dispersions at the default
gains. Its seed, its size and its reading (the exact bound on all 3,400 rows at 95%
confidence, against the ladder 95%, 99%, 99.73%, 99.865%) are declared in
`scripts/make_plans.py`. It ran on 12 workers in 55 minutes.

```
Monte Carlo certificate
=======================
claim        P(soft landing) for the descent controller at its default gains, over the dispersion population in campaigns/population.toml
confidence   95%
unit         run, drawn independently

record       3400 planned runs: 3400 pass, 0 fail, 0 unaccounted
             plan    sha256 97c6cbd2bc39dad3
             results sha256 a7aa8d779123aa26
             re-flown: run_0003250 (plan row 3251) was udp_timeouts = 3.0; flown again from the same plan row: pass [repairs/01]
             as first run: 3399 pass, 0 fail, 1 unaccounted

pass rate    observed 100.000%
             at least 99.912% at 95% confidence (exact, one look at the planned size)
             at least 99.867% at 95% confidence (valid at every look)

claim     one look       failures  clean units   every look     decided 
          at this size   allowed   still needed  in plan order  after   
95%       certified      148       -             certified      88      
99%       certified      24        -             certified      449     
99.73%    certified      4         -             certified      1670    
99.865%   certified      0         -             certified      3342    
"clean units still needed" holds only if every further unit passes.
```

Three things in that record are worth more than the headline.

**One run was not what it appeared to be.** The Elodin runner reported 3,400 of 3,400
passed. Run 3,251 had three guidance exchanges time out; when that happens the sim
flies on with the last command it received. It touched down 1.5 s later than any other
run and tilted further than any other run (upright 0.9835 against 0.9913 to 0.9934),
and still met the criterion. `mccert.campaign` counts a run with a timed-out exchange
as unaccounted, and unaccounted counts as a failure for certification. Read that way,
the campaign as first run is 3,399 pass, 0 fail, 1 unaccounted: 99.861%, short of
the top rung.

The rule for this case was written before the campaign ran (`mccert/campaign.py`):
an unaccounted row may be flown again from its own line of the plan, same seed and
same sampled values, because its inputs were fixed before anyone saw an outcome; a
valid result is never replaced, pass or fail. `scripts/repair.py` does it and files the
re-flight beside the record. Flown again, row 3,251 had no timeout and landed like the
rest: 0.76 m/s horizontally at 465.74 s, upright 0.9924. That makes the record 3,400 of
3,400 and the bound 99.912%. The certificate lists the re-flown row and the counts as
first run. The replay audit below is why a re-flight is the same experiment:
a valid run of this sim is bit-identical every time.

The two numbers answer different questions. 99.912% is for the simulated lander when
the rig does its job. 99.861% is the campaign as first run: the number to quote if a
fault of the rig is to count against the system under test.

**The margins.** The four limits of the soft-landing criterion, read as tolerance
bounds at 95% confidence (the k-th worst of the 3,400 runs: the 149th for 95% of
flights, the 25th for 99%, the 5th for 99.73%):

| | limit | median | 95% of flights | 99% | 99.73% | worst run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Horizontal speed at touchdown, m/s | ≤ 1.0 | 0.713 | ≤ 0.785 | ≤ 0.821 | ≤ 0.844 | 0.857 |
| Vertical speed at touchdown, m/s | ≤ 3.0 | 0.469 | ≤ 0.474 | ≤ 0.476 | ≤ 0.476 | 0.478 |
| Upright (cosine of the tilt) | ≥ 0.94 | 0.9924 | ≥ 0.9918 | ≥ 0.9916 | ≥ 0.9915 | 0.9913 |
| Propellant remaining, kg | > 0 | 334 | ≥ 194 | ≥ 163 | ≥ 144 | 127 |

Each bounds a share of flights drawn from this population. None is a bound on the
worst flight the box can produce; section 5 looks for that separately.

**The sequential reading.** Replayed in plan order with a look after every run, the
anytime-valid test certifies 95% after 88 runs, 99% after 449, 99.73% after 1,670 and
99.865% after 3,342. A team that wanted only the 99% claim could have stopped at run
449, about seven minutes in.

### Determinism, checked

`replay` is one 48-run plan executed four times.

| execution | runs that differ from the first | exchanges timed out | scored pass by the runner | valid |
| --- | ---: | ---: | ---: | ---: |
| 12 workers | | 0 | 48 | 48 |
| 4 workers | 0 | 0 | 48 | 48 |
| 12 workers, again | 0 | 0 | 48 | 48 |
| 24 workers, on 24 threads | 2 | 6 | 48 | 46 |

Valid runs agree to the last digit of every recorded quantity. In the oversubscribed
execution two runs had exchanges time out; their touchdown points moved by up to 32 m
and their propellant by up to 10 kg, and the runner scored both as passes. Re-flying
378 runs with a full trajectory trace switched on changed nothing either (`terminal`,
`stock_traced`, `gainbox_traced`: no run differs in any recorded quantity).

## 5. What a clean record does not say

A certificate of 99.9% over this population sounds like a statement about the flight
software. It is closer to a statement about the population.

### No failure was found in the box

Fit the touchdown horizontal speed of the 400 development runs with a plane in the 13
dispersed inputs (14 numbers). On the 3,400 certification runs, which it never saw, its
RMS error is 0.014 m/s and its largest error 0.067 m/s. Its maximum over the whole box
is 0.847 m/s, against a limit of 1.0. Propellant is the same story: the fit's minimum
over the box is 68 kg left, with an RMS error of 4 kg.

Random draws almost never come near a corner of a 13-dimensional box, so `corners`
flies some: the corner the fit calls fastest (0.829 m/s), the one it calls driest
(62 kg left, where the fit said 68), their mirror images, and all 64 combinations of
the extreme values of the six most influential inputs, the other seven at mid-range
(fastest 0.844 m/s). All 68 land. One timed out the first time and was flown again
under the rule of section 4.

`scripts/corner_search.py` then walks. From a corner it flies the 13 corners that
differ in one input, moves to the worst, and repeats until no single change makes it
worse. From the fastest corner it took two steps (dry mass to its high end, initial
altitude to its low end) and stopped at 0.862 m/s after 40 flights. From the driest
it found nothing worse in 14 flights: 61.8 kg left. All 54 flights land.

The walk is also a correction. 0.862 m/s is above the fit's maximum over the box
(0.847) and above the fastest of the 3,400 random draws (0.857). The plane predicts
typical runs well and does not bound the worst one. What the evidence supports is
this: no failure in 3,400 random draws, 68 chosen corners and 54 flights of a search,
and the worst touchdown found uses 86% of the speed limit. It does not prove the box
holds no failure. The box has 8,192 corners and an interior, and a search that climbs
one input at a time can stop on a local worst case.

So at the default gains the landing rate over this box is, as far as these campaigns
can tell, one. The 99.9% is what 3,400 runs can prove about a rate of one; 30,000 clean
runs would buy the next nine and teach nothing new.

### The touchdown speed is a sample of a swing

Below 40 m of altitude, as the flight software is told it, the software stops tracking
its horizontal reference and commands zero horizontal velocity; it goes on tracking the
reference in altitude. The source says what that is for: "arriving early must not mean
arriving with the reference's residual forward speed". The lander crosses 40 m about
62.5 s before touchdown, still moving downrange at 7.8 to 8.2 m/s, and its downrange
velocity then swings. In all 48 traced descents (`terminal`) it reverses three times,
at 419, 436 and 453 s, and a damped sinusoid with a period of 33.2 s and a damping
ratio of 0.12 describes the last 40 s of each trace with an RMS error of 0.010 to
0.011 m/s. After the third reversal the horizontal speed climbs back to 1.36 m/s. It
comes under the 1.0 m/s limit between 1.0 and 2.0 s before touchdown; over the last ten
seconds it is above the limit 75 to 80% of the time.

The criterion is applied at touchdown, and a speed over the limit before that is not a
violation. What the traces show is that in these descents a soft landing is a
touchdown that falls in the part of a swing where the speed is under the limit. The 13
dispersions hardly move it: across the 3,400 certification runs the touchdown time
spans 0.62 s. That is consistent with a record that has no failure and whose worst
touchdown still uses 86% of the limit. The next campaign tests it directly; section 7
finds where the swing comes from.

### One metre the box leaves out

In this sim the flight software is told its altitude exactly. `altimeter` adds a
constant offset to the altitude supplied to guidance, from lock-on to touchdown, and
leaves the plant's contact surface where it is. Plant, criterion and gains are
unchanged. The offset stands in for a fixed mismatch between the altitude the software
works with and the height of the footpads over the ground, such as a datum error or a
calibration offset. It is not a model of a radar. The campaign flies the 48 descents
of the replay plan at each of 21 errors from −8 m to +8 m (positive: told higher than
true), 1,008 flights. The 48 flights with no error repeat the earlier record of the
same descents to the last digit.

Before the campaign ran, and after reading the traces, I wrote down what each error
would do (`scripts/predict.py`, `campaigns/altimeter/prediction.json`). The forecast
assumes the error moves the vertical path and nothing else. The software tracks its
reference with the altitude it is told, so the true descent should be the error-free
one moved down by the error, with the same horizontal motion at every instant, and the
ground should arrive where the error-free descent was that far above contact height.
For errors above zero that point is on the stored traces of the same 48 descents, and
the forecast is read off them: it is what raising the ground by that much would do.
Below zero, touchdown comes after the trace ends, and the forecast runs the fitted
swing on.

| altimeter error, m | fail of 48: forecast | flown | median horizontal speed at touchdown, m/s: forecast | flown |
| ---: | ---: | ---: | ---: | ---: |
| −8 | 0 | 0 | 0.29 | 0.51 |
| −6 | 0 | 0 | 0.85 | 0.88 |
| −5 | 0 | 0 | 0.95 | 0.88 |
| −4 | 0 | 0 | 0.88 | 0.75 |
| −3 | 0 | 0 | 0.63 | 0.48 |
| −2 | 0 | 0 | 0.24 | 0.13 |
| −1.5 | 0 | 0 | 0.04 | 0.07 |
| −1 | 0 | 0 | 0.23 | 0.28 |
| −0.5 | 0 | 0 | 0.48 | 0.50 |
| −0.25 | 0 | 0 | 0.60 | 0.60 |
| 0 | 0 | 0 | 0.71 | 0.71 |
| +0.25 | 0 | 0 | 0.82 | 0.82 |
| +0.5 | 2 | 2 | 0.92 | 0.91 |
| +0.75 | 28 | 28 | 1.01 | 1.01 |
| +1 | 48 | 48 | 1.10 | 1.09 |
| +1.5 | 48 | 48 | 1.24 | 1.24 |
| +2 | 48 | 48 | 1.33 | 1.33 |
| +3 | 48 | 48 | 1.32 | 1.32 |
| +4 | 48 | 48 | 1.10 | 1.10 |
| +6 | 0 | 0 | 0.21 | 0.21 |
| +8 | 34 | 34 | 1.05 | 1.04 |

The count of failures came out as forecast at all 21 errors. Flight by flight, the
outcome was forecast for 956 of the 960 flights with an error, and for 140 of the 144
at the three errors where some descents land and some do not; the four it missed
touched down within 0.03 m/s of the limit. Above zero the forecast speeds are within
0.02 m/s (RMS) of the flown ones at every error: an offset in what guidance is told
does here what ground higher by the same amount would do. Below zero they miss by up
to 0.22 m/s and the touchdown times by up to 1.8 s. The extrapolation kept the last
descent rate, 0.44 m/s, and the flown descents went on at about 0.5 m/s, near the
software's floor on the commanded rate. It called "all land" there, and all did.

The forecast is a test of the mechanism: the outcome is set by where touchdown cuts a
swing that the error leaves as it was. It reuses the same 48 descents, so it is not
independent evidence about any others. `results/analysis/numbers.json` has, for every
error, the touchdown times and the count failing each limit of the criterion.

What the table says about the lander:

- Told 1 m too high, it touches down about 2.2 s early and all 48 descents fail, each
  on horizontal speed alone. The same holds at every error tested from +1 to +4 m. At
  +0.5 m 2 of 48 fail; at +0.25 m none.
- At +6 m all 48 land again, at a median of 0.21 m/s: touchdown now falls near the
  swing's previous reversal. At +8 m 34 fail. The outcome comes and goes with the
  error, as it can when the ground samples a swing at a moving instant.
- Told too low, the lander touches down later, about 2 s for each metre, and all 48
  land at every error down to −8 m. At −5 and −6 m the swing's next peak brings all
  96 flights to between 0.86 and 0.92 m/s.

![How wrong can the altimeter be?](figures/altitude_en.jpg)

A design that lands slower depends on the instant too. In the A/B of section 8 the design
with attitude gain 0.050 touches down at a median of 0.03 m/s, the default at 0.72.
`altimeter_damped` flies 12 of the errors on it, the same 48 descents at each. I had
no trace of this design, so before the flights I wrote only an expectation: it lands at
+0.5 and +1 m and fails somewhere between +2 and +4 m. Flown: all 48 land at every
error from −6 to +2 m, all 48 fail at +3 and at +4 m, and all 48 land again at +6 and
+8 m. Its low speed is a touchdown that falls on a reversal of a swing of the same
kind: with no error these 48 descents touch down at 0.02 m/s, with 1 m of error at
0.40, with 2 m at 0.78, with 4 m at 1.13. It takes eight times the error the default
design does (+2 m against +0.25 m, the largest tested errors at which all 48 land),
and at +3 m it fails every time. The touchdown speed at zero error says where in the
swing a design lands. It does not say how much room there is around that point.

### A fourteenth input

What landing rate does that make? It depends on how large the error is, and nothing
in the example says. `fourteenth` states an assumption and then does what section 4
did. It is 600 independent draws of the 13 dispersions at the default gains, each
with an altimeter error drawn from a normal distribution with mean 0 and a standard
deviation of 0.5 m. The 0.5 m is my choice, made so that 600 flights could tell a
right forecast from a wrong one. It is not a property of any sensor.

I forecast every row before the flight (`campaigns/fourteenth/prediction.json`): the
speed the plane fitted to the 400 development runs gives for the row's 13 inputs,
plus the median change the altimeter sweep measured at the row's error. That made 66
failures in 600. Flown: 65, with no run unaccounted.

| drawn error, m | runs | fail: forecast | flown |
| --- | ---: | ---: | ---: |
| up to +0.25 | 406 | 0 | 0 |
| +0.25 to +0.5 | 80 | 0 | 0 |
| +0.5 to +0.75 | 66 | 23 | 22 |
| +0.75 to +1 | 30 | 25 | 25 |
| over +1 | 18 | 18 | 18 |

The outcome was forecast for 593 of the 600 rows, and the touchdown speed to within
0.014 m/s (RMS) on the 586 rows with an error above −1 m, the range the forecast was
written for. All 65 failures are too fast horizontally and inside every other limit.
The smallest error that failed is +0.54 m; the largest that landed is +0.80 m. These
are fresh descents: the forecast comes from other records, and none of the 600 draws
was flown before.

A second forecast, from the sweep's pass shares alone, gave 61.5 ± 4.2 failures for
these rows and a landing rate of 91.5% for the population. The plan drew 114 errors
above +0.5 m where a normal distribution of this width gives 95 on average, so these
600 are a little harder than the population they were drawn from. A forecast for the
rows as drawn allows for that; the certificate below does not need to.

```
claim        P(soft landing) for the descent controller at its default gains, over the dispersion population in campaigns/population.toml and an altimeter error drawn from a normal distribution (mean 0, standard deviation 0.5 m)
confidence   95%
unit         run, drawn independently

record       600 planned runs: 535 pass, 65 fail, 0 unaccounted

pass rate    observed 89.167%
             at least 86.851% at 95% confidence (exact, one look at the planned size)
             at least 84.948% at 95% confidence (valid at every look)

claim     one look       failures  clean units   every look     decided 
          at this size   allowed   still needed  in plan order  after   
80%       certified      103       -             certified      171     
90%       inconclusive   47        192           inconclusive   600     
95%       refuted        20        -             refuted        42      
99%       refuted        1         -             refuted        7       
```

The exact upper bound is 91.2%. The test that looks after every run refutes the 99%
claim at the seventh run, on the plan's second failure, and the 95% claim at the 42nd.

So the same design, criterion and reading give two certificates. Over the 13
dispersions with an altimeter that has no error, P(soft landing) is at least 99.91%.
With a fourteenth input from the distribution I chose, it is between 86.9% and 91.2%.
In the paper's terms the two campaigns have different estimands, and neither number is
wrong. No number of runs turns the first into the second. A campaign counts what
happens over the population it is given.

### Three more things outside the box

- *The design.* Section 2: with the other gains at their defaults and guidance at its
  shipped rate, lowering the attitude gain from 0.040 to 0.037 fails all 20 descents of
  the sweep; at 0.038 all 20 land, the fastest at 0.993 m/s. Across the 3,400 dispersed
  runs the touchdown speed spans 0.61 to 0.86 m/s; one percent of attitude gain moves
  it by about 0.04.
- *The harness.* A timed-out exchange changed the flight in 4 of the 10,461 descents
  flown on 12 workers and in 2 of 48 on 24 (sections 4 and 6). All six still met the
  criterion, and the runner scored them as passes. Fifteen more, 14 plan rows and one
  re-flight, never exchanged with their flight software at all: they flew with no
  guidance, crashed, and were scored as failures (section 6).
- *The guidance rate.* The exchange with the flight software runs at 8 Hz as shipped
  (about 3,725 exchanges a run). The example's documentation describes 24 Hz, which
  the same code reaches when telemetry is set to 120 Hz. Flown that way on the same 48
  draws, every touchdown is slower, by 0.042 m/s at the median (`replay_24hz`).
  `cliff_24hz` then flies the four gains around the edge of section 2 at that rate.
  From the 0.042 m/s I forecast that 9 of the 20 descents at 0.037 would land, or 4
  to 11 allowing for the spread of the change; 8 did, where none lands at 8 Hz. No
  descent lands at 8 Hz and fails at 24 Hz.

A dispersion spec earns its landing rate by containing what can fail the design. This
one varies thirteen inputs, and no sampled combination of them failed it. The rate over
them answers the question the spec asks. What the 3,400 runs had to say beyond it was
the margins of section 4, the timed-out run, and the traces, and the traces pointed at
an input the spec does not have. One metre of it fails every descent tested. The next
section asks Apollo 11's record how large that input was, and how long it lasted.

## 6. The altitude error Apollo 11 flew with

The metre of section 5 is a number I picked. This section asks Apollo 11's records what
altitude error the lunar module actually flew with, whether it put that landing at
risk, and what the example does with it. The record is the landing radar's range every
two seconds, from TRW's tables of the descent telemetry, which the example ships. The
Mission Report and NASA TN D-6846 give the events. The flight program Apollo 11 flew,
Luminary 099, gives the arithmetic; Apollo 11's own pad load (the LM Data Book's erasable
load for Luminary 99) gives its constants; and a TRW report quotes the radar's specified
accuracy. `analysis/landing_radar.py` says where each number comes from.

### What the record shows

The computer did not take the radar's range as its altitude. A reading is a slant range
along a beam 20.4° off the antenna's axis, which on Apollo 11 the radar had already
corrected for Doppler (its pad load sets RADSKAL and SKALSKAL to zero, and LUMINARY Memo
85 says what that means). The program turned the range into an altitude with the LM's
attitude, then moved its own altitude 0.35 × (1 − h / 50,000 ft) of the way toward it at
every reading (`SERVICER.agc`; the weights are in Apollo 11's pad load and are Apollo
10's). Done the same way with the gimbal angles in the telemetry, the reading at high
gate gives 7,099 ft, where the Mission Report has 7,129. That is not an independent
check: the signs of the gimbal rotations, which the program's comments do not give,
were chosen to make it match. Apollo 11's calibrated antenna angles are within 0.2° of
the nominal ones and move no altitude below by more than 0.1 ft.

Two errors stand out, and they are different in kind.

- **At lock-on: 670 m, removed within a minute.** When the radar locked on, at 37,000
  ft, the computer's altitude was 2,200 ft (670 m) higher than the radar's, "indicating
  that the LM was actually low" (TN D-6846, which puts it down to terrain; the Mission
  Report says about 2,800 ft, agreeing with an error already suspected from the Doppler
  residuals). The crew enabled updates at 102:38:45, 54 s after lock-on, and both
  sources say the difference converged within 30 seconds, to about 100 ft (TN D-6846).
  Replayed along the example's reference, the program's weighting is slower than that:
  it leaves 588 m after the first update and 54 m 30 s later, comes within 100 ft after
  38 s, is under 1 m from t = 122 s and gone from t = 180 s.
- **Near the ground: at least half a metre.** From P66 (102:43:22) to touchdown
  (102:45:39.9) the record has 52 fresh readings and 6 that repeat the one before; the
  Mission Report lists two radar dropouts in that time, of 10 s and 4 s, and the record
  has gaps of 18 s and 10 s around them. Every rate the crew called in this phase is a
  rate down (ALSJ), so I take the truth to be some descent that never climbs. The
  closest such descent passes through 41 of the 52 readings and leaves them 0.58 m RMS
  off it. Any other leaves more, so the radar's error over this phase was at least 0.58
  m RMS, at least 1.11 times the specified standard deviation (three standard
  deviations are 1.4% of the range plus 5 ft). Two readings 4 s apart, 10.7 and 6.7 s
  before touchdown, climb by 16.6 ft, so one of them is off by at least 2.5 m whatever
  the truth was; the beam then met the ground within 3 m of the point below the LM, too
  close for the ground to account for 5 m. Through the program's weighting the readings
  leave its altitude 0.19 m RMS off that same descent, between −1.03 and +0.49 m.
- **What the record cannot show: an error that lasts.** A constant offset moves every
  reading alike and leaves no scatter, so the 0.58 m is a floor on the part that changes
  and says nothing about the part that holds. To see that part, a reading has to be
  compared with a height known some other way, and the only one is at touchdown. The
  Mission Report times the landing, 102:45:39.9, from the body-rate transients of the
  footpads touching (section 5.4). The last reading, 0.68 s before, puts the antenna 9.0
  ft above the ground at that instant; less the antenna's height above the footpad
  soles, that is the radar's offset at touchdown. That height is in none of the
  documents I found. The specification gives one accuracy, with no split into what is
  constant and what is not. And the beam meets the ground away from the point under the
  LM: 13.8 m away at the first reading below 40 m, and between 1 and 31 m over the
  final phase. Ground that is higher or lower there than under the LM is an error
  that lasts as long as the beam stays on it, and the ground at the site was not flat
  (the LM came to rest tilted 4.5°, Mission Report section 11.1.3). In the PEARL flight
  tests at White Sands in 1968, a helicopter pass over Little Burro Peak gave slant-range
  errors of up to about 180 ft at ranges near 2,000 ft, through much of a 50-second
  pass, against a three-sigma specification of 31 to 50 ft (TRW Task E-34E, Table 3).

### Did it put Apollo 11's landing at risk?

Not as flown, by either error. The lock-on difference was the kind the procedures were
built for. It was in the safe direction: with the LM lower than the computer thought,
TN D-6846 says, updating brings "no excessive rates", and it calls the difference small.
What the mission rules guarded was that updating begin at all: without it they called
for an abort at a computed altitude of 10,000 ft, whatever the difference, because
"the descent cannot be safely completed" on the computer's navigation alone. Updating
began at 31,600 ft and the difference converged within 30 seconds, nearly six minutes
before touchdown.

The errors near the ground had no path through the computer's throttle loop. From P66
the computer throttled to hold a rate of descent set with the commander's switch, 1
ft/s a click, and the commander steered by hand; its altitude was not in that loop
(`LUNAR_LANDING_GUIDANCE_EQUATIONS.agc`). They reached the landing only through the
crew, in the altitudes and rates Aldrin called out. The engine was shut down after the
contact light, which comes on when a 67-inch probe below a footpad touches the surface,
not at a computed altitude.

### What the example does with it

The example's guidance keeps altitude in its loop to the end. Once the altitude it is
told is under 40 m, a test it makes afresh at every exchange, it nulls the horizontal
speed but goes on bringing that altitude to its reference, a mode its source calls "P66
semantics". So it is exposed where Apollo 11 was not, and section 5 found it exposed to
a constant offset. Three campaigns feed it Apollo 11's errors and the specification's,
on the 48 descents of the replay plan (`radar_replay`, `lockon_replay`, `spec_noise`).
Before each was flown I wrote down what every descent would do (`scripts/predict.py`,
`campaigns/*/prediction.json`), by the mechanism of section 5: the error moves the
vertical path, and touchdown samples the swing at another instant.

| altitude error fed to guidance | from | flights | fail: forecast | flown | change in touchdown speed, m/s | change in touchdown time, s |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Apollo 11's readings, each held until the next | P66 | 48 | 0 | 0 | +0.011 to +0.014 | −0.075 to −0.050 |
| the same, as the program's weighting carried them | P66 | 48 | 0 | 0 | −0.021 to +0.005 | −0.025 to 0 |
| 670 m at lock-on, removed on Apollo 11's schedule | lock-on | 48 | 0 | 0 | −0.044 to +0.072 | −0.250 to +0.200 |
| the same, with updates begun only at 10,000 ft | lock-on | 48 | 0 | 0 | −0.332 to +0.072 | −1.750 to +0.175 |
| a new error of the specified size every 2 s | P66 | 192 | 0 | 0 | −0.238 to +0.230 | −0.675 to +0.650 |

The changes are against the same descents flown with no error (`replay_w12_a`). The
last row is 4 draws of the noise on each descent.

Every outcome came out as forecast: 384 flights, no failure forecast and none flown. The
two replays of the record barely move a descent, and the forecast speeds are within
0.004 and 0.007 m/s (RMS) of the flown ones. The noise moves the touchdown speed by up to
a quarter of a metre per second, through the 40 m switch: noise near 40 m moves when,
and how steadily, the nulling begins. It brings two flights within 0.05 m/s of the limit
(the fastest at 0.981 m/s), and its forecast is within 0.018 m/s RMS, 0.057 at worst.

The lock-on error does something else. In the example it starts at lock-on: told it is
670 m higher than it is, the guidance descends faster to bring the told altitude down
to its reference, which puts the lander low, then holds back as the radar removes the
error. On Apollo 11 the LM was already low when the radar locked on; only the removal
here is Apollo 11's. Over the descent the altitude is 332 m RMS from the reference,
against 177 m with no error (medians of the 48), and in 7 of the 48 (5 more than with
no error) the guidance takes the engine off its fixed throttle point within the first
second. By P66 the error has been gone for minutes, and the touchdown speed moves by at
most 0.072 m/s. With updates begun at 10,000 ft, the correction ends 55 s before P66,
the altitude is 499 m RMS from the reference, and touchdown moves by up to 1.75 s and
its speed by up to 0.33 m/s. The forecast had those speeds poorly (0.087 m/s RMS, 0.26
at worst). It had named its weakest assumption, that the vertical command is met, but
had not predicted the miss: until the throttle-down the engine is held at its fixed
throttle point, and the command is not met. Not one of the 96 failed, and none was
forecast to.

### Size, or how long it lasts

The specified standard deviation near the ground is 0.49 m at touchdown, 0.52 m at 10 m
and 0.66 m at 40 m, and the radar's scatter was at least 1.11 times it. The 0.5 m I
picked for the fourteenth input is that size. Two campaigns had flown an error of about
that size, with opposite results:

| campaign | altitude error | flights | fail | failure rate, 95% confidence |
| --- | --- | ---: | ---: | --- |
| `spec_noise` | new every 2 s from P66, the specified size | 192 | 0 | at most 6.1% with the 48 descents as the units (1.55% if the 192 flights were independent) |
| `fourteenth` | constant, standard deviation 0.5 m | 600 | 65 | at least 8.8% |

The two differ in more than how long the error lasts: in when it starts, in its size
near 40 m, and in their descents (48 against 600 fresh draws). `persistence` changes how
long it lasts and nothing else. It flies the 48 descents of the replay plan, each with
four draws of an error of standard deviation 0.5 m, applied from lock-on and redrawn
every 2 s as a first-order Gauss–Markov process: each value keeps exp(−2 s / τ) of the
one before, and fresh noise tops it up to the same size. The correlation time τ is 0 (a new
error every 2 s), 6, 20 or 60 s, or the whole descent (the first draw held). The same
random numbers drive every τ, so each descent and draw meets one sequence of noise,
smoothed more or less. That is 960 flights, and before they flew I wrote down what each
would do, with the model of the replays.

| correlation time τ | kept per reading | fail: forecast | flown | descents with a failure | fastest touchdown, m/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0, a new error every 2 s | 0 | 0 | 0 | 0 | 0.98 |
| 6 s | 0.72 | 3 | 1 | 1 | 1.03 |
| 20 s | 0.90 | 12 | 12 | 11 | 1.15 |
| 60 s | 0.97 | 16 | 16 | 12 | 1.22 |
| the whole descent, the first draw held | 1 | 22 | 22 | 19 | 1.21 |

Each row is 192 flights, the 48 descents with four draws each; a descent counts once
in the fifth column however many of its draws fail.

At one size, how long the error lasts decides how many flights fail: none with a new
error every 2 s, 12 of 192 with a correlation time of 20 s, 22 with the error held. The
rise comes between 6 and 60 s, where the forecast's claim put it. The forecast missed 4
of the 960 outcomes, each of them forecast within 0.011 m/s of the limit, and its
speeds are within 0.019 m/s RMS of the flown ones at every τ (0.057 at worst).
All 51 failures were too fast horizontally, and on no other limit. No run went
unaccounted: every one exchanged with its flight software, and none timed out. Each also
reports the noise it applied, and its seed, size, persistence and error at the last
exchange are the ones its plan row gives (`scripts/collect_result_fields.py`). With the
error held, the outcomes are the ones section 5's flown sweep gives with no model at
all, each descent's speeds at the swept errors either side of its draw joined by a
straight line: 192 of 192, within 0.0012 m/s RMS. And no flight that fails at 6, 20 or
60 s fails when the same draw is held. At those correlation times the error in the last
minutes is all but independent of the first draw, which is the one held.

The guidance follows its reference altitude with a slow time constant of 22.5 s, set by
its gains (0.04 per second on the altitude, 0.45 per second on the rate). An error that
changes every few seconds is averaged away, except through the 40 m switch; one that
holds for a minute or more is followed, and moves the touchdown by about 2.2 s a metre,
as a constant does.

So the record grounds the size of the radar's error near the ground, at least the
0.5 m I picked, and it cannot say how much of that error lasted. `persistence` shows
that for this design the duration, not the size, sets the landing rate. What would
settle the lasting part is what the record does not have: the antenna's height above
the footpad soles, which turns the last reading into the radar's offset at touchdown;
the radar's bias, stated apart from its noise; and the ground under the beam. A sensing
model for this example needs three parts with three time scales: a large error at
acquisition that the filter removes (Apollo 11's: 670 m, gone within a minute), noise
at every reading (the specification's size), and an error that lasts, with a stated
correlation time. Of the three as flown here, only the last failed a descent.

### The example's altitude file

The record says one more thing, about the example itself. Its file of Apollo 11's
altitude (`apollo11_altitude_raw.csv`), to which its reference trajectory is fitted,
holds the radar's slant range: 215 of its 216 values equal the range in the telemetry at
the same time stamp, to a hundredth of a foot, and the other differs from it by 300 ft,
in one digit (at t = 304 s). Slant range is longer than altitude, by 0.3 to 10.5%
between P66 and touchdown; at high gate the reference is 7,214 ft where the Mission Report has 7,129.
So where section 1 says altitude, it means the reference's, which is the radar's range
smoothed. The comparisons there are with the reference and stand as such.

### What went wrong in the rig

These campaigns ran while an interactive session of the example held its default ports,
so they were flown on shifted ones. The first choice put worker 0's guidance socket on
UDP port 10012, which a Windows program (NVIDIA's `nvcontainer`) had held on 127.0.0.1
for a week. WSL's mirrored networking shares ports with Windows, and neither `ss` in
WSL nor the runner's port check lists Windows' sockets. Each of that worker's runs
logged `OSError: [Errno 98] Address already in use` as a warning at every guidance
step, flew the whole descent with no flight software, crashed, and was scored as a
failure: 5 runs of `radar_replay`, 9 of `spec_noise`, and one of a re-flight
(`results/radar_replay/port_conflict.txt` has the log lines and the port's owner).
Nothing in the runner's summary sets them apart from real failures. In the results
they stand out by `udp_exchanges = 0`, and by touchdowns at 148 to 347 s at 21 to 438
m/s horizontally, which no flown descent comes near.

`mccert.campaign` did not catch them at first. Its rules covered runs whose exchanges
time out, not runs that never exchange at all. So, plainly: I added a rule after seeing
these failures, and it turned 14 recorded failures into unaccounted rows, which were
flown again and landed. The rule is that a run with no guidance exchange is
unaccounted. It reads a count the run logs, `udp_exchanges = 0`, not the run's outcome,
and like every unaccounted run such a row counts as a failure when certifying and as a
pass when refuting, so it cannot help either verdict. The 14 rows, and the two of
`radar_replay` that had one exchange time out each (both among the first twelve to
start), were flown again from their plan rows (`repairs/`), and all 16 landed.
`lockon_replay` and `persistence` were flown from the start on ports checked free on
both sides. Without the rule, the two campaigns would have read as 5 and 9 failures of
the flight software.

## 7. Where the swing comes from

Section 5 found that a soft landing here is a touchdown that falls in the right part of a
swing. Below 40 m the horizontal velocity rings with a 33-second period, and one metre of
altimeter error moves touchdown onto the fast part of it. This section asks where the
swing comes from, and whether Eagle would have had it. In short, it comes from the
example's attitude loop, which is no faster than the guidance loop it serves. On Eagle's
moments of inertia, with the same gains, the swing dies out much faster. With a port of
Luminary 099's attitude autopilot it is gone. Either way, one metre of altimeter error no
longer decides a landing.

That rests on 14 campaigns and 2,256 flights of the 48 descents of `replay`: 13 campaigns
fly each descent with no altimeter error and with +1 m, one at 21 errors from −8 to +8 m.
Each arm changes the example in a working copy; `apollo/` is not changed. Before each arm
flew I wrote down what it would do.
[`experiments/eagle_inertia`](experiments/eagle_inertia/README.md) has the forecasts,
their hashes and the times they were written, with every script, log and record.

![Is the 33-second swing the lunar module's?](figures/swing_en.jpg)

### The example's lander is harder to turn than Eagle

![Is the simulated Eagle as hard to turn?](figures/inertia_en.jpg)

`sim.py` gives the lander moments of inertia of 78,000, 72,000 and 45,000 kg·m² (roll,
pitch, yaw), described as "representative" of "a 7m tall, 4m wide vehicle", and scales
them with mass as propellant burns. Its touchdown mass is Eagle's to within 5%. Its pitch
inertia at touchdown is 2.57 to 2.62 times Eagle's 18,530 kg·m² (Apollo 11 Mission
Report, Table A-I) across the 3,400 certified descents; roll is 2.35 to 2.39 times
Eagle's, yaw 1.74 to 1.78. Attitude is held by a PD in the sim whose damping was "sized
for ~0.85 damping ratio" against that inertia. At nominal touchdown its pitch loop has a
natural frequency of 0.239 rad/s and a damping ratio of 0.913.

Three arms separate the inertia from the gains:

- `base`: the example as shipped;
- `A`: each axis's inertia scaled to Eagle's at nominal touchdown (in pitch, from 48,078
  to 18,530 kg·m²), the gains unchanged, which makes the pitch loop faster and
  overdamped (0.385 rad/s, damping ratio 1.47);
- `B`: Eagle's inertia with the gains scaled by the same factors, which leaves the loop
  as shipped.

| arm | fail of 48: no error | +1 m | median horizontal speed at touchdown, m/s: no error | +1 m | change from the 1 m, paired | swing period | each peak over the one before | RCS propellant used |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` | 0 | 48 | 0.712 | 1.095 | +0.385 | 33.2 s | 0.68 | 24.7 kg |
| `A` | 0 | 0 | 0.322 | 0.348 | +0.027 | 34.5 s | 0.40 | 8.7 kg |
| `B` | 0 | 48 | 0.710 | 1.095 | +0.387 | 33.2 s | 0.68 | 9.8 kg |

The swing is measured on the 48 flights with no error, from the peaks of the downrange
velocity after 410 s: the period is twice the median time between successive peaks, and
the ratio is the median of each peak over the one before, half a period earlier. The
change from the 1 m is the median, over the 48 descents, of the touchdown speed with the
error minus the speed without it.

B flies as the example does, to within 0.025 m/s, on 0.39 to 0.42 of its RCS propellant.
What sets the swing is the gains relative to the inertia. A's swing loses 60% of its
amplitude every half cycle instead of 32%, so moving the touchdown no longer finds a fast
part of it: a metre of error moves A's touchdowns by 0.027 m/s (median), against 0.385 as
shipped. Flown over the whole altimeter sweep of section 5, 21 errors from −8 to +8 m on
the same 48 descents, A fails 0 of 1,008 flights; as shipped, 304 of the same 1,008 fail.
A's fastest touchdown is 0.77 m/s, at +8 m.

![With Eagle's inertia, does the altimeter error still matter?](figures/altitude_inertia_en.jpg)

My first forecast (`prediction.json`, from the pitch loop linearized at touchdown) had B
fly as shipped, and A fail 36 of 48 at +1 m with a shorter, better damped swing (30 s,
damping ratio 0.18). B came out as forecast. Two of its 96 flights differ from the
shipped ones by more than the 0.02 m/s the forecast allowed, by 0.021 and 0.025 m/s;
each touches down one 0.025 s step away from its twin. A had the direction and not the
size: no flight failed, and the swing came out longer and more damped (34.5 s, damping
ratio 0.28). For the sweep (`sweep_prediction.json`) I read
A's touchdowns off its own error-free traces, as `scripts/predict.py` does in section 5,
and forecast no failure at any error. None failed, and each forecast touchdown speed was
within 0.015 m/s of the flown one. Above zero that method reads touchdown off a descent
already flown, which leaves little to get wrong. The test is the half below zero, where
it runs a fitted swing up to 16 s past the end of the trace; there it was within 0.007
m/s.

### Two loops of one speed

The guidance nulls horizontal speed with a proportional loop (`HSPEED_GAIN`, 0.25 per
second) that acts through attitude. It asks for an acceleration, the attitude loop tilts
the lander to give it, and the tilted thrust accelerates the lander. If the tilt came at
once, a speed error would die away with a time constant of 4 s and never overshoot. The
attitude loop puts a second-order lag inside the speed loop. Linearized near touchdown,
the pair is the third-order loop

```
s³ + 2ζω s² + ω² s + 0.25 ω² = 0
```

where ω and ζ are the attitude loop's natural frequency and damping ratio. With the
shipped loop (ω = 0.239 rad/s, ζ = 0.913) its complex pair has a period of 32.9 s and
keeps 0.65 of its amplitude every half cycle; flown, the swing is 33.2 s and 0.68. The
attitude loop is no faster than the loop it serves (0.239 against 0.25), and two loops of
one speed, one inside the other, ring together.

A faster attitude loop should then remove the swing. The bandwidth arms test that on
Eagle's inertia: the PD's natural frequency stepped to 1.25, 1.611, 2.5, 4.2 and 6.3 times
the shipped one, its damping ratio kept at 0.913, the same 96 flights each. Before they
flew I wrote down from the model what each swing would be (`bandwidth_prediction.json`).

| attitude loop, rad/s | × the speed loop | swing forecast: period, each peak over the one before | flown | median touchdown speed, m/s: no error | +1 m | change from the 1 m, paired | RCS propellant used |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| 0.239, as shipped (`B`) | 0.96 | 32.9 s, 0.65 * | 33.2 s, 0.68 | 0.710 | 1.095 | +0.387 | 9.8 kg |
| 0.299 | 1.2 | 29.0 s, 0.53 | 29.2 s, 0.54 | 0.021 | 0.243 | +0.227 | 11.1 kg |
| 0.385 | 1.5 | 25.4 s, 0.39 | 25.5 s, 0.41 | 0.110 | 0.095 | −0.016 | 13.7 kg |
| 0.598 | 2.4 | 20.9 s, 0.20 | 20.8 s, 0.21 | 0.001 | 0.000 | −0.001 | 20.4 kg |
| 1.005 | 4.0 | 19.7 s, 0.03 | 19.2 s, 0.04 | 0.000 | 0.000 | 0.000 | 28.4 kg |
| 1.507 | 6.0 | no swing | no swing | 0.000 | 0.000 | 0.000 | 35.1 kg |

\* The model applied to the shipped loop after it had flown, as a check.

All five swings came out as forecast, within 0.5 s and 0.02, and no flight failed. Once
the attitude loop is 2.4 times as fast as the speed loop, a fifth of the swing is left
after each half cycle; at 4 times, 4%; at 6 times there is no swing. The touchdown speeds
were forecast well for the three fastest arms. At 1.25 times the model put the effect of
a metre of error at 0.055 m/s, and it was 0.227. The model integrates the loop from 380 s
on A's traces, a limitation the forecast itself named, and on the arms already flown it
had shown the same bias for slow loops: as shipped it gives 16 failures at +1 m, not 48.

The swing is not set by the attitude loop's lag alone. At 1.25 times, the lag 2ζ/ω is
6.1 s, shorter than A's 7.6 s, and that arm still swings more than A (0.54 of each peak
left against 0.40). It takes the whole third-order loop, ω and ζ together, to say how
much a design swings. The price of a faster loop is RCS propellant, which the sim
burns in proportion to torque: 20 to 35 kg a landing for the fastest three arms, against
10 kg for the shipped loop on Eagle's inertia.

### Luminary 099's autopilot

Eagle did not fly a PD. Its attitude was held by the digital autopilot of Luminary 099,
the lunar module's flight software: on/off jets, timed every 100 ms, and in powered
descent a trim gimbal that tilts the descent engine at 0.2°/s. `lm_dap.py` ports the parts
that matter here from the AGC source, each cited by file and line. They are the jet-time
law (TJETLAW) with its mass-dependent parameters (1/ACCS, 1/ACCONT), pitch and roll on the
skewed U and V axes, the AGC's jet timing, the trim gimbal's law (GTS), and the estimator
that derives body rates and the offset acceleration (AOS) from the IMU's quantized angles.
`test_lm_dap.py` checks the port against cases worked from the source, and the version the
sim runs against a line-by-line reference, tick by tick. Three arms add it in steps, each
on Eagle's inertia:

- `D`: the jets alone, with the 1.0° deadband that P63 sets, the true body rates and no
  trim gimbal;
- `DG`: D with the trim gimbal, and Luminary's logic for handing each axis to the gimbal
  or the jets;
- `DGE`: DG with the rates and AOS from Luminary's own estimator, which the autopilot
  reads instead of the truth.

An on/off autopilot has no single natural frequency. As a stand-in I measured ω₉₀, the
frequency at which pitch lags a sinusoidal command by 90°, on a model of Eagle at
touchdown, with the command updated every 125 ms as the guidance updates it. For a
second-order loop ω₉₀ is the natural frequency: A's PD gives 0.38 rad/s, the 4.2 and 6.3
times arms 0.96 and 1.42.

| ω₉₀, rad/s, at a command of | 0.25° | 0.5° | 1° | 2° | 3° | 5° | 10° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `D` | – | – | – | 1.25 | 1.30 | 1.20 | 0.95 |
| `DG` | 0.75 | 0.60 | 0.47 | 0.38 | 0.93 | 1.07 | 0.92 |
| `DGE` | 0.66 | 0.55 | 0.44 | 0.37 | 0.85 | 1.07 | 0.90 |

– : no jet fires.

| arm | fail of 96 | median horizontal speed at touchdown, m/s: no error | +1 m | forecast | the 33 s swing | RCS propellant used |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| `D` | 0 | 0.054 | 0.052 | 0.056, 0.054 | gone; a 12 s limit cycle of ±0.06 m/s | 36.3 kg |
| `DG` | 0 | 0.0008 | 0.0008 | 0.0004, 0.0004 | gone | 26.9 kg |
| `DGE` | 0 | 0.008 | 0.007 | 0.002, 0.003 | gone; an 8.5 s wiggle of a few mm/s | 27.6 kg |

D's jets are fast. For a 3° command ω₉₀ is 1.30 rad/s, between the 4.2 and 6.3 times
arms, and the flights look like theirs: there is no 33 s swing, and a landing takes 36 kg
of RCS propellant, as at 6.3 times. Below 1.57° of pitch error no jet fires (the deadband
applies on the U and V axes, onto which a pitch error projects at 0.64). So the speed
loop settles into a limit cycle instead, 12 s long and ±0.06 m/s, as forecast, and that
sets the touchdown speed at about 0.05 m/s. A metre of error moves touchdown along that
cycle: by −0.001 m/s at the median, by up to 0.05 m/s in single descents. The forecast
had the limit cycle's size and not its phase: flight by flight, forecast and flown
speeds are uncorrelated (r = −0.04).

The trim gimbal is slow. DG's ω₉₀ falls as the error grows, to 0.38 rad/s at 2°, which is
A's, inside the range where the PD arms swing. The swing still does not come back,
because in these descents the error never stays there. The large turn after the 40 m
switch is flown on jets (29° of tilt at its peak, median), and from 425 s the tilt is a
hundredth of a degree (median), where the gimbal's ω₉₀ is about 0.75 rad/s, three times
the speed loop. The gimbal's law has no deadband, so D's limit cycle goes too: touchdowns
come at 0.0008 m/s, and after 425 s 71 of the 96 flights fire no jet. The gimbal never
turns more than 1.04°.

DGE gives the autopilot only what Luminary could know. Its rates are differenced from the
IMU's angles in steps of 0.107°/s every 100 ms and corrected by a trap filter, and its
AOS comes from the gimbal's drive and the trap corrections. That slows the gimbal a
little (at 2°, 0.37 rad/s instead of 0.38) and loosens the hover. Touchdowns come at
0.008 m/s, each of the 96 faster than in DG, with an 8.5 s wiggle of a few millimetres
per second that neither grows nor decays. In the hover the true pitch rate (0.030°/s RMS)
is smaller than the estimator's error (0.034°/s RMS). The forecast had what matters (no
failure, no swing, the gimbal and the RCS within 10%), and it put the millimetre-scale
numbers 2 to 4 times too low. It also had the trap corrections at less than half,
mostly because in its model the roll axis never moved.

### Eagle's centre of gravity, and what the guidance assumes

The example's thrust passes through the centre of gravity. Eagle's did not. Table A-I puts
its centre of gravity off the engine's axis by 1.6 in along the LM's Z axis and 0.4 in
along its Y axis at landing (0.8 and 0.2 in after DOI), and the trim gimbal kept the
thrust through it. `DGEC` adds that offset to DGE, interpolated with mass, and starts the
gimbal at the trim: −1.46° in pitch and +0.36° in roll at the start, −1.52° and +0.38° at
touchdown.

The autopilot hardly notices. The gimbal sits at the trim (from 440 s, within 0.01° on
average), the 33 s swing stays away, and RCS use, the estimator's errors and the trap
corrections are DGE's. The guidance does notice, because it takes the body axis for the
thrust axis, and with the gimbal at trim the two are 1.5° apart. In the hover the body
leans back 1.57° so that the thrust stands vertical, and the guidance counts the 1.52°
between body axis and thrust as a braking acceleration of g tan 1.52° that it is not
getting. Its speed loop is proportional, so it settles where 0.25 v = g tan 1.52°: 0.17
m/s forward, and 0.04 m/s sideways for the roll offset. Flown, the drift after 440 s is
0.176 and 0.045 m/s (medians), and touchdowns come at 0.18 m/s against DGE's 0.008. All 96
still land softly. The forecast had 0.178 and 0.180 m/s at touchdown; flown, 0.182 and
0.181.

The drift moves the landing site too. Paired with DGE, DGEC comes down 100 m further
downrange (median; 33 to 185 m across the 96) and 24 m to the side (17 to 30 m). 41 m of
that is made in the first 90 s, when the lander flies nearly flat and the same 1.5° tilts
the thrust upward: at 90 s it is 219 m higher than in DGE (median, from the full traces).
The guidance takes the altitude back, but from 120 s on the lander is 0.06 to 0.17 m/s
faster, and the guidance's position term is weak and fades out below 150 m.

`DGECT` changes the guidance instead. It receives the gimbal angles, low-passes them
(time constant 20 s) and turns its attitude command so that the thrust, not the body
axis, points along the acceleration it wants. Without the switch, the patched controller
answers bit for bit as upstream's (4,000 exchanges compared side by side). Flown:

- the drift is gone: 0.0002 m/s from 440 s (median);
- touchdowns come at 0.006 and 0.007 m/s (DGE: 0.008 and 0.007);
- paired with DGE, the landing site moves −0.4 m downrange (interquartile range −3.2 to
  +1.9 m) and +0.7 m crossrange (range −5.7 to +6.1 m), and 89 of 96 come down within
  10 m of their DGE twin;
- the body still leans back 1.56° in the hover, with the thrust vertical and no speed
  error holding it there.

Before the flight I wrote down six criteria, and five were met. The sixth asked that the
filtered angle stay within 0.1° of the trim after 380 s, a threshold I had set below the
forecast model's own 0.16°. It reached 0.175°, and the drift and the landing site were
unaffected.

I gave the guidance the thrust's direction rather than an integrator in its speed loop.
In the first 60 s of DGE and DGEC (from the full traces, as `predict_dgect.py` records
before the flight) the speed error is −6.3 to −7.4 m/s (median), the speed
feedback sits at its limit 65 to 74% of the time and the tilt at its 82° cap 32 to 68% of
it, and from 120 to 300 s both arms fly 0.5 to 0.7 m/s slower than the reference. An
integrator over the whole descent would wind up in the first minute and then act on that
offset; one below 40 m alone would take out the hover drift and leave the 100 m. The
cause was that the guidance did not know where its thrust pointed.

### What it says

- **The 33 s swing of
  [elodin-sys/elodin#1039](https://github.com/elodin-sys/elodin/issues/1039) is the
  example's tuning, not the lander's.** The PD that holds attitude is no faster than the
  speed loop it serves, and the inertia it was tuned on is 2.6 times Eagle's in pitch. On
  Eagle's inertia the same gains damp the swing; Luminary 099's autopilot, as ported,
  removes it.
- **The altimeter sensitivity of sections 5 and 6 belongs to the example as shipped.** As
  shipped, a metre of error moves every one of these 48 touchdowns by 0.36 to 0.41 m/s.
  With Eagle's inertia, or with Luminary's autopilot, it moves none by more than 0.05
  m/s. Sections 4 to 6 stand as statements about the example, not about Eagle.
- **Either of two changes takes the altimeter error out of the example's touchdowns, in
  these 48 descents.** Eagle's inertia with the shipped gains lands all 1,008 flights of
  the sweep, on about 9 kg of RCS propellant a landing. An attitude loop 2.4 times as
  fast as the speed loop leaves a fifth of the swing per half cycle, and a metre of error
  moves the touchdown speed by 0.001 m/s, on 20 kg. Neither has been flown over the
  3,400-descent population.
- **A model with Eagle's centre-of-gravity offset needs a guidance that aims the
  thrust.** The example's takes the body axis for the thrust axis, and 4 cm of offset is
  enough to make it hover at 0.18 m/s and land 100 m long.

## 8. Tools

Everything here works on any `elodin monte-carlo` campaign whose `results.csv` has a
`passed` column; nothing but `hooks/score.py` is specific to the lander.

**A certificate as a `post_campaign` hook.** Add two lines to a campaign file and the
campaign command itself fails unless the claim is certified:

```toml
[hooks]
post_run = "hooks/score.py"
post_campaign = "hooks/certify.py"
```

```sh
MCCERT_CLAIM=campaigns/hook/claim.toml elodin monte-carlo run apollo/main.py \
  --campaign campaigns/hook/campaign.toml --plan campaigns/ab_stock/plan.csv --out out/hook_pass
```

On 299 clean runs the 99% claim is certified (lower bound 99.003%) and the command
exits 0 (`results/hook_pass`). On 48 clean runs it exits 1: the record is clean, its
lower bound is 93.9%, and it is 251 runs short of the claim (`results/hook_short`). A
pass rate of 100% is not a pass.

**A gate that stops when it knows.** `scripts/run_sequential.py` consumes a plan in
batches and stops at the first batch where the claim is certified or refuted:

| design | planned | used | verdict on P ≥ 99% | wall time |
| --- | ---: | ---: | --- | ---: |
| default gains | 1,200 | 450 | certified | 9.6 min |
| attitude gain 0.036 | 1,200 | 30 | refuted | 42 s |

**A/B on common random numbers.** Fly the candidate on the baseline's own draws and
compare run by run (`python -m mccert compare`). Three candidates against the default
design, on the same 299 descents:

| candidate | lands | touchdown speed, paired change | verdict |
| --- | ---: | --- | --- |
| the gains of the stock run that tracked the Apollo altitude record best | 299 of 299 | −0.229 m/s [−0.231, −0.227] | no regression in 299 pairs: regression rate ≤ 1.0% |
| attitude gain 0.036 | 0 of 299 | +0.433 m/s | shown worse after 11 pairs |
| attitude gain 0.050 | 299 of 299 | −0.697 m/s [−0.702, −0.692] | no regression in 299 pairs; 5.9 kg more RCS propellant |

For the first two, pairing makes the speed comparison about 10 times as efficient as
two independent samples of the same size.

**Fail-closed accounting.** `mccert.campaign.load` joins `results.csv` to the plan.
A row that is missing, errored, timed out, flew with a timed-out guidance exchange, or
never exchanged with its flight software at all is unaccounted. It is never dropped: it
counts as a failure when certifying and as a pass when refuting, so no bookkeeping gap
can help either verdict.

## 9. Notes for Elodin

Found along the way, in case they are useful. Notes 1 and 11 have pull requests,
[elodin-sys/elodin#1030](https://github.com/elodin-sys/elodin/pull/1030) and
[#1057](https://github.com/elodin-sys/elodin/pull/1057), flown as arm PR of
[`experiments/eagle_inertia`](experiments/eagle_inertia/README.md#arm-pr-the-change-proposed-upstream).
Notes 2 to 10 are filed as issues: notes 2 and 10 as
[elodin-sys/elodin#1036](https://github.com/elodin-sys/elodin/issues/1036), note 3 as
[#1037](https://github.com/elodin-sys/elodin/issues/1037), notes 4 and 5 as
[#1038](https://github.com/elodin-sys/elodin/issues/1038), note 8 as
[#1039](https://github.com/elodin-sys/elodin/issues/1039), and notes 6, 7 and 9 as
[#1040](https://github.com/elodin-sys/elodin/issues/1040). Note 12, from section 7, is
not filed; section 7 also gives note 8 its cause.

1. **`hooks/report.py` drops failed runs from its denominator.** On the stock
   campaign, 23 landings in 30 runs, it prints `runs completed: 23/30`,
   `soft landings: 23/23`, `success rate: 100.000%`.
2. **A timed-out guidance exchange is silent.** `main.py` reuses the last command and
   the run is scored on whatever happens next. Exporting the count
   (this repository's `apollo/main.py` adds `udp_timeouts` to the result) and failing
   the run on any timeout would make worker count a performance setting only.
3. **The exchange runs at 8 Hz, not the documented 24 Hz.** It is gated on
   `tick % 5 == 0`, and `post_step` is called every third tick at the default telemetry
   rate, so only every fifteenth tick qualifies.
4. **The spec's attitude-gain range straddles an edge.** `attitude_gain` is sampled on
   [0.03, 0.06]. With the other gains at their defaults and guidance at the shipped
   rate, every descent of the sweep fails under 0.0374. The stock success rate is close
   to the share of that range above the edge (three quarters), and the edge is 6.4%
   below the default.
5. **`calibrate.py` narrows the spec around the best-fit run.** That moves design
   choices and dispersions together. Section 2 is the case for separating them.
6. **Throttle chatter.** The nominal run throttles down at 65 s for 4 s and at 76 s
   for 8 s before the real throttle-down at 103 s, and 18 of 400 dispersed runs command
   a throttle-down in their first second.
7. **P66 is placed at 102:43:46;** the Mission Report has 102:43:22.
8. **The soft-landing verdict depends on when touchdown happens.** Below
   `TERMINAL_NULL_ALT_M` (40 m) the downrange velocity rings with a 33-second period
   and a damping ratio of 0.12, and in the 48 descents traced its last swing is still
   over the 1.0 m/s limit a second or two before touchdown. The comment on that
   constant says the null is there so that "arriving early must not mean arriving with
   the reference's residual forward speed". With this much ringing, arriving early
   means arriving with the swing's speed: with 1 m added to the altitude supplied to
   guidance, 48 descents of 48 fail (section 5). The spec has no variable for what the
   flight software is told, so no campaign over it can show this. A per-run value in
   a plan's `meta.*` column reaches the sim through the run context, which is how
   `apollo/main.py` here applies the offset; a spec could draw sensing errors the
   same way. The comment calls the terminal mode "P66 semantics", but Apollo's P66
   held a rate of descent and left altitude out of the loop; the example keeps
   tracking its reference altitude with the altitude it is told, which is how an
   offset reaches the touchdown. Apollo 11's own radar errors, replayed, fail no
   descent. What this design is exposed to is an error that lasts: at a standard
   deviation of 0.5 m, noise drawn anew every 2 s fails none of 192 flights, noise with
   a correlation time of 20 s fails 12, and an error held for the whole descent 22
   (section 6). Section 7 finds the cause of the ringing. The attitude PD has a natural
   frequency of 0.239 rad/s at touchdown, no faster than the guidance's speed loop that
   acts through it (`HSPEED_GAIN`, 0.25 per second), so the two ring together. With
   Eagle's moments of inertia and the same gains (note 11), the 1,008 flights of the
   altimeter sweep all land; with an attitude loop 2.4 times as fast as the speed loop,
   or a port of Luminary 099's autopilot, the swing is all but gone.
9. **The altitude file is the landing radar's slant range.**
   `data/apollo11_altitude_raw.csv`, described as a digitized true-altitude chart,
   equals the radar range in `apollo11_lem_raw.csv` in 215 of its 216 values (the
   other, at t = 304 s, is 300 ft off it in one digit). Slant range is longer than altitude, by up to
   10.5% near the ground. Its first value, 43,753 ft, is the radar's first range, not
   the computer's altitude before an update as `reference.py` reads it (updates began
   54 s later), and its last, 0.52, comes after touchdown and is a velocity from the
   source table (section 6).
10. **A run that cannot open its guidance socket flies without guidance and is scored.**
    `SitlBridge` binds its command port inside `post_step`. If the bind fails, the error
    is logged as a warning at every guidance step, the lander flies the descent on its
    initial commands, and the result is scored like any other: a crash, so a failure.
    Under WSL's mirrored networking a port held by a Windows program passes the
    runner's port check and fails the bind (section 6). Binding before the run starts,
    or failing a run that never exchanged, would make it an invalid run instead.
11. **The moments of inertia are 1.7 to 2.6 times Eagle's.** `sim.py` starts every
    descent at 78,000, 72,000 and 45,000 kg·m² (roll, pitch, yaw) and scales them with
    mass. At touchdown, at Eagle's mass, that is 2.57 to 2.62 times Eagle's pitch inertia
    in the Apollo 11 Mission Report (Table A-I), 2.35 to 2.39 times its roll inertia and
    1.74 to 1.78 times its yaw. The attitude gains were set against these values, and
    the ringing of note 8 comes from that pairing (section 7).
12. **The guidance takes the body axis for the thrust axis.** As shipped the thrust passes
    through the centre of gravity, so this does not show. With Eagle's centre-of-gravity
    offset (1.6 in at landing, Table A-I) and a trim gimbal holding the thrust through it,
    the guidance counts the 1.5° between body axis and thrust as braking that is not
    there: the lander drifts at 0.18 m/s in the hover and lands 100 m long. Feeding the
    low-passed gimbal angles back to the guidance removes both (section 7).

## 10. Limits

- **The population is the example's.** Independent uniform boxes, no sensor errors, a
  flat moon, one reference trajectory. No failure was found in it at the default gains
  (section 5); a rate over it says little about a landing.
- **The altimeter errors are simple.** A constant offset, Apollo 11's errors replayed
  over a flat moon, or normal noise of one size whose correlation time runs from none
  to the whole descent; no error that scales with altitude, no terrain under the beam,
  and no error in the velocity the software is told. The record gives the lock-on
  error, and near the ground a floor under the scatter, the least that any descent
  which never climbs allows. It says nothing of an offset that lasts, which is what
  this design is exposed to (section 6), and the landing rate of `fourteenth` is for a
  distribution I chose.
- **The radar reading is a reconstruction.** The signs of the gimbal rotations are set
  so that the projection matches the documented altitude at high gate, so that match is
  not a check. The weights and the Doppler setting are Apollo 11's own; the replay
  profiles use the nominal antenna angles, and Apollo 11's calibrated ones would move
  them by under half a millimetre. The replays take the closest descent that never
  climbs as the truth, which gives the smallest errors any such truth allows, and rest
  on the crew's callouts for the LM never climbing.
- **The verdict is the example's.** Landed, vertical speed ≤ 3 m/s, horizontal ≤ 1 m/s,
  tilt within about 20°, propellant left. It is not the LM's landing-gear envelope.
- **Section 7 flies 48 descents, in one model of Eagle.** They are the replay plan's
  descents at two altimeter errors (21 in the sweep of arm A), not the 3,400-descent
  population. Eagle's inertia is matched at nominal touchdown and still scales with mass,
  diagonal only. The port covers the case flown (undocked, descent engine burning,
  automatic), with the LM-alone pad loads of Luminary's erasable assignments rather than
  Apollo 11's, an IMU that is ideal but for its quantization, and ω₉₀ measured on a model
  of Eagle at touchdown rather than in the sim. The centre-of-gravity offset is two rows
  of Table A-I interpolated with mass, with no slosh. The guidance is the example's
  throughout: Luminary's landing guidance and the crew's P66 are not modelled, and arm
  DGECT gives it the true gimbal angles.
- **Rare events are out of reach.** 3,400 clean runs bound the failure rate at 0.09%.
  Claims at 10⁻⁵ need importance sampling or subset simulation and a population worth
  sampling, not more of the same runs.
- **The order of events rests on my word.** The plans, the claim files, the re-flight
  rule and the eight forecasts were written before the campaigns they govern ran, and
  the files say so, but this repository had no commit history while the first
  campaigns ran. The altimeter campaigns and the 24 Hz sweep were designed late, after
  every earlier record had been read and after an outside review of a draft of this
  file. `fourteenth` was designed after the altimeter campaigns had been flown and read
  and after a second review. `radar_replay` and `spec_noise` were designed after all of
  that had been published, and `lockon_replay` after those two had been flown.
  `persistence` was designed after two outside reviews of section 6 had read all three.
  The rule that a run with no guidance exchange is unaccounted was added after
  `radar_replay` and `spec_noise` had been flown (section 6). Each campaign tests its
  own forecast and nothing else. The seeds are in `scripts/make_plans.py`; `--check` shows each plan is
  the one its seed gives. Section 7's eight forecasts were written before the arms they
  govern flew (`experiments/eagle_inertia` lists when, with their hashes), but nothing of
  section 7 was committed until two days after its flights.
- **The Apollo record** was transcribed from public sources through an automated
  reader and not checked against the audio. The landing-radar values are a public
  transcription (jumpjack/Apollo11LEMdata) of TRW's tables, as the example ships them.
- **One machine.** Everything ran in WSL 2, with mirrored networking, on one 24-thread
  laptop. The timeout rates in sections 4 to 6 are that machine's.

## 11. Reproduce

Linux or macOS with Elodin 0.21.1 and a Rust toolchain on `PATH`; Python 3.11+ with
`numpy`, `scipy` and `pytest`.

```sh
python -m pytest tests -q                     # 140 tests of the statistics and the accounting
python scripts/make_plans.py --check          # every plan regenerates from its seed
python analysis/compute.py --check            # every number of sections 1-6 recomputes from results/
python analysis/landing_radar.py              # the Apollo 11 landing-radar numbers

scripts/run_campaign.sh certify again 12      # fly the plan into results/again (55 minutes)
python scripts/repair.py again                # re-fly rows with no valid result, if any
python -m mccert certify results/again --claim campaigns/certify/claim.toml
```

`scripts/run_campaign.sh` never overwrites a record, so a re-run needs a new label. Two campaigns must not run at
once on one machine: they share UDP ports. `results.csv` keeps the fields
`hooks/score.py` lists; `persistence` also needs the altimeter error each run applied,
which `python scripts/collect_result_fields.py persistence altimeter_noise_seed
altimeter_noise_sd altimeter_noise_rho altimeter_error_last altimeter_error_max` copies
from the runs' `result.json` after the flight. The figures are drawn by the pages in
`figures/`, from data written by `analysis/figure_data.py`,
`analysis/figure_data_inertia.py` and, for section 7,
`experiments/eagle_inertia/figure_data_*.py`.

Section 7's records are in `experiments/eagle_inertia`, its long traces gzipped. Its
scripts also need `pandas`:

```sh
gunzip -k experiments/eagle_inertia/results/*/*.csv.gz
python -I experiments/eagle_inertia/analyze_bandwidth.py .    # the bandwidth arms against their forecast
(cd experiments/eagle_inertia && python -I test_lm_dap.py)    # the Luminary 099 port's checks
```

[Its README](experiments/eagle_inertia/README.md) lists the other analyses and how to fly
an arm again. The run scripts need WSL 2 or Linux, and they patch a working copy, never
`apollo/`.

## 12. Layout and licence

```
mccert/        binomial bounds and planning, the anytime-valid test, clusters, Latin
               hypercubes, paired comparison, fail-closed accounting, the certificate
hooks/         score.py (post_run), certify.py (post_campaign gate)
campaigns/     population, designs, claim files, one fixed plan per campaign, the
               forecasts written before eight of them
scripts/       make_plans, run_campaign, run_sequential, repair, corner_search, predict,
               collect_result_fields
results/       the record of every campaign: plan, results, certificate
analysis/      compute.py (numbers.json), the Apollo 11 record, the landing-radar
               reading (landing_radar.py), figure data
experiments/   eagle_inertia: section 7's sims, the Luminary 099 port, the forecasts,
               run scripts and records
figures/       the seven pages that draw the figures, and their exports in English and
               Chinese (*_en.jpg, *_zh.jpg)
apollo/        Elodin's apollo-lander example; main.py instrumented, the rest unchanged;
               data/altimeter_apollo11_*.csv, the replayed errors
third_party/   roboeval (the paper's code, four files), Elodin's licence
tests/         140 tests
```

The code written for this repository is MIT-licensed. `apollo/` is Elodin's, under
Apache 2.0; `NOTICE` lists what was copied and what was changed. The method is from
Lue Fang, *What can a handful of initial conditions certify? Estimands, few-cluster
limits and valid schedules for robot policy evaluation* (working paper, 2026, not peer
reviewed), https://doi.org/10.5281/zenodo.23632672; `third_party/roboeval` holds the
files used here, byte for byte.
