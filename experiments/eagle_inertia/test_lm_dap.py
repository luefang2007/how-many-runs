"""Checks for lm_dap.py, the Luminary 099 TJETLAW port.

Run from this folder:
    python -I test_lm_dap.py
Prints the 7,327 kg / 1 deg parameter set, spot checks, scalar-vs-vector agreement with
a zone/branch coverage table, and single-axis closed-loop runs.  Exits 1 if any check
fails.  Writes no files (bytecode caching is switched off before importing lm_dap).
"""

import math
import os
import random
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # -I leaves it out

import numpy as np
import pandas as pd

import lm_dap as L

FAILS = []
DEG = math.degrees
RAD = math.radians


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def header(title):
    print("\n" + "=" * 88 + "\n" + title + "\n" + "=" * 88)


# ---------------------------------------------------------------------------------------
header("1. Parameter set at 7,327 kg, PFLITEDB deadband (POWERDB)")
MASS = 7327.0
PRM = L.accont(MASS, L.POWERDB_RAD)
ACC = PRM.accels
print(PRM.summary())

print("\nRequested values (rad and deg; EDOT>0 / EDOT<=0 where they differ):")
print(f"  jet accel per axis   P: 1 jet {ACC.p:.6f} rad/s2 ({DEG(ACC.p):.4f} deg/s2), "
      f"2 jets {DEG(2 * ACC.p):.4f}, 4 jets {DEG(4 * ACC.p):.4f} deg/s2")
print(f"                       U,V: 1 jet {ACC.u:.6f} rad/s2 ({DEG(ACC.u):.4f} deg/s2), "
      f"2 jets {DEG(2 * ACC.u):.4f} deg/s2")
print(f"                       Q per U/V jet {ACC.q:.6f} rad/s2 ({DEG(ACC.q):.4f}), "
      f"R per U/V jet {ACC.r:.6f} rad/s2 ({DEG(ACC.r):.4f})")
for ax in "PUV":
    ap = PRM.axis(ax)
    print(f"  {ax}: FIREDB {DEG(ap.firedb_edot_pos):.5f}/{DEG(ap.firedb_edot_neg):.5f} deg, "
          f"COASTDB {DEG(ap.coastdb_edot_pos):.5f}/{DEG(ap.coastdb_edot_neg):.5f} deg, "
          f"AXISDIST {DEG(ap.axisdist_edot_pos):.5f}/{DEG(ap.axisdist_edot_neg):.5f} deg, "
          f"ACOAST {DEG(1 / ap.inv_acoast_edot_pos):.4f}/{DEG(1 / ap.inv_acoast_edot_neg):.4f} "
          f"deg/s2")
print(f"  FLAT {PRM.flat} words = {DEG(PRM.flat_rad):.4f} deg; ZONE3LIM "
      + ("not written (FLAT = 0 skips the store, AOS:621-622)" if PRM.zone3lim is None
         else f"{PRM.zone3lim_s * 1e3:.3f} ms"))

W = ACC.words
check(L.POWERDB == 364 and PRM.db == 364, "PFLITEDB deadband POWERDB = 364 words = "
      f"{DEG(PRM.db * L.LSB_ANG):.5f} deg")
check(abs(ACC.q - 0.0417) < 3e-4, f"1JACCQ = {ACC.q:.6f} rad/s2 (expected about 0.0417)")
check((W["1JACC"], W["1JACCQ"], W["1JACCR"], W["1JACCU"]) == (856, 871, 724, 555),
      "1JACC/Q/R/U words 856/871/724/555")
check((W["EPSILON"], W["COEFFQ"], W["COEFFR"]) == (2765, -10441, 12562),
      "EPSILON/COEFFQ/COEFFR words 2765/-10441/12562")
check(PRM.U.words[2:4] == (3778, 3778) and PRM.U.words[8:10] == (-708, -708),
      "U 1/ANET max 3778 (9.395 s2/rad), ACCFUN max -708")
check(PRM.P.words[2:4] == (4899, 4899) and PRM.P.words[8:10] == (-1127, -1127),
      "P 1/ANET 4899, PACCFUN -1127")
ok_db = all(PRM.axis(a).words[10:16] == (364, 364, 364, 364, 0, 0) for a in "PUV")
check(PRM.flat == 0 and PRM.zone3lim is None and ok_db,
      "AOS = 0, powered, no GTS: FLAT 0, ZONE3LIM unwritten, FIREDB = COASTDB = DB, AXISDIST 0")
check(all(PRM.axis(a).words[4:6] == (L.POSMAX, L.POSMAX) for a in "PUV"),
      "1/ACOAST = 1/AMIN (POSMAX) on all axes, ACOAST = pi/128 rad/s2")
fl = L.jet_accels(MASS, quantize=False)
check(all(abs(x / y - 1) < 4e-3 for x, y in ((fl.p, ACC.p), (fl.q, ACC.q), (fl.r, ACC.r),
                                              (fl.u, ACC.u))),
      "float evaluation of 1/ACCS within 0.4 % of the AGC words")

# ---------------------------------------------------------------------------------------
header("2. Spot checks")
DRIFT = L.accont(MASS, L.POWERDB_RAD, drift=True)
GTS = L.accont(MASS, L.POWERDB_RAD, allowgts=True)
check(DRIFT.flat == 291 and DRIFT.zone3lim == 72 and DRIFT.U.words[12] == 364 + 291,
      f"drift: FLAT 291 = {DEG(DRIFT.flat_rad):.4f} deg, ZONE3LIM 72 = "
      f"{DRIFT.zone3lim_s * 1e3:.3f} ms at 4 s, COASTDB = DB + FLAT")
check(GTS.flat == 291 and GTS.zone3lim == 0, "ALLOWGTS: FLAT 291, ZONE3LIM 0")

o = L.tjetlaw(RAD(5.0), RAD(3.0), "U", PRM)
check(o.tj_t6 == -400 and o.tj == -0.25 and o.branch == L.BR_FULL_TT and o.n_jets == 2,
      f"FULLTIME: U, E 5 deg, EDOT 3 deg/s -> tj {o.tj * 1e3:.3f} ms, "
      f"{L.BRANCH_NAMES[o.branch]}, {o.n_jets} jets")
o = L.tjetlaw(RAD(30.0), 0.0, "P", PRM)
check(o.zone == 10 and o.branch == L.BR_RUF_CALC and o.tj_t6 < -400 and o.n_jets == 4,
      f"rough law: P, E 30 deg, EDOT 0 -> RUFLAW1 accel, tj {o.tj:.4f} s, {o.n_jets} jets")
o = L.tjetlaw(RAD(1.3), RAD(0.02), "U", DRIFT)
check(o.zone == 3 and o.branch == L.BR_ZONE3 and o.tj_t6 == -12 and abs(o.tj + 0.0075) < 1e-12,
      f"zone 3 (drift): U, E 1.3 deg, EDOT 0.02 deg/s -> tj {o.tj * 1e3:.4f} ms "
      "(BIT6 at 4 s = 12 T6 counts)")
o = L.tjetlaw(RAD(-1.3), 0.0, "U", DRIFT)
check(o.zone == 3 and o.tj_t6 == 0, "zone 3 with EDOT = 0 gives TJ = +0 (TJET:361-365)")
tm = L.AxisJetTimer("U", DRIFT, rng=random.Random(3))
c = tm.step(RAD(1.3), RAD(0.02))
check(c.action == "on" and abs(c.duration - 0.01375) < 1e-12 and c.n_jets == 1
      and c.direction == -1,
      "zone-3 impulse raised to +-22 T6 counts = 13.75 ms on one jet (DOSKIP QR:630-649)")
o = L.tjetlaw(RAD(1.005), RAD(0.01), "U", PRM)
check(o.zone == 1 and o.tj_t6 == 0 and o.branch == L.BR_MINZERO,
      "just past the parabola: computed time <= 20 ms is dropped (CHKMINTJ)")
seq = [L.tjetlaw(RAD(1.0) + k * L.LSB_E, RAD(0.01), "U", PRM) for k in range(8)]
nz = [k for k, o in enumerate(seq) if o.tj_t6 != 0]
check(len(nz) > 0 and abs(seq[nz[0]].tj_t6) >= 32,
      f"E stepped one AGC count (0.011 deg) at a time past DB at 0.01 deg/s: TJ = "
      + ", ".join(f"{abs(o.tj) * 1e3:.2f}" for o in seq) + " ms (0 until > 20 ms)")
o = L.tjetlaw(RAD(20.0), RAD(-6.5), "U", PRM)
check(o.zone in (10, 11) and o.tj_t6 == 0, "at 6.5 deg/s toward zero beyond 11.25 deg: no firing")

# ---------------------------------------------------------------------------------------
header("3. Scalar tjetlaw vs branch-free tjetlaw_xp (numpy), exact equality")
SETS = [
    ("nominal", PRM, 24000),
    ("drift", DRIFT, 6000),
    ("gts", GTS, 6000),
    ("aos +-.015", L.accont(MASS, L.POWERDB_RAD, 0.015, -0.015), 6000),
    ("aos +-.027", L.accont(MASS, L.POWERDB_RAD, 0.027, -0.027), 6000),
    ("aos +.04/-.06", L.accont(MASS, L.POWERDB_RAD, 0.04, -0.06), 6000),
    ("15000 kg", L.accont(15000.0, L.POWERDB_RAD), 6000),
    ("6900 kg", L.accont(6900.0, L.POWERDB_RAD), 6000),
    ("db 0.3 deg", L.accont(MASS, L.NARROWDB * L.LSB_ANG), 6000),
    ("db 5 deg", L.accont(MASS, L.WIDEDB * L.LSB_ANG), 6000),
]


def boundary_points():
    ec = [0, 1, 1022, 1023, 1024, 1025, 4000, 16383, 30000]
    edc = [0, 1, 2047, 2048, 2049, L.RUFRATE - 1, L.RUFRATE, L.RUFRATE + 1, 16383, 30000]
    e, ed = [], []
    for a in ec:
        for sa in (1, -1):
            for b in edc:
                for sb in (1, -1):
                    e.append(sa * (a + 0.25) * L.LSB_E if a else 0.0)
                    ed.append(sb * (b + 0.25) * L.LSB_RATE if b else 0.0)
    return np.array(e), np.array(ed)


def sample(rng, n):
    eb, edb = boundary_points()
    m = n - len(eb)
    boxes = [(60, 15), (11.6, 10), (6, 3), (2, 0.6), (1.3, 0.08), (200, 50)]
    wts = np.array([0.22, 0.2, 0.2, 0.2, 0.15, 0.03])
    which = rng.choice(len(boxes), size=m, p=wts)
    lim_e = np.array([boxes[i][0] for i in which])
    lim_d = np.array([boxes[i][1] for i in which])
    e = np.radians(rng.uniform(-1, 1, m) * lim_e)
    ed = np.radians(rng.uniform(-1, 1, m) * lim_d)
    return np.concatenate([e, eb]), np.concatenate([ed, edb])


rng = np.random.default_rng(20260707)
rows = []
total = 0
mismatch = 0
for name, prm, n in SETS:
    for axis in "PUV":
        ap = prm.axis(axis)
        e, ed = sample(rng, n)
        m = len(e)
        tjp = np.where(rng.random(m) < 0.4, 0.0, rng.integers(-400, 401, m) * L.T6_LSB)
        st = np.zeros(m, dtype=int) if axis == "P" else np.where(rng.random(m) < 0.5, 0,
                                                                rng.integers(1, 3, m))
        xs = L.tjetlaw_xp(e, ed, ap, np, sensetyp=st, tj_prev=tjp)
        sc = [L.tjetlaw(float(e[i]), float(ed[i]), axis, ap, int(st[i]), float(tjp[i]))
              for i in range(m)]
        bad = np.zeros(m, dtype=bool)
        for f in L.TJetOut._fields:
            a = np.asarray(getattr(xs, f), dtype=float)
            b = np.array([getattr(s, f) for s in sc], dtype=float)
            bad |= ~(a == b)
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            print(f"  mismatch {name} {axis} e={e[i]!r} edot={ed[i]!r} st={st[i]} "
                  f"tjp={tjp[i]!r}\n    scalar {sc[i]}\n    xp     "
                  f"{tuple(float(np.asarray(getattr(xs, f))[i]) for f in L.TJetOut._fields)}")
        mismatch += int(bad.sum())
        total += m
        rows.append(pd.DataFrame({
            "set": name, "axis": axis, "zone": [s.zone for s in sc],
            "branch": [s.branch for s in sc], "tj_t6": [s.tj_t6 for s in sc],
            "tj": [s.tj for s in sc], "n_jets": [s.n_jets for s in sc],
            "e_deg": np.degrees(e), "edot_dps": np.degrees(ed)}))
df = pd.concat(rows, ignore_index=True)
nom = df[df.set == "nominal"]
print(f"points: {total} in total, {len(nom)} with the nominal parameters")
cov = pd.crosstab(df.zone.map(L.ZONE_NAMES), df.branch.map(L.BRANCH_NAMES))
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
print("\nzone x branch, all sets (terminal branch that set TJ):")
print(cov.T.to_string())
print("\nzones by parameter set:")
print(pd.crosstab(df.set, df.zone.map(L.ZONE_NAMES)).to_string())

check(mismatch == 0, f"scalar and xp identical in all 7 fields on {total} points")
check(len(nom) >= 20000, f"{len(nom)} nominal points (>= 20,000)")
check(set(df.zone) == set(L.ZONE_NAMES), "every zone code reached")
check(set(df.branch) == set(L.BRANCH_NAMES), "every branch code reached")
check(not nom.zone.isin([2, 3]).any(), "nominal set: no zone 2 or 3 (FLAT = 0)")
check(nom.zone.isin([10, 11, 12]).any() and (nom.zone == 13).any(),
      "nominal set reaches both rough-law regions (|E| >= 11.25 deg; EDOT >= 5.625 deg/s)")
cont = df[(df.zone == 4) & (df.branch != L.BR_COAST)]
check(len(cont) > 0, f"zone-4 keep-firing continuation reached ({len(cont)} points, sets "
      f"{sorted(set(cont.set))})")
check(not ((nom.zone == 4) & (nom.branch != L.BR_COAST)).any(),
      "nominal set: zone-4 continuation never fires (AXISDIST = 0)")
q = df.tj_t6.to_numpy()
check(np.array_equal(df.tj.to_numpy(), q * L.T6_LSB) and np.all(q == np.round(q)),
      "all jet times are whole T6 counts of 0.625 ms")
chk = df[df.branch.isin([L.BR_Z5_F1, L.BR_Z1_F3, L.BR_RUF_CALC]) & (df.tj_t6 != 0)]
check(chk.tj_t6.abs().min() >= 32,
      f"smallest time through CHKMINTJ = {chk.tj_t6.abs().min()} counts = "
      f"{chk.tj_t6.abs().min() * L.T6_LSB * 1e3:.3f} ms (>= 20 ms)")
full = df[df.branch.isin([L.BR_FULL_TT, L.BR_FULL_Z1, L.BR_Z5_FULL, L.BR_RUF_FULL,
                          L.BR_R3_FIRE])]
check((full.tj_t6.abs() == 400).all(), "every FULLTIME exit is 400 counts = 250 ms")
check(df.tj.abs().max() <= 4.0, f"largest |TJ| {df.tj.abs().max():.4f} s (RUFLAW12 cap 4 s)")
z3 = df[df.zone == 3]
check(set(z3.tj_t6.abs()) <= {0, 12}, "zone 3 gives 12 counts (7.5 ms) or 0")
nu = df[(df.axis != "P") & (df.tj_t6 != 0)]
check(set(nu.n_jets) <= {1, 2} and set(df[(df.axis == "P") & (df.tj_t6 != 0)].n_jets) <= {2, 4},
      "jet counts: U/V 1 or 2, P 2 or 4")
p4 = df[(df.axis == "P") & (df.n_jets == 4)]
check(len(p4) > 0 and (p4.tj_t6.abs() >= 258).all(),
      "P uses 4 jets only for |TJ| >= 258 counts (161 ms) with FIREFCT < -4 deg")

try:                                            # jax is optional here
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    e, ed = sample(rng, 4000)
    a = L.tjetlaw_xp(jnp.asarray(e), jnp.asarray(ed), PRM.U, jnp)
    b = L.tjetlaw_xp(e, ed, PRM.U, np)
    check(all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b)),
          "jax.numpy (x64) matches numpy")
except ImportError:
    print("  (jax not installed: jax.numpy run skipped)")

# ---------------------------------------------------------------------------------------
header("4. ROT-TOUV decouples the jets")
cq, cr = ACC.coeffq, ACC.coeffr
for name, (dq, dr), want in (("+U jet", (ACC.q, ACC.r), (ACC.u, 0.0)),
                             ("+V jet", (-ACC.q, ACC.r), (0.0, ACC.u))):
    u, v = L.rot_to_uv(dq, dr, cq, cr)
    print(f"  {name}: (Q,R) accel ({dq:+.5f}, {dr:+.5f}) -> (U,V) ({u:+.6f}, {v:+.6f}) rad/s2")
    check(abs(u - want[0]) < 2e-5 and abs(v - want[1]) < 2e-5,
          f"{name} acts on its own axis only, with 1JACCU (to word truncation)")

# ---------------------------------------------------------------------------------------
header("5. Closed loop: one axis, double integrator, law every 100 ms")
TOL_DEG = 0.05         # allowed excursion past the deadband edge
T_END, T_HOLD, DT = 120.0, 60.0, 0.1
TRUE = L.jet_accels(MASS, quantize=False)      # the 1/ACCS model, unquantized
DB_DEG = DEG(PRM.db * L.LSB_ANG)


def run(axis, prm, a1, e0, w0, dist=0.0, t_end=T_END):
    """Simulate theta'' = (signed jets) * a1 + dist; returns stats and the pass log."""
    tm = L.AxisJetTimer(axis, prm, rng=random.Random(11))
    js = L.JetState()
    th, w = RAD(e0), RAD(w0)
    npass = int(round(t_end / DT))
    pmax = np.zeros(npass)
    log = np.zeros((npass, 4))          # theta, omega at the pass; jet-s and "on" in the pass
    peak, jet_s, on_cmds, four = abs(w), 0.0, 0, 0
    for k in range(npass):
        t = k * DT
        log[k, :2] = (th, w)
        cmd = tm.step(th, w)
        if cmd.action == "on":
            on_cmds += 1
            four += cmd.n_jets == 4
            log[k, 3] = 1
        js.apply(cmd, t)
        mx = abs(th)
        for ta, tb, u in js.segments(t, t + DT):
            tau, acc = tb - ta, u * a1 + dist
            if acc != 0.0:
                tv = -w / acc                       # vertex inside the segment
                if 0.0 < tv < tau:
                    mx = max(mx, abs(th + w * tv + 0.5 * acc * tv * tv))
            th += w * tau + 0.5 * acc * tau * tau
            w += acc * tau
            mx = max(mx, abs(th))
            peak = max(peak, abs(w))
            jet_s += abs(u) * tau
            log[k, 2] += abs(u) * tau
        pmax[k] = mx
    over = np.flatnonzero(np.degrees(pmax) > DB_DEG + TOL_DEG)
    settle = 0.0 if len(over) == 0 else (over[-1] + 1) * DT
    hold = np.degrees(pmax[int(round((t_end - T_HOLD) / DT)):]).max()
    return dict(settle=settle, peak=DEG(peak), hold=hold, final=DEG(th), jet_s=jet_s,
                on=on_cmds, four=four), log


res = []
for axis, a1 in (("U", TRUE.u), ("P", TRUE.p)):
    for e0 in (0.5, 3.0, 10.0, 30.0):
        for w0 in (-5.0, -2.0, 0.0, 2.0, 5.0):
            s, log = run(axis, PRM, a1, e0, w0)
            th_deg, w_dps = np.degrees(log[:, 0]), np.degrees(log[:, 1])
            sel = (np.abs(th_deg) > 12) & (np.abs(th_deg) < 25) & (th_deg * w_dps < 0)
            s["cruise"] = (float(np.median(np.abs(w_dps[sel]))) if e0 == 30.0 and sel.any()
                           else float("nan"))
            res.append(dict(axis=axis, e0=e0, w0=w0, **s))
R = pd.DataFrame(res)
print(f"true accelerations: U {DEG(2 * TRUE.u):.3f} deg/s2 (2 jets); P {DEG(2 * TRUE.p):.3f} "
      f"(2 jets), {DEG(4 * TRUE.p):.3f} (4 jets).  DB {DB_DEG:.4f} deg, tolerance "
      f"+{TOL_DEG} deg, {T_END:.0f} s runs, hold window last {T_HOLD:.0f} s")
print("settle_s: time after which |E| <= DB + tol for good; peak/cruise in deg/s "
      "(cruise = median |rate| closing from 25 to 12 deg); hold = max |E| (deg) in the "
      "hold window; jet_s = jet-seconds; on = passes commanding jets on; four = 4-jet passes")
print(R.to_string(index=False, float_format=lambda x: f"{x:8.3f}"))
check((R.hold <= DB_DEG + TOL_DEG).all(),
      f"every run stays within DB + {TOL_DEG} deg over the last {T_HOLD:.0f} s "
      f"(worst {R.hold.max():.4f} deg)")
check((R.final.abs() <= DB_DEG + TOL_DEG).all() and (R.settle < T_END - T_HOLD).all(),
      f"every run settles (latest {R.settle.max():.1f} s)")
big = R[R.e0 == 30.0]
check(((big.cruise - 6.5).abs() < 0.15).all(),
      f"30 deg errors slew at {big.cruise.min():.3f}-{big.cruise.max():.3f} deg/s "
      "(RUFRATE 6.5 deg/s)")
check((big.peak < 6.5 + 0.25).all() & (big.peak > 6.3).all(),
      f"30 deg peak rates {big.peak.min():.3f}-{big.peak.max():.3f} deg/s")
print(f"\nmax overshoot past the deadband edge in the hold window: "
      f"U {R[R.axis == 'U'].hold.max() - DB_DEG:+.4f} deg, "
      f"P {R[R.axis == 'P'].hold.max() - DB_DEG:+.4f} deg")
for axis in "UP":
    r = R[R.axis == axis]
    print(f"settling times {axis}: " + ", ".join(
        f"{e:g} deg: {r[r.e0 == e].settle.min():.1f}-{r[r.e0 == e].settle.max():.1f} s"
        for e in (0.5, 3.0, 10.0, 30.0)))

# Not asserted.  (a) Constant disturbance on the vehicle while the law's AOS is 0 or equal
# to it.  (b) The P axis with the ALLOWGTS = 1 block (FLAT 0.8 deg, COASTDB DB + FLAT).
print("\nInformation only (180 s runs; E range, jet-seconds and firing passes per minute "
      "over the last 120 s; dist pushes +U):")
out = []


def tail_stats(case, log):
    t = log[-1200:]
    return dict(case=case, e_min=np.degrees(t[:, 0]).min(), e_max=np.degrees(t[:, 0]).max(),
                rate_max=np.degrees(np.abs(t[:, 1])).max(), jet_s_per_min=t[:, 2].sum() / 2,
                fire_per_min=t[:, 3].sum() / 2)


for dist in (0.0, 0.25, 0.5, 1.0, 2.0):
    a_d = dist * math.pi / 128                  # multiples of AMIN, rad/s2
    for aos in ((0.0,) if dist == 0.0 else (0.0, a_d)):
        p = L.accont(MASS, L.POWERDB_RAD, aos_u=aos)
        _, log = run("U", p, TRUE.u, 3.0, 0.0, dist=a_d, t_end=180.0)
        out.append(tail_stats(f"U, dist {dist:g} AMIN, law AOS {'= dist' if aos else '0'}",
                              log))
for e0 in (0.5, 3.0, 30.0):
    _, log = run("P", GTS, TRUE.p, e0, 0.0, t_end=180.0)
    out.append(tail_stats(f"P, ALLOWGTS=1 block, from {e0:g} deg at rest", log))
print(pd.DataFrame(out).to_string(index=False, float_format=lambda x: f"{x:8.3f}"))

# ---------------------------------------------------------------------------------------
header("6. Per-tick branch-free timer (axis_tick_xp) against AxisJetTimer + JetState, 120 Hz")
SIM_DT = 1.0 / 120.0
TAB = L.sim_tables(L.POWERDB_RAD, 7000.0, 7800.0)
row = int(math.floor(MASS / 4.0)) - TAB["lem0"]
check(all(np.array_equal(TAB[a][row], np.asarray(PRM.axis(a).words, dtype=float)) for a in "PUV"),
      f"sim_tables row for {MASS:g} kg equals accont({MASS:g}) word for word")


def run_tick(axis, a1, e0, w0, t_end=40.0, ref=True):
    """theta'' = (signed jets) a1 at 120 Hz, pass every 12 ticks; ref: scalar pair, else xp."""
    th, w = RAD(e0), RAD(w0)
    if ref:
        tm, js = L.AxisJetTimer(axis, PRM, rng=random.Random(3)), L.JetState()
    st = (0.0, 0.0, 0.0, 0.0)
    out, jet_s = [], 0.0
    for i in range(int(round(t_end / SIM_DT))):
        t0 = i * SIM_DT
        if ref:
            if i % 12 == 0:
                js.apply(tm.step(th, w), t0)
            n_eff = sum((b - a) * u for a, b, u in js.segments(t0, t0 + SIM_DT)) / SIM_DT
        else:
            st, n_eff = L.axis_tick_xp(st, np.bool_(i % 12 == 0), th, w, PRM.axis(axis), np,
                                       SIM_DT, words=TAB[axis][row])
            n_eff = float(n_eff)
        acc = n_eff * a1
        th += w * SIM_DT + 0.5 * acc * SIM_DT * SIM_DT
        w += acc * SIM_DT
        jet_s += abs(n_eff) * SIM_DT
        out.append(th)
    return np.asarray(out), jet_s


worst, worst_js = 0.0, 0.0
for axis, a1 in (("U", TRUE.u), ("P", TRUE.p)):
    for e0 in (0.5, 1.2, 3.0, 10.0, 30.0):
        for w0 in (-5.0, -0.7, 0.0, 0.3, 5.0):
            a, ja = run_tick(axis, a1, e0, w0)
            b, jb = run_tick(axis, a1, e0, w0, ref=False)
            worst = max(worst, float(np.abs(a - b).max()))
            worst_js = max(worst_js, abs(ja - jb))
check(worst < 1e-9 and worst_js < 1e-9,
      f"50 closed-loop runs (U and P, 40 s each): largest angle difference {worst:.2e} rad, "
      f"jet-seconds {worst_js:.2e}")

# ---------------------------------------------------------------------------------------
header("7. Trim gimbal pieces: L,PVT-CG, ACCDOT, the GTS law, 1/ACCONT with AOS and FLAT")
G_MOON = 1.622
T_HOVER = MASS * G_MOON
LP = L.lpvt_cg(MASS)
I_Q, I_R, I_P = 18530.0, 21970.0, 17059.0      # Eagle at touchdown, kg m2 (as the simulator)
acc_q = T_HOVER * LP * ACC.q / L.TORKJET1
jerk_q = T_HOVER * LP * L.GIMBAL_RATE / I_Q
print(f"L,PVT-CG at {MASS:g} kg {LP:.4f} m, at 11,000 kg {L.lpvt_cg(11000.0):.4f} m, at 15,000 kg "
      f"{L.lpvt_cg(15000.0):.4f} m; TORKJET1 {L.TORKJET1:.1f} N m s/rad")
print(f"hover thrust {T_HOVER:.0f} N: ACCDOTQ (AGC) {acc_q:.6f} rad/s3, true jerk on Eagle's pitch "
      f"inertia {jerk_q:.6f} rad/s3; K = .3 ACCDOT {0.3 * acc_q:.6f}; 1 deg of gimbal gives "
      f"{DEG(T_HOVER * LP * math.sin(RAD(1.0)) / I_Q):.3f} deg/s2 of pitch acceleration")
check(abs(LP - 1.534) < 2e-3, f"L,PVT-CG at {MASS:g} kg = {LP:.4f} m (8 ft x 0.6293)")
check(abs(L.TORKJET1 - 213_600) < 50, f"TORKJET1 = 550 ft lbf / 0.2 deg/s = {L.TORKJET1:.0f} N m s/rad")
w_acc = L._accdot_word(T_HOVER, LP, ACC.q)
check(abs(w_acc * L.LSB_ACCDOT / acc_q - 1) < 1e-3,
      f"ACCDOTQ word {w_acc} = {w_acc * L.LSB_ACCDOT:.6f} rad/s3 (pi/2^7 scale)")
KQ = L._mp(w_acc, L.DGBF_W) * L.LSB_K
check(abs(KQ / (0.3 * acc_q) - 1) < 2e-3, f"KQ {KQ:.6f} rad/s3 = .3 ACCDOTQ to word truncation")

g = L.gts_negu
check(g(RAD(0.5), 0.0, 0.0, KQ) == 1 and g(RAD(-0.5), 0.0, 0.0, KQ) == -1,
      "attitude error alone: NEGU = sgn(error), the drive turns the vehicle back")
check(g(0.0, RAD(0.2), 0.0, KQ) == 1 and g(0.0, RAD(-0.2), 0.0, KQ) == -1,
      "rate alone: the drive opposes the rate")
check(g(RAD(0.5), 0.0, 0.0, 0.0) == 0, "K = 0: no drive (TRIM:107-108)")
# On the last arc of the time-optimal path (drive -1, (theta, omega, alpha) = (K T^3/6,
# -K T^2/2, K T)) NEGUSUM is zero on the DEL = -1 side, so theta just above / below flips it.
Kt, Tt = 0.001, 5.0
thc, wc, ac = Kt * Tt ** 3 / 6, -Kt * Tt ** 2 / 2 - 1e-4, Kt * Tt
check(g(thc + 0.01, wc, ac, Kt) == 1 and g(thc - 0.01, wc, ac, Kt) == -1,
      "the switching surface passes through the last arc of the time-optimal path")
rng = np.random.default_rng(7)
n = 20000
th_ = np.radians(rng.uniform(-1, 1, n) * rng.choice([0.05, 0.5, 3.0, 20.0], n))
w_ = np.radians(rng.uniform(-1, 1, n) * rng.choice([0.01, 0.1, 1.0, 5.0], n))
a_ = np.radians(rng.uniform(-1, 1, n) * rng.choice([0.01, 0.2, 2.0], n))
k_ = rng.choice([0.0, 1e-4, KQ, 3e-3], n)
w_[:200] = 0.0
a_[100:300] = 0.0
xs = L.gts_negu_xp(th_, w_, a_, k_, np)
sc = np.array([g(float(a), float(b), float(c), float(d)) for a, b, c, d in zip(th_, w_, a_, k_)])
check(np.array_equal(xs, sc), f"gts_negu_xp equals gts_negu on {n} points "
      f"(+1 {int((sc > 0).sum())}, -1 {int((sc < 0).sum())}, 0 {int((sc == 0).sum())})")

bad = 0
cases = 0
for mass in (6900.0, 7327.0, 9000.0, 11000.0, 15000.0):
    acc_m = L.jet_accels(mass)
    j1u = acc_m.words["1JACCU"]
    for db in (L.POWERDB, L.NARROWDB, L.WIDEDB):
        aos = list(rng.integers(-2500, 2501, 300)) + [0, 1, -1, 127, -127, 128, -128, 129, -129,
                                                     255, -255, 256, -256, 257, -257, 3071, 3072,
                                                     -3072, 3073, j1u - 256, j1u - 257, -(j1u - 256)]
        for flat in (0, L.FLATVAL):
            xs, swx = L.uv_words_xp(np.array(aos, dtype=float), float(j1u), db, float(flat), np)
            for k, a in enumerate(aos):
                words, sw = L.uv_words(int(a), j1u, db, flat)
                cases += 1
                if tuple(float(x[k]) for x in xs) != tuple(float(x) for x in words) or swx[k] != sw:
                    bad += 1
                    if bad < 4:
                        print("  mismatch", mass, db, flat, a, words, [float(x[k]) for x in xs])
check(bad == 0, f"uv_words_xp equals uv_words in all 16 words and ACCSW ({cases} cases, AOS words "
      "-2500..2500 with the branch edges, FLAT 0 and 0.8 deg, three deadbands, five masses)")
bad = 0
for mass in (7327.0, 11000.0):
    for au, av in ((0.0, 0.0), (0.012, -0.03), (-0.07, 0.002), (0.2, -0.2)):
        for gts in (False, True):
            p = L.accont(mass, L.POWERDB_RAD, au, av, allowgts=gts)
            j1u = p.accels.words["1JACCU"]
            fl = L.FLATVAL if gts else 0
            for ch, w in (("U", p.aos_u), ("V", p.aos_v)):
                words, sw = L.uv_words(w, j1u, p.db, fl)
                bad += words != p.axis(ch).words or sw != p.axis(ch).accsw
check(bad == 0, "uv_words gives accont()'s U and V blocks (AOS and ALLOWGTS on and off)")

# ---------------------------------------------------------------------------------------
header("8. GtsDap (scalar) and dg_tick_xp (numpy) in lockstep, closed loop with the gimbal")
TABS = L.dg_tables(L.POWERDB_RAD, 7000.0, 7800.0)
TL = T_HOVER * LP
TQJ, TRJ, TPJ = ACC.q * I_Q, ACC.r * I_R, ACC.p * I_P


def gimbal_run(name, e0, w0, g0=(0.0, 0.0), t_end=30.0, ramp=None, check_xp=True):
    """Hover at MASS; e0, w0 = (P, Q, R) errors (deg) and rates (deg/s); g0 = gimbal (deg);
    ramp = Q command rate (deg/s) for the first 10 s.  Plant: three rigid axes, jets as in the
    simulator, gimbal torque T L sin(angle).  The xp twin gets the same inputs every tick."""
    dap = L.GtsDap(TABS, SIM_DT)
    dap.reset(MASS, T_HOVER)
    dap.g = {"q": RAD(g0[0]), "r": RAD(g0[1])}
    s = L.dg_initial_state(TABS, MASS, T_HOVER)
    s[29], s[30] = RAD(g0[0]), RAD(g0[1])
    th = np.radians(np.array(e0, dtype=float))
    w = np.radians(np.array(w0, dtype=float))
    n_ticks = int(round(t_end / SIM_DT))
    worst_n, logic_bad, jet_uv, jet_late, gmax = 0.0, 0, 0.0, 0.0, 0.0
    names = L.DG_NAMES
    # rem and jets (on-fraction sums) are float results like n_P, so they get the tolerance
    exact = [k for k in range(L.DG_STATE_LEN)
             if names[k] not in ("p_rem", "v_rem", "u_rem", "jets")]
    cmd_q = 0.0
    err_log = []
    for i in range(n_ticks):
        if ramp is not None and i % 15 == 0:
            cmd_q = RAD(ramp) * min(i * SIM_DT, 10.0)
        gq, gr = dap.gimbal()
        aq, ar = TL * math.sin(gq) / I_Q, TL * math.sin(gr) / I_R
        e = (th[0], th[1] - cmd_q, th[2])
        n_p, n_u, n_v = dap.step(gq, gr, aq, ar, e[0], e[1], e[2], w[0], w[1], w[2], T_HOVER, MASS)
        if check_xp:
            gq2, gr2 = L.gimbal_angles(s, np, SIM_DT)
            s, xp_, xu, xv = L.dg_tick_xp(s, gq2, gr2, aq, ar, e[0], e[1], e[2], w[0], w[1],
                                          w[2], T_HOVER, MASS, TABS, np, SIM_DT)
            worst_n = max(worst_n, abs(float(xp_) - n_p), abs(float(xu) - n_u),
                          abs(float(xv) - n_v), abs(float(gq2) - gq), abs(float(gr2) - gr))
            v = dap.vector()
            worst_n = max(worst_n, abs(float(v[13]) - float(s[13])))
            if not np.array_equal(v[exact], s[exact]):
                logic_bad += 1
                if logic_bad < 3:
                    diff = [(names[k], v[k], float(s[k])) for k in exact if v[k] != s[k]]
                    print(f"  {name} tick {i}: state differs {diff}")
        tq = (n_u - n_v) * TQJ + TL * math.sin(gq)
        tr = (n_u + n_v) * TRJ + TL * math.sin(gr)
        tp = n_p * TPJ
        w = w + np.array([tp / I_P, tq / I_Q, tr / I_R]) * SIM_DT
        th = th + w * SIM_DT
        jet_uv += (abs(n_u) + abs(n_v)) * SIM_DT
        if i * SIM_DT >= t_end - 10.0:
            jet_late += (abs(n_u) + abs(n_v)) * SIM_DT
            err_log.append((th[1] - cmd_q, th[2]))
        gmax = max(gmax, abs(gq), abs(gr))
    el_ = np.degrees(np.abs(np.array(err_log)))
    c = dap.cnt
    return dict(case=name, worst=worst_n, logic_bad=logic_bad, jet_uv_s=jet_uv,
                jet_last10_s=jet_late, q_last10=el_[:, 0].max(), r_last10=el_[:, 1].max(),
                gimbal_max=DEG(gmax), gts=c["gts"], rcs=c["rcs"], timegmbl=c["timegmbl"],
                notallow=c["notallow"])


rows8 = [
    gimbal_run("Q 0.5 deg", (0, 0.5, 0), (0, 0, 0)),
    gimbal_run("Q 1.2 deg", (0, 1.2, 0), (0, 0, 0)),
    gimbal_run("Q 3 deg", (0, 3.0, 0), (0, 0, 0)),
    gimbal_run("Q 2, R -1.5 deg, rates", (0, 2.0, -1.5), (0, 0.3, -0.2)),
    gimbal_run("Q 10 deg", (0, 10.0, 0), (0, 0, 0), t_end=40.0),
    gimbal_run("P 2 deg", (2.0, 0, 0), (0, 0, 0)),
    gimbal_run("gimbal +2/-1 deg", (0, 0, 0), (0, 0, 0), g0=(2.0, -1.0), t_end=40.0),
    gimbal_run("Q ramp 0.1 deg/s", (0, 0, 0), (0, 0, 0), ramp=0.1, t_end=30.0),
    gimbal_run("Q ramp 0.5 deg/s", (0, 0, 0), (0, 0, 0), ramp=0.5, t_end=30.0),
]
R8 = pd.DataFrame(rows8)
print(R8.to_string(index=False, float_format=lambda x: f"{x:9.3g}"))
check((R8.logic_bad == 0).all() and R8.worst.max() < 1e-12,
      f"lockstep over {len(R8)} runs: every logic word equal every tick, jets and gimbal angles "
      f"within {R8.worst.max():.1e}")
r = R8.set_index("case")
check(r.loc["Q 0.5 deg", "jet_uv_s"] == 0.0 and r.loc["Q 0.5 deg", "q_last10"] < 0.05,
      f"0.5 deg pitch error: the gimbal alone takes it out (no U,V jet), last 10 s within "
      f"{r.loc['Q 0.5 deg', 'q_last10']:.3f} deg")
steps8 = R8[~R8.case.str.startswith("gimbal")]
check((steps8.jet_last10_s == 0.0).all(),
      "after the transient no U,V jet fires in the last 10 s of the step and ramp runs: the "
      "gimbal holds")
check(r.loc["gimbal +2/-1 deg", "notallow"] > 0,
      "a 2 deg gimbal offset is too big to null in 2 s: TIMEGMBL clears ALLOWGTS (NOTALLOW)")
hold = R8[R8.case.str.startswith("Q 0.5")]
check(abs(int(hold.gts.iloc[0]) - int(hold.rcs.iloc[0])) <= 2,
      "GTS and RCS passes alternate while the gimbal has control")

# ---------------------------------------------------------------------------------------
header("9. The rate and AOS estimator: CDU angles, rate matrix, trap filter, AOS")


def skew(w):
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def rot(w, dt):
    """exp([w]x dt): rotation by body rate w (rad/s, body x, y, z) over dt."""
    th = float(np.linalg.norm(w)) * dt
    k = skew(np.asarray(w, dtype=float) * dt)
    if th < 1e-12:
        return np.eye(3) + k
    return np.eye(3) + math.sin(th) / th * k + (1.0 - math.cos(th)) / th ** 2 * (k @ k)


def ry(a):
    """Active rotation about world y (the simulator's pitch)."""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def gimbal_rad(a):
    """CDUX, CDUY, CDUZ in radians, unquantized (cdu_counts_xp's formulas)."""
    bx, by, bz = a[:, 0], a[:, 1], a[:, 2]
    return math.atan2(bx[1], by[1]), math.atan2(bz[0], bz[2]), math.asin(-bz[1])


def cdus(a):
    return tuple(int(c) for c in L.cdu_counts_xp(a[:, 0], a[:, 1], a[:, 2], np))


rng9 = np.random.default_rng(9)
worst_m, worst_c = 0.0, 0
for _ in range(300):
    a = ry(rng9.uniform(-1.5, 1.5)) @ rot(rng9.normal(size=3), 0.3)
    w = rng9.normal(size=3) * 0.1
    x0, y0, z0 = gimbal_rad(a)
    x1, y1, z1 = gimbal_rad(a @ rot(w, 1e-5))
    dx, dy, dz = (x1 - x0) / 1e-5, (y1 - y0) / 1e-5, (z1 - z0) / 1e-5
    p = dx - math.sin(z0) * dy
    q = math.cos(x0) * math.cos(z0) * dy - math.sin(x0) * dz
    r_ = math.sin(x0) * math.cos(z0) * dy + math.cos(x0) * dz
    worst_m = max(worst_m, max(abs(p - w[2]), abs(q - w[1]), abs(r_ - w[0])) / np.linalg.norm(w))
    c = cdus(a)
    for cc, ang in zip(c, (x0, y0, z0)):
        k = math.floor(ang / L.CDU_LSB)
        worst_c = max(worst_c, abs(cc - ((k + 16384) % 32768 - 16384)))
check(worst_m < 1e-4, f"rate matrix (simulator axes) gives the body rates from gimbal-angle rates "
      f"to {worst_m:.1e} (300 attitudes, finite differences)")
check(worst_c == 0, "cdu_counts_xp gives the whole CDU counts of the gimbal angles")
e9 = L.RateEstimator()
e9.pass_((0, 0, 0), (0, 0, 0), (0, 0, 0), 0, 0)
r9 = e9.pass_((0, 1, 0), (0, 0, 0), (0, 0, 0), 0, 0)
check(r9 == [0, 39, 0], f"one CDUY count over a pass at zero gimbal angles = {r9[1]} rate counts "
      f"({DEG(r9[1] * L.LSB_RATE):.3f} deg/s) on Q, nothing on P, R")
for tr0, fires in ((511, False), (512, True), (-512, True)):
    e9 = L.RateEstimator()
    e9.pass_((0, 0, 0), (0, 0, 0), (0, 0, 0), 0, 0)
    e9.traped[1] = tr0
    n0 = e9.n[1]
    e9.pass_((0, 0, 0), (0, 0, 0), (0, 0, 0), 0, 0)
    ok = (e9.traps[1] == 1) == fires
    if fires:
        ok = ok and e9.omega[1] == L._tdiv(tr0, n0) and e9.n[1] == 1 and \
            e9.aos[0] == L._tdiv(5 * L._tdiv(tr0, n0), n0 + 60)
    check(ok, f"TRAPEDQ {tr0:+d}: {'correction OMEGA += TRAPED/N, AOS += 5 dw/(N + 60), N = 1' if fires else 'no correction'}")
e9 = L.RateEstimator()
for _ in range(10):
    e9.pass_((0, 0, 0), (0, 0, 0), (0, 0, 0), 4714, 0)
check(e9.aos[0] == 10 * 4714 * 26 / 16384 and e9.aosterm[0] == L._mp(74, 3277),
      f"WORKTIME: QACCDOT 4714 (0.00706 rad/s3) adds {4714 * 26 / 16384:.4f} counts of AOSQ a pass; "
      f"after 10 passes AOSQ {e9.aos[0]:.3f} counts ({e9.aos[0] * L.LSB_JUV:.6f} rad/s2), AOSQTERM "
      f"{e9.aosterm[0]}")

rows9 = []
for ax, name in ((0, "R"), (1, "Q"), (2, "P")):     # body x = R, y = Q, z = P
    a = ry(RAD(30.0)) @ rot(np.array([0.1, -0.05, 0.2]), 1.0)
    w = np.zeros(3)
    w[ax] = RAD(0.5)
    e9 = L.RateEstimator()
    errs = []
    for k in range(400):
        e9.pass_(cdus(a), (0, 0, 0), (0, 0, 0), 0, 0)
        a = a @ rot(w, 0.1)
        errs.append([e9.omega[j] - w[(2, 1, 0)[j]] / L.LSB_RATE for j in range(3)])
    errs = np.array(errs)
    rows9.append(dict(axis=name, err_1s=errs[9].round(0).tolist(), err_10s=errs[99].round(0).tolist(),
                      err_40s=errs[399].round(0).tolist(), traps=list(e9.traps)))
print(pd.DataFrame(rows9).to_string(index=False))
check(all(max(abs(x) for x in r_["err_40s"]) <= 2 for r_ in rows9),
      "a constant 0.5 deg/s about P, Q or R at 30 deg pitch: OMEGA within 2 counts (0.006 deg/s) "
      "of the true rate after 40 s (the rate error first loads AOS on Q, R, which then unloads)")
for alpha in (0.01, 0.003):
    e9 = L.RateEstimator()
    th9, wq9, rec = 0.0, 0.0, []
    for k in range(600):
        e9.pass_(cdus(ry(th9)), (0, 0, 0), (0, 0, 0), 0, 0)
        for _ in range(12):
            wq9 += alpha * SIM_DT
            th9 += wq9 * SIM_DT
        rec.append(e9.aos[0] * L.LSB_JUV / alpha)
    check(abs(rec[399] - 1.0) < 0.03 and abs(rec[599] - 1.0) < 0.03,
          f"constant offset acceleration {alpha} rad/s2 about Q, no feed-forward: AOSQ / alpha = "
          f"{rec[99]:.3f} at 10 s, {rec[199]:.3f} at 20 s, {rec[399]:.3f} at 40 s, {rec[599]:.3f} at 60 s "
          f"({e9.traps[1]} trap corrections)")

# jets as the AGC models them: two U jets for whole passes, then off; the plant's per-jet Q
# acceleration is 1JACCQ (the word), so the feed-forward is right apart from word truncation
J1Q = W["1JACCQ"]
e9 = L.RateEstimator()
th9, wq9, worst_j = 0.0, 0.0, 0.0
for k in range(100):
    on = 10 <= k < 20                                         # jets on after passes 10..19
    js = (0, L.jet_seconds_word(400, 2) if 11 <= k <= 20 else 0, 0)   # reported a pass later
    e9.pass_(cdus(ry(th9)), js, (W["1JACC"], J1Q, W["1JACCR"]), 0, 0)
    worst_j = max(worst_j, abs(e9.omega[1] - wq9 / L.LSB_RATE))
    for _ in range(12):
        wq9 += (2.0 * J1Q * L.SC_JPQR / L.B14 if on else 0.0) * SIM_DT
        th9 += wq9 * SIM_DT
check(e9.traps[1] == 0 and worst_j < 45,
      f"two U jets for 1 s (Q rate {DEG(wq9):.2f} deg/s): the jet feed-forward carries OMEGAQ "
      f"within {worst_j:.0f} counts ({DEG(worst_j * L.LSB_RATE):.3f} deg/s) of the truth without a trap "
      f"correction")

bad9 = 0
rng9 = np.random.default_rng(99)
for trial in range(40):
    e9 = L.RateEstimator()
    est = [0.0] * 6 + [2.0] * 3 + [0.0] * 10
    c0 = rng9.integers(-16384, 16384, size=3)
    for k in range(60):
        c0 = (c0 + rng9.integers(-30, 31, size=3) + 16384) % 32768 - 16384
        js = tuple(int(x) for x in rng9.integers(-1638 * 4, 1638 * 4, size=3))
        j1 = tuple(int(x) for x in rng9.integers(300, 900, size=3))
        qa, ra = (int(x) for x in rng9.integers(-6000, 6000, size=2) * rng9.integers(0, 2, size=2))
        rs = e9.pass_(tuple(int(x) for x in c0), js, j1, qa, ra)
        est, rx = L.est_pass_xp([np.float64(x) for x in est], [np.float64(x) for x in c0],
                                [np.float64(x) for x in js], [np.float64(x) for x in j1],
                                np.float64(qa), np.float64(ra), np.bool_(k == 0), np)
        ref = e9.omega + e9.traped + e9.n + e9.aos + e9.aosterm + list(e9.old) + e9.traps
        if [float(x) for x in est] != [float(x) for x in ref] or [float(x) for x in rx] != rs:
            bad9 += 1
check(bad9 == 0, "est_pass_xp equals RateEstimator on 2,400 random passes (CDU steps, jets, QACCDOT)")

# ---------------------------------------------------------------------------------------
header("10. GtsDapE (scalar) and dge_tick_xp (numpy) in lockstep, closed loop, rigid body")
TABS_E = L.dge_tables(L.POWERDB_RAD, 7000.0, 7800.0)


def logmap(m):
    """Rotation vector of the rotation matrix m."""
    c = max(-1.0, min(1.0, (np.trace(m) - 1.0) / 2.0))
    th = math.acos(c)
    v = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]]) / 2.0
    return v if th < 1e-9 else v * th / math.sin(th)


def est_run(name, e0, w0, g0=(0.0, 0.0), t_end=30.0, ramp=None, check_xp=True):
    """As gimbal_run, with the estimator: the attitude is a rotation matrix (body x = R, y = Q,
    z = P) integrated from the body rates; the DAP sees the CDUs of it and the errors from the
    rotation to the commanded pitch (about world y).  e0 = (P, Q, R) deg as a rotation vector."""
    dap = L.GtsDapE(TABS_E, SIM_DT)
    dap.reset(MASS, T_HOVER)
    dap.g = {"q": RAD(g0[0]), "r": RAD(g0[1])}
    s = L.dge_initial_state(TABS_E, MASS, T_HOVER)
    s[29], s[30] = RAD(g0[0]), RAD(g0[1])
    a = rot(np.radians([e0[2], e0[1], e0[0]]), 1.0)
    w = np.radians([w0[2], w0[1], w0[0]])                # body x, y, z
    n_ticks = int(round(t_end / SIM_DT))
    worst, logic_bad, jet_uv, gmax, cmd_q = 0.0, 0, 0.0, 0.0, 0.0
    names = L.DGE_NAMES
    exact = [k for k in range(L.DGE_STATE_LEN) if names[k] not in ("p_rem", "v_rem", "u_rem", "jets")]
    late = []
    for i in range(n_ticks):
        if ramp is not None and i % 15 == 0:
            cmd_q = RAD(ramp) * min(i * SIM_DT, 10.0)
        gq, gr = dap.gimbal()
        aq, ar = TL * math.sin(gq) / I_Q, TL * math.sin(gr) / I_R
        phi = logmap(ry(cmd_q).T @ a)                    # actual - desired, body axes
        c = cdus(a)
        truth = (aq, ar, w[2], w[1], w[0])
        n_p, n_u, n_v = dap.step(gq, gr, c, phi[2], phi[1], phi[0], T_HOVER, MASS, truth)
        if check_xp:
            gq2, gr2 = L.gimbal_angles(s, np, SIM_DT)
            s, xp_, xu, xv = L.dge_tick_xp(s, gq2, gr2, c, phi[2], phi[1], phi[0], T_HOVER, MASS,
                                           TABS_E, np, SIM_DT, truth)
            worst = max(worst, abs(float(xp_) - n_p), abs(float(xu) - n_u), abs(float(xv) - n_v),
                        abs(float(gq2) - gq), abs(float(gr2) - gr))
            v = dap.vector()
            worst = max(worst, abs(float(v[13]) - float(s[13])))
            if not np.array_equal(v[exact], s[exact]):
                logic_bad += 1
                if logic_bad < 3:
                    diff = [(names[k], v[k], float(s[k])) for k in exact if v[k] != s[k]]
                    print(f"  {name} tick {i}: state differs {diff}")
        tq = (n_u - n_v) * TQJ + TL * math.sin(gq)
        tr = (n_u + n_v) * TRJ + TL * math.sin(gr)
        w = w + np.array([tr / I_R, tq / I_Q, n_p * TPJ / I_P]) * SIM_DT
        a = a @ rot(w, SIM_DT)
        jet_uv += (abs(n_u) + abs(n_v)) * SIM_DT
        gmax = max(gmax, abs(gq), abs(gr))
        if i * SIM_DT >= t_end - 10.0:
            e = dap.est
            late.append((DEG(abs(e.omega[1] * L.LSB_RATE - w[1])), DEG(abs(e.omega[2] * L.LSB_RATE - w[0])),
                         DEG(abs(e.aos_word(0) * L.LSB_JUV - aq)), DEG(abs(phi[1])), DEG(abs(phi[0]))))
    lt = np.array(late)
    return dict(case=name, worst=worst, logic_bad=logic_bad, jet_uv_s=jet_uv, gimbal_max=DEG(gmax),
                q_last10=lt[:, 3].max(), r_last10=lt[:, 4].max(), wq_err=lt[:, 0].max(),
                wr_err=lt[:, 1].max(), aosq_err=lt[:, 2].max(), traps=tuple(dap.est.traps),
                gts=dap.cnt["gts"], rcs=dap.cnt["rcs"])


rows10 = [
    est_run("Q 0.5 deg", (0, 0.5, 0), (0, 0, 0)),
    est_run("Q 1.2 deg", (0, 1.2, 0), (0, 0, 0)),
    est_run("Q 3 deg", (0, 3.0, 0), (0, 0, 0)),
    est_run("Q 2, R -1.5 deg, rates", (0, 2.0, -1.5), (0, 0.3, -0.2)),
    est_run("Q 10 deg", (0, 10.0, 0), (0, 0, 0), t_end=40.0),
    est_run("P 2 deg", (2.0, 0, 0), (0, 0, 0)),
    est_run("gimbal +2/-1 deg", (0, 0, 0), (0, 0, 0), g0=(2.0, -1.0), t_end=40.0),
    est_run("Q ramp 0.1 deg/s", (0, 0, 0), (0, 0, 0), ramp=0.1, t_end=30.0),
    est_run("Q ramp 0.5 deg/s", (0, 0, 0), (0, 0, 0), ramp=0.5, t_end=30.0),
]
R10 = pd.DataFrame(rows10)
print(R10.to_string(index=False, float_format=lambda x: f"{x:9.3g}"))
check((R10.logic_bad == 0).all() and R10.worst.max() < 1e-12,
      f"lockstep over {len(R10)} runs: every word equal every tick (estimator included), jets and "
      f"gimbal angles within {R10.worst.max():.1e}")
check(R10.wq_err.max() < 0.2 and R10.wr_err.max() < 0.2,
      f"in the last 10 s of every run OMEGAQ, OMEGAR within {max(R10.wq_err.max(), R10.wr_err.max()):.3f} "
      f"deg/s of the true rates")

# ---------------------------------------------------------------------------------------
header("11. Eagle's centre-of-gravity offset (plant, variant DGEC)")

for w_lb, ya, za in L.CG_TABLE_A1:
    ox, oy = L.cg_offset_xp(w_lb * L.LB_KG)
    check(abs(ox / L.IN_M - za) < 1e-9 and abs(oy / L.IN_M - ya) < 1e-9,
          f"cg_offset_xp at {w_lb:,.1f} lb gives Table A-I's YA {ya}, ZA {za} in")
rng11 = np.random.default_rng(11)
worst_t = 0.0
for _ in range(2000):
    t_n, l_m = rng11.uniform(5e3, 5e4), rng11.uniform(0.8, 1.6)
    gq_, gr_ = rng11.uniform(-0.1, 0.1, size=2)
    ox, oy = rng11.uniform(-0.1, 0.1, size=2)
    sq, sr = math.sin(gq_), math.sin(gr_)
    f = t_n * np.array([-sq, sr, math.sqrt(1.0 - sq * sq - sr * sr)])
    ref_t = np.cross(np.array([-ox, -oy, -l_m]), f)
    got = np.array(L.cg_torque_xp(t_n, l_m, sq, sr, ox, oy, np))
    worst_t = max(worst_t, float(np.abs(got - ref_t).max() / (t_n * l_m)))
check(worst_t < 1e-12, f"cg_torque_xp equals (pivot - CG) x thrust on 2,000 random cases ({worst_t:.1e} of T L)")
worst_z, trims = 0.0, []
for m in np.linspace(6900.0, 15300.0, 85):
    ox, oy = L.cg_offset_xp(m)
    lp = L.lpvt_cg(m)
    tq_, tr_ = L.cg_trim_xp(ox, oy, lp, np)
    worst_z = max(worst_z, max(abs(v) for v in L.cg_torque_xp(1.0, lp, math.sin(tq_), math.sin(tr_), ox, oy, np)))
    trims.append((m, DEG(tq_), DEG(tr_)))
tr_arr = np.array(trims)
check(worst_z < 1e-15, f"zero torque at cg_trim_xp from 6,900 to 15,300 kg ({worst_z:.1e} N m per N); trim Q "
      f"{tr_arr[:, 1].min():.3f} to {tr_arr[:, 1].max():.3f} deg, R {tr_arr[:, 2].min():.3f} to "
      f"{tr_arr[:, 2].max():.3f} deg")
LP_TD = L.lpvt_cg(MASS)
OX, OY = L.cg_offset_xp(MASS)
TRIM_Q, TRIM_R = L.cg_trim_xp(OX, OY, LP_TD, np)


def cg_run(name, g0, t_end=60.0):
    """est_run's rigid body and GtsDapE, with the thrust torque of the offset CG (Eagle at touchdown,
    hover), holding pitch 0; the gimbal starts at g0 (rad)."""
    dap = L.GtsDapE(TABS_E, SIM_DT)
    dap.reset(MASS, T_HOVER)
    dap.g = {"q": g0[0], "r": g0[1]}
    a = np.eye(3)
    w = np.zeros(3)
    jet_uv, late, settle = 0.0, [], None
    for i in range(int(round(t_end / SIM_DT))):
        gq, gr = dap.gimbal()
        tr_g, tq_g, tp_g = L.cg_torque_xp(T_HOVER, LP_TD, math.sin(gq), math.sin(gr), OX, OY, np)
        aq, ar = tq_g / I_Q, tr_g / I_R
        phi = logmap(a)
        n_p, n_u, n_v = dap.step(gq, gr, cdus(a), phi[2], phi[1], phi[0], T_HOVER, MASS, (aq, ar, w[2], w[1], w[0]))
        tq = (n_u - n_v) * TQJ + tq_g
        tr = (n_u + n_v) * TRJ + tr_g
        w = w + np.array([tr / I_R, tq / I_Q, (n_p * TPJ + tp_g) / I_P]) * SIM_DT
        a = a @ rot(w, SIM_DT)
        jet_uv += (abs(n_u) + abs(n_v)) * SIM_DT
        off = max(abs(gq - TRIM_Q), abs(gr - TRIM_R))
        if settle is None and off < RAD(0.05) and abs(DEG(phi[1])) < 0.2 and abs(DEG(phi[0])) < 0.2:
            settle = i * SIM_DT
        if i * SIM_DT >= t_end - 10.0:
            e = dap.est
            late.append((DEG(off), DEG(abs(phi[1])), DEG(abs(phi[0])),
                         DEG(abs(e.aos_word(0) * L.LSB_JUV - aq)), DEG(abs(e.omega[1] * L.LSB_RATE - w[1])),
                         DEG(gq - TRIM_Q), DEG(gr - TRIM_R)))
    lt = np.array(late)
    return dict(case=name, gimbal_off_last10=lt[:, 0].max(),
                gimbal_mean_off_last10=max(abs(lt[:, 5].mean()), abs(lt[:, 6].mean())),
                q_last10=lt[:, 1].max(), r_last10=lt[:, 2].max(),
                aosq_err=lt[:, 3].max(), wq_err=lt[:, 4].max(), jet_uv_s=jet_uv, first_settled_s=settle,
                traps=tuple(dap.est.traps), notallow=dap.cnt["notallow"])


rows11 = [cg_run("start trimmed", (TRIM_Q, TRIM_R)), cg_run("start at 0 (untrimmed)", (0.0, 0.0), t_end=90.0)]
R11 = pd.DataFrame(rows11)
print(f"Eagle at touchdown: CG offset ox {OX * 100:.3f} cm (LM Z), oy {OY * 100:.3f} cm (LM Y); L,PVT-CG "
      f"{LP_TD:.4f} m; trim Q {DEG(TRIM_Q):.3f} deg, R {DEG(TRIM_R):.3f} deg; untrimmed offset acceleration Q "
      f"{DEG(T_HOVER * OX / I_Q):.3f} deg/s2")
print(R11.to_string(index=False, float_format=lambda x: f"{x:9.3g}"))
# The GTS drives the gimbal in whole passes at 0.2 deg/s, so once trimmed it hunts about the trim by a drive or
# three (0.02-0.06 deg); settled = on the trim on average, within 0.1 deg throughout the last 10 s.
check(R11.gimbal_mean_off_last10.max() < 0.02 and R11.gimbal_off_last10.max() < 0.1 and R11.q_last10.max() < 0.2
      and R11.r_last10.max() < 0.2,
      f"with the offset CG the gimbal settles on the trim (last 10 s: mean within "
      f"{R11.gimbal_mean_off_last10.max():.3f} deg, hunting within {R11.gimbal_off_last10.max():.3f} deg) and holds "
      f"the attitude (Q within {R11.q_last10.max():.3f}, R within {R11.r_last10.max():.3f} deg), trimmed or not at "
      f"the start")

# ---------------------------------------------------------------------------------------
header("Result")
if FAILS:
    print(f"{len(FAILS)} check(s) failed:")
    for f in FAILS:
        print("  - " + f)
    sys.exit(1)
print("all checks passed")
