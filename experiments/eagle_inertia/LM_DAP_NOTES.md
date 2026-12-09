# LM RCS jet law (Luminary 099): port notes

`lm_dap.py` ports TJETLAW and 1/ACCS + 1/ACCONT. `test_lm_dap.py` checks it; run it from this folder with `python -I test_lm_dap.py` (a few minutes; it needs numpy and pandas).

Line references are to the Luminary099 directory of chrislgarry/Apollo-11. File abbreviations:

| Abbreviation | File |
|---|---|
| TJET | TJET_LAW.agc |
| AOS | AOSTASK_AND_AOSJOB.agc |
| QR | Q,R-AXES_RCS_AUTOPILOT.agc |
| PAX | P-AXIS_RCS_AUTOPILOT.agc |
| KAL | KALMAN_FILTER.agc |
| ERAS | ERASABLE_ASSIGNMENTS.agc |
| DAPI | DAP_INTERFACE_SUBROUTINES.agc |
| TRIM | TRIM_GIMBAL_CONTROL_SYSTEM.agc |
| IDLE | DAPIDLER_PROGRAM.agc |
| CC | CONTROLLED_CONSTANTS.agc |
| FF | FIXED_FIXED_CONSTANT_POOL.agc |

**Ported case.**
- Undocked LM with the descent stage, DPS burning (DRIFTBIT 0), auto mode.
- No jet failures.
- No translation: SENSETYP 0 in a DPS burn (QR:101-109).
- ALLOWGTS 0.
- AOS is an input; 0 is used.

`accont(..., drift=True / allowgts=True / aos_u, aos_v)` covers the variants that only change 1/ACCONT's outputs.

The port reproduces the AGC word arithmetic:
- MP keeps the high word, truncated toward zero. DV truncates.
- Constants are the assembled DEC values.
- E is truncated to its scale. Outputs are whole T6 counts.

## 1. Scales and conversions (value = counts x scale / 16384)

| Quantity | Scale | 1 count |
|---|---|---|
| E into TJETLAW (P: CALCPERR PAX:904-919; U,V: ROT-TOUV of Q/RERROR QR:474-512) | pi rad | 0.01099 deg |
| Fine E, DB, FIREDB, COASTDB, AXISDIST, FLAT, FIREFCT | pi/4 rad | 0.002747 deg |
| EDOT = OMEGA - OMEGAD (PAX:924-926, 1043-1050; U,V via ROT-TOUV QR:65-67) | pi/4 rad/s | 0.002747 deg/s |
| Fine EDOT (SCALEDOT TJET:148) | pi/32 rad/s | |
| 1/ANET, 1/ACOAST, ACCFCTZ1, ACCFCTZ5 | 2^7/pi s^2/rad | 0.002487 s^2/rad |
| TJ inside TJETLAW, TTOAXIS | 4 s | 0.244 ms |
| HH (double precision; high word used in tests) | 8 s^2 | 0.488e-3 s^2 |
| TJP/TJU/TJV, TIME6 | 10.24 s | 0.625 ms |
| 1JACC (P), 1JACCQ, 1JACCR (per jet) | pi/4 rad/s^2 | |
| 1JACCU/V, AOSQ/R/U/V | pi/2 rad/s^2 | |
| LEMMASS | 2^16 kg | 4 kg |
| TRAPEDP/Q/R | pi/40 rad (= rate at pi/4 over 0.1 s) | |

**Conversions used by TJETLAW:**
- **To T6 counts.** TJ(T6) = MP(TJ at 4 s, +/-SENSOR), with SENSOR = 0o14400 = 6400 = 4/10.24 (TJET:284-287, 510). The output resolution is therefore 0.625 ms.
- **E.** E at pi becomes 4E at pi/4 (TJET:129-132).
- **EDOT.** EDOT at pi/4 becomes 8 EDOT at pi/32 (TJET:141-148).
- **1/ANET.** The word stores 0.5/ACC at 2^6/pi, which is the same number as 1/ACC at 2^7/pi (TJET:180).

## 2. Sign conventions

**Error and rate.**
- E = actual - desired: CDU - CDUD (QR:474-500, PAX:904-917).
- EDOT = OMEGA - OMEGAD.
- A positive TJ fires the jets that give positive acceleration about the axis.

**Axis directions.**
- U and V come from Q and R through ROT-TOUV (QR:783-803): U = -COEFFQ*Q + COEFFR*R ("-COEFFQ.(Q) + COEFFR.(R) IS NOW IN A", QR:797), and V = COEFFQ*Q + COEFFR*R.
- +U jets accelerate +Q and +R. +V jets accelerate -Q and +R. Each U or V jet gives 1JACCQ and 1JACCR (ROTORQUE KAL:84-93).
- With the AGC's COEFFQ and COEFFR, a U jet has zero V component and vice versa; the test checks this.

**TJETLAW's internal frame.**
- TJETLAW works with EDOT >= 0. When EDOT <= 0, including +0 and -0, it negates E and EDOT, adds 1 to ADRSDIF1/2 (the EDOT <= 0 words), and sets ROTSENSE = -SENSOR (TJET:100-116).
- In that frame, E > 0 means the error is growing.

## 3. TJETLAW formulas

In this section, EDOT >= 0 (after the reflection). a is the net jet acceleration (from 1/ANET) and ac is the coast acceleration (from 1/ACOAST).

**Tests on entry.**
- **E test** (TJET:122-128). MP BIT5 gives E/1024. If |E| >= 1024 counts (pi/16, 11.25 deg), go to RUFLAW2 when E > 0 or RUFLAW1 when E < 0.
- **EDOT test** (TJET:138-144). If EDOT >= 2048 counts (pi/32, 5.625 deg/s), go to RUFLAW3. Otherwise the fine law runs.

**Fine law.**
- **EDOTSQ.** EDOTSQ = MP(SQUARE(EDOT), BIT13) (TJET:150-155).
- **Jet choice** (ERRTEST TJET:157-172). Max jets apply when |E| - 3 deg - FIREDB > 0 or SENSETYP = 0; then ADRSDIF2 += 2 and NUMBERT = 4. Otherwise NUMBERT = SENSETYP - 1, which selects one +X or -X jet.
- **FIREFCT** (TJET:177-187). FIREFCT = FIREDB - E - EDOTSQ*1/ANET = FIREDB - E - EDOT^2/(2a). If it is <= 0, go to zones 1-3.
- **Zones 4 and 5** (TJET:189-198). Compute f = E + EDOT^2/(2 ac) + COASTDB. If f <= 0, go to zone 5.

**Zone 4** (TJET:201-235). Coast. Exception: the TJ register (left over after RATELOOP) is firing against EDOT, i.e. MP(-TJETU, ROTSENSE) > 0. Then:
- **Powered (FLAT = 0).** If AXISDIST - FIREFCT > 0, use the zone-1 formula with A = FIREFCT.
- **Drifting.** If FIREFCT - 2 FIREDB <= 0, use zones 2 and 3.

**Zone 5** (TJET:237-323). Fires along EDOT: plus jets when EDOT > 0; when EDOT <= 0, ADRSDIF2 -= 2.
- H = 4 f ACCFCTZ5 (double precision, at 8 s^2). TT = 1/ANET2 * EDOT (at 4 s).
- If H - .05 TT - 2 counts <= 0: TJ = H/(TT + .025) (FORMULA1), then CHKMINTJ.
- Else, if H - .15 TT - .01125 <= 0: TJ = (H + .00375)/(TT + .1) (FORMULA2). No minimum check.
- Otherwise FULLTIME.
- These are chord approximations of the root of t^2 + 2 TT t - 2H = 0.

**Z123COMP** (TJET:328-339). ROTSENSE flips, so the jets brake. TTOAXIS = EDOT/a. If TTOAXIS > 150 ms (-TJMAX), FULLTIME.

**Zones 1 to 3.**
- **Split** (TJET:341-351). If FIREFCT + FLAT <= 0, zone 1 with A = FIREFCT + FLAT. Otherwise zones 2 and 3.
- **Zones 2 and 3** (TJET:355-365). If TTOAXIS <= ZONE3LIM, zone 3: TJ = BIT6 at 4 s (7.8125 ms), which is 12 T6 counts = 7.5 ms; TJ = +0 if EDOT = 0. Otherwise zone 2: TJ = TTOAXIS.
- **Zone 1** (TJET:367-414). H = 4 (A - AXISDIST) ACCFCTZ1, where ACCFUN = -1/(a(1 + a/ac)).
  - If .5(.15 - TT)^2 <= H: FULLTIME.
  - Else, if H <= 2 counts (0.98e-3 s^2): TJ = H/.025 + TT (FORMULA3), then CHKMINTJ.
  - Otherwise TJ = H/.1 + TT + .0375.
  - The burn reverses the rate so that a coast at ac would stop at FIREDB - AXISDIST.

**Common exits.**
- **CHKMINTJ** (TJET:419-423). TJ <= 82 counts at 4 s (TJMIN, 20 ms) becomes 0. The smallest time that passes is 32 T6 counts, 20.0 ms.
- **FULLTIME** (TJET:280). BIT11 at 4 s = 250 ms = 400 T6 counts. Its only purpose is to exceed 150 ms; see "IF TJET GREATER THAN 150 MSEC, ASSIGN IT VALUE OF 250 MSEC, SINCE THIS IS ENOUGH TO ASSURE NO SKIP NEXT CSP" (TJET:277-278).

**Rough laws** (TJET:426-503; RUFSETUP sets NUMBERT = 4 and FIREFCT = NEGMAX).
- **RUFLAW1** (E <= -11.25 deg). Set d = EDOT - RUFRATE, where RUFRATE = .1444 at pi/4 = 6.5 deg/s.
  - If d > 0: brake to 6.5 deg/s.
  - If d <= 0 (SMALRATE): accelerate along EDOT up to 6.5 deg/s. ROTSENSE does not flip, and ADRSDIF2 += 1 or -1.
- **RUFLAW2** (E >= 11.25 deg). Fire to 6.5 deg/s back toward zero: delta = RUFRATE + EDOT. Overflow gives FULLTIME.
- **RUFLAW12.** TJ = delta * 1/ANET(max) at 32 s. If it is >= 4 s, FULLTIME. Otherwise it is shifted by 3 bits to the 4 s scale, then CHKMINTJ.
  - Computed times up to 3.9994 s pass through unchanged.
  - The comment at TJET:448-449 says "EXCEEDS 4 SECONDS, SET TJET TO TJMAX"; the code jumps to FULLTIME.
- **RUFLAW3** (|E| < 11.25 deg, EDOT >= 5.625 deg/s). Compute MP(E - FIREDB, BIT11) + MP(SQUARE(EDOT), 1/ANET) at 4 pi. If <= 0, coast; otherwise FULLTIME.

**RETURNTJ** (TJET:284-297).
- TJETx = MP(TJ, ROTSENSE).
- If TJ * ACCSWx > 0, NUMBERT := 4. This forces two jets when 1/ACCONT found one jet too weak against AOS. For P, INDEX AXISCTR reads BLOCKTOP-1 (AOSRTERM); this is harmless, because P does not use NUMBERT.

## 4. 1/ACCS and 1/ACCONT formulas

**Mass and jet accelerations.**
- **Mass** (AOS:111-117, 151-164). LEMMASS = MASS. In descent it is clamped to [LODESCNT + HIASCENT, HIDESCNT]. LODESCNT is 1750 kg and HIDESCNT is 15300 kg (CC:221-222). HIASCENT is a pad load (ERAS:1681); the default here is FULLAPS = 5050 kg (CC:206).
- **Jet accelerations** (AOS:168-195; coefficients AOS:427-449). 1JACCx = A/(LEMMASS + C) + B, using DV and AD, in the loop order R, Q, P.
- **EPSILON** (AOS:200-211). EPSILON = (1JACCQ - 1JACCR)/1JACCQ, limited to .42265. The DV dividend's low word is L, which still holds the remainder of the P-axis DV.
- **Coefficients** (AOS:212-221). COEFFR = .70711 + .35356 eps and COEFFQ = (eps - 1) COEFFR. The BIGIQ branch (AOS:223-242) is not reached inside the descent mass limits.
- **1JACCU** (AOS:243-254). 1JACCU = 1JACCV = (-COEFFQ 1JACCQ + COEFFR 1JACCR), moved from pi/4 to pi/2.

**Deadbands and the flat zone.**
- **DBVALs** (AOS:593-601, 1037-1039). DBVAL1 = DB, DBVAL3 = .5 DB, DBVAL2 = -.75 DB.
- **Deadband in P63.** PFLITEDB sets DB = POWERDB = DEC .02222 at 45 deg, which assembles to 364 counts = 0.99976 deg (DAPI:102-111). The call is at THE_LUNAR_LANDING.agc:227-229.
- **FLAT and ZONE3LIM** (AOS:612-625, 887-888). FLAT = FLATVAL (0.8 deg, 291 counts) if DRIFTER + ALLOWGTS > 0, else 0. When FLAT is nonzero, ZONE3LIM = ZONE3MAX (72 counts = 17.58 ms) when drifting, or 0 with GTS. When FLAT = 0 the store is skipped: "BZF DOPAXIS # IF POWERED AND NO GTS, START P AXIS" (AOS:621-622). ZONE3LIM then keeps a stale value, which TJETLAW cannot read.
- **AMIN.** AMIN = OCT 77377 at pi/2 = pi/128 rad/s^2 = 1.406 deg/s^2. It is named "-.03R/S2" (AOS:1056); INV03 = 1/AMIN = POSMAX.
- **INVERT** (AOS:942-947). 1/x = BIT9/x, as a DV with L = 0.

**P axis** (AOS:627-649, 890-898).
- ANET = 1JACC word (the 2-jet value at pi/2).
- 1/ANETP = INVERT(1JACC).
- PACCFUN = -BIT9 * 1/ANETP / (1JACC + BIT9) = -1/(ANET(1 + ANET/AMIN)).
- 1/ACOSTP = 1/AMIN.
- FIREDB = DB, COASTDB = DB + FLAT, AXISDIST = 0.

**U and V axes** (BOTHAXES AOS:659-850). s = SIGNAOS and a = |AOS|.
- **Coast acceleration.** If a <= AMIN (NOTMUCH), ACOAST = AMIN both ways. Otherwise ACOAST against AOS = 9/8 a, and AMIN the other way (SKIPDB1 AOS:706-715).
- **Net accelerations.**
  - Max, aided: 2*1JACCU + a.
  - Min, aided: 1JACCU + a.
  - Max, opposed: 2*1JACCU - a, floored at AMIN (NETNEG).
  - Min, opposed: 1JACCU - a. If this is <= AMIN, FIXMIN copies the max-opposed values and sets ACCSW = -1 (AOS > 0) or +1 (AOS < 0) (AOS:986-1000).
- **ACCFUN.** For the aided cases, ACCFUN = -1/(ANET(1 + ANET/AMIN)) (DO1/NET+, AOS:968-979). For the opposed cases, the ratio is MP(ANET, 1/ACOAST) (1/NETMIN AOS:960-963). This truncation is why, at AOS = 0, the min-jet ACCFUN words differ: -2388 against -2385.
- **Deadbands with AOS = 0** (NOAOS). DB1 = DB2 = DB3 = DB4 = DB.
- **Deadbands with AMIN/2 < a <= AMIN** (SOMEAOS). DB3(4) = .5 DB and DB4(3) = DB.
- **Deadbands with a > AMIN, powered, no GTS** (BIGAOS).
  - DB2(1) = 2 DB.
  - DB1(2) = (1 - 8a) DB, with a as a fraction of pi/2 (that is, 1 - 16a/pi with a in rad/s^2). If a > .1875 of pi/2, DB1(2) = -.5 DB instead.
  - DB3(4) = -.75 DB.
  - DB4(3) = 2 DB as coded. The comment says "DB4(3) = 1 DB" (AOS:684-686), but TS stores the sum that ADS left in A.
- **Stored words** (AOS:903-914). FIREDB = (DB1, DB2), COASTDB = (DB4, DB3), and AXISDIST = (DB1 - DB3 + FLAT, DB2 - DB4 + FLAT).
- **Drift or GTS** (DRFDB, AOS:917-931). FIREDB = DB, COASTDB = DB + FLAT, AXISDIST = 0.

**Block layout.**
- The 16 words per axis are at BLOCKTOP + 16 + AXISDIFF + k (ERAS:1894-1910). AXISDIFF is P -16, U 0, V +16 (TJET:507-509).
- Slot by slot:
  - Slots 0-3 hold 1/ANET: min-, min+, max-, max+.
  - Slots 4-5 hold 1/ACOAST for EDOT > 0 and EDOT <= 0.
  - Slots 6-9 hold ACCFUN in the same order as slots 0-3.
  - Slots 10-11 hold FIREDB, slots 12-13 COASTDB and slots 14-15 AXISDIST, each for EDOT > 0 and EDOT <= 0.
  - Here "-" and "+" mean the jets that give minus or plus torque.
- **Who reads what.**
  - With EDOT > 0, zones 1-3 use minus jets (slots 0/2, 6/8). With EDOT <= 0, zone 5 also uses minus jets.
  - With EDOT <= 0, zones 1-3 use plus jets; with EDOT > 0, zone 5 uses plus jets.
  - P slots 0, 1, 6, 7 hold ACCSWU, ACCSWV, FLAT and ZONE3LIM. TJETLAW never reads them as P parameters, because P always uses max jets.
- `SLOT_TABLE` in `lm_dap.py` names every slot.

## 5. Values at 7,327 kg and DB = POWERDB

LEMMASS word 1831 corresponds to 7,324 kg. The mass is not clamped while HIASCENT < 5,572 kg.

**Jet accelerations.**

| Word | Counts | Value |
|---|---|---|
| 1JACC (P, per jet) | 856 | 0.041034 rad/s^2. 1 jet 2.351, 2 jets 4.702, 4 jets 9.404 deg/s^2 |
| 1JACCQ | 871 | 0.041753 rad/s^2 (2.392 deg/s^2) |
| 1JACCR | 724 | 0.034706 rad/s^2 (1.989 deg/s^2) |
| 1JACCU = 1JACCV | 555 | 0.053210 rad/s^2. 1 jet 3.049, 2 jets 6.097 deg/s^2 |
| EPSILON | 2765 | 0.16876 |
| COEFFQ | -10441 | -0.63727 |
| COEFFR | 12562 | 0.76672 |

**Parameter words.**

| Axis | 1/ANET max | 1/ANET min | ACCFUN max | ACCFUN min | 1/ACOAST |
|---|---|---|---|---|---|
| P | 4899 = 12.183 s^2/rad (4.703 deg/s^2) | - | -1127 = -2.803 | - | 16383 = 40.74 (ACOAST 1.406 deg/s^2) |
| U, V | 3778 = 9.395 (6.098 deg/s^2) | 7557 = 18.79 (3.049 deg/s^2) | -708 = -1.761 | -2388 (minus jets) / -2385 (plus jets) | 16383 |

**Deadband words, all axes and both EDOT signs.**
- FIREDB = COASTDB = 364 = 0.99976 deg.
- AXISDIST = 0 and FLAT = 0.
- ZONE3LIM is not written.
- The zone-4 keep-firing branch cannot fire, because it needs AXISDIST > FIREFCT > 0.

**Time quanta.**
- The smallest time that passes CHKMINTJ is 20.0 ms.
- FULLTIME is 250 ms.
- Zone 3 gives 7.5 ms from TJETLAW, raised to 13.75 ms by the jet code. Zone 3 is not reachable here.
- The rough laws aim for 6.498 deg/s.

## 6. DAP timing and skip logic

**Pass sequence.**
- PAXIS runs on T5RUPT every 100 ms ("CA MS100; ADS TIME5", PAX:43-44; started at IDLE:167-170). In one pass:
  1. CDUs are read (PAX:59-64), and the desired CDUs are advanced by DELCDU (PAX:71-86).
  2. RATELOOP (KAL:37-83), through SUPERJOB (PAX:408).
  3. Rate derivation (PAX:139-347).
  4. Offset estimator (PAX:349-384).
  5. P skip test (PAX:422-425).
  6. P law and jets (PURGENCY, HEADTJET, PJETSLEC; PAX:830-962).
  7. QRAXIS (PAX:1043-1056), then Q,R: GTS or RCS (QR:59-67, TRYGTS QR:436-466).
  8. RCS path: ROT-TOUV of rates and errors, then TJLAW for V first, then U (QR:517-539). OMEGAV doubles as EDOT, so V must go first.
- P jets are therefore commanded a few ms before the U and V jets. The CDU-to-jet latency is not in the listing.

**RATELOOP (KAL:37-83).** It runs at the start of every pass, including passes that are skipped.
- If |TJ| > 161 counts, TJ -= 160 toward zero, and 0.1 s is booked as fired.
- Otherwise TJ := 0, and TJ x 11 is booked ("MP ELEVEN # 10.24 PLUS", KAL:81).
- TJETLAW's zone-4 test reads this remainder.

**Skip logic.**
- **U and V.** SKIPU and SKIPV start at 4 (IDLE:146-148). In TJLAW (QR:521-527), SKIPx = 0 means "skip this pass and reset to 4". After a timed firing of |TJ| <= 240 counts (150 ms), DOSKIP sets SKIPx = 0 (QR:668-670).
- **P.** RCSFLAGS bit 12 is cleared after a timed firing (PAX:880-882). On the next pass, SKIPPAXS (PAX:452-455) skips P and sets the bit again.
- **Effect.** After every short firing, the next decision on that axis comes 200 ms later.
- **Reason.** "THE LIST IS EXACTLY 3 LONG. (THIS LEADS TO SKIP LOGIC AND 150MS LIMIT)" (QR:729). The T6 jet list (JTLST) holds one turn-off per axis.

**Long firings (TJ > 150 ms).**
- U and V: |TJ| > 240 counts (QR:601-604). P: |TJ| >= 240 counts (PAX:860-863).
- The jets are switched on with no T6 turn-off and no skip. The next pass reruns the law, which rewrites the command or turns the jets off (NOROTAT QR:620-626, JETSOFF PAX:897-900).

**Minimum firing.**
- |TJ| < 22 counts is raised to 22 counts = 13.75 ms.
- U and V: one jet, chosen by SENSETYP or LOSCALAR bit 0 (QR:630-649): "TIMES LESS THAN 14 MSEC ARE TAKEN TO CALL FOR A SINGLE-JET MINIMUM IMPULSE, WITH THE JET CHOSEN SEMI-RANDOMLY" (QR:569-570).
- P: stays at 2 jets (PAX:865-872).
- In this case, only zone 3 (7.5 ms) is ever below 22 counts.

**Jet counts.**
- U and V: 2 jets if NUMBERT > 3, else 1 (FEEDBACK QR:672-681).
- P: 4 jets if FIREFCT < -4 deg and |TJ| > 257 counts (HEADTJET PAX:950-962). Otherwise 2 jets, alternating systems A and B after each timed firing (ALTSYST PAX:886-893).
- Rough laws set FIREFCT = NEGMAX, so a long rough-law burn on P uses 4 jets. A 4-jet firing is always longer than 160 ms, so it always lasts a whole pass. That pass can overshoot a target rate by up to 0.18 deg/s; the law's 1/ANET assumes 2 jets.

## 7. How OMEGAP/Q/R are derived (PAX:139-384, KAL:37-94)

**Jet feed-forward** (KAL:84-94, PAX:139-142). DAPTEMPx is jets x seconds fired in the last pass, signed. From it:
- JETRATE = 1JACC * DAPTEMP1.
- JETRATEQ = 1JACCQ (U - V).
- JETRATER = 1JACCR (U + V).

**Measured rate** (PAX:154-240). CDU differences over one pass are rotated to body axes with M11..M32, then multiplied by 40 (DV by 1/40) to give a rate at pi/4. This "CDU rate" has a resolution of 0.11 deg/s.

**Trap.** Each pass, TRAPED += measured rate - OMEGA - (JETRATE + AOSTERM)/2 (PAX:162-175, 191-240).

**Correction.**
- The correction fires only if |TRAPED| >= 512 counts. That is 0.14 deg of angle, or 1.4 deg/s x 0.1 s. The pad load LMTRAP = 77001 = -510 gives this threshold: "TRAPSIZE > ABOUT 77001 %-1.4DEG/SEC" (PAX:266).
- When it fires: OMEGA += TRAPED/N, TRAPED := 0, and N := LMOMEGAN (0) (PAX:263-279).
- For Q and R also: AOS += 5 (TRAPED/N)/(N + LMKAOSN). With LMKAOSN = 60 this is dAOS = 10 dw/(N + 60) per second (PAX:285-341).
- N counts passes since the last correction. DAPIDLER starts N at 2 (IDLE:162-165).

**Every pass.** OMEGA += JETRATE + AOSTERM (PAX:279-283, 310-315, 342-347).

**AOS updates.**
- Powered flight (WORKTIME PAX:366-384): AOS += ACCDOT x 0.1 s, which is the trim-gimbal drive model, and AOSTERM = AOS x 0.1 s.
- Drifting flight: AOS and AOSTERM are zeroed (PAX:354-364).
- AOS reaches TJETLAW only through 1/ACCONT (AOSU and AOSV via ROT-TOUV, AOS:603-609). 1/ACCONT runs at the 1/ACCS cadence:
  - CALLACCS (DAPI:92-97) is called by PFLITEDB and the mass updates.
  - PAX:351 says "every 2 seconds" in powered flight.
  - The caller is not in these files.

**Lag and gains.**
- Commanded jet effects enter OMEGA on the next pass, with no filter.
- An unmodelled rate error dw is corrected only after about 1.4/|dw [deg/s]| passes: 1.4 s at 0.1 deg/s, 14 s at 0.01 deg/s. The correction uses the mean over that interval, so the rate has gain 1 at each trap event.
- The AOS gain is 10/(N + 60) per event, about 0.14 at N = 10.
- The pad loads are listed as "POSSIBLE VALUES" (ERAS:1684-1689).

## 8. Left out

- **GTS.** Not in `tjetlaw`/`axis_tick_xp` (variant D). Added later as `GtsDap` and `dg_tick_xp` (variant DG); see section 12.
- **Rate and offset estimator.** Not in variants D and DG, whose law takes E and EDOT (and, in DG, AOS) as given. Added later as `RateEstimator`, `GtsDapE` and `dge_tick_xp` (variant DGE); see section 13. Desired-rate (KALCMANU) inputs and 1/ACCS reruns outside AOSTASK are still not modelled.
- **Other modes.**
  - Jet failures: AOS:823-841, the SELCTSUB failure loop, and the alarms.
  - Docked control: SPSRCS.
  - Translation and ullage: SENSEGET, XTRANS, SNUFFBIT.
  - Manual minimum-impulse and rate-command modes.
  - Ascent coefficients, L,PVT-CG and ACCDOT.
- **Hardware.** Jet rise and tail-off, the AGC's channel-write latency, and the CDU-to-jet compute delay.

## 9. Uncertainties, ranked by closed-loop impact

1. **ALLOWGTS.** In descent, 1/ACCS calls TIMEGMBL (AOS:345-348). TIMEGMBL sets ALLOWGTS = 1 (TRIM:349-350) unless the gimbal drive would take more than 2 s (TRIM:399, 417-422), the gimbal is unusable (USEQRJTS), or the DAP is off (AOS:336-344). So the flown block most likely had FLAT = 0.8 deg, ZONE3LIM = 0 and COASTDB = DB + 0.8 deg on P, U and V, with Q and R normally on the trim gimbal. In the test's information run with that block, P parks anywhere within about +/-1.8 deg and stops firing.
2. **Rate source.** The port uses whatever rate it is given. The AGC's OMEGA is feed-forward plus a quantized trap correction: errors under 1.4 deg/s x 0.1 s are not corrected until they accumulate. True rates give a tighter limit cycle than the AGC had.
3. **AOS = 0 with a real disturbance.** In the information runs with 0.25-2 AMIN, the error sits 0.004-0.11 deg past the deadband edge, with jets in 145-300 passes per minute. With AOS matched, the cycle spans the deadband (2 AMIN: -0.86 to +1.17 deg, rates to 2.5 deg/s). Jet-seconds are the same either way; the disturbance sets them.
4. **Timing idealization.** Commands are applied at the sample instant, and the P/U/V offsets within a pass are ignored. In a 120 Hz simulator, apply the on-fraction of each 8.33 ms step from the T6 turn-off time.
5. **Jet model vs the simulator.** The law uses the 1/ACCS curve fit. The simulator's inertia and jet torque set the true accelerations. ROT-TOUV decouples U and V exactly only for the AGC's 1JACCQ/1JACCR ratio.
6. **Parameter refresh.** The port uses one static block. The AGC reruns 1/ACCS as mass and AOS change; at 15 kg/s, 1JACC changes about 1% per 10 s.
7. **Fixed-point details, checked by reading only (no emulator).**
   - DEC rounding is taken as round-half-away; LODESCNT 437.5 becomes 438.
   - MP and DV truncation.
   - The L carry into EPSILON.
   - AOS = -0 would swap the two min-jet ACCFUN words; this does not matter for SENSETYP = 0.
   - INVERT(256) is an improper DV; it is saturated to POSMAX.
8. **BIGAOS DB4.** The code gives 2 DB and the comment says 1 DB. This matters only when |AOS| > AMIN, powered, without GTS.
9. **HIASCENT pad load.** It only sets the lower mass clamp.
10. **RATELOOP's x11 for x10.24.** This affects the estimator only.
11. **Random single-jet choice.** This affects zone 3 only.

## 10. Using it in sim.py

**Error and rate.**
- The AGC's E is actual - desired. In `sim.py`, `(pos.angular().inverse() * setpoint).vector()` is desired relative to actual, so for small angles E is about -2 times that vector part. Better: use the rotation vector of actual relative to desired.
- EDOT = body rate - desired rate.

**Axes.**
- P is the body X (thrust) axis; Q and R are Y and Z. Form U and V errors and rates with `rot_to_uv(q, r, COEFFQ, COEFFR)`.
- A signed U jet count n gives (dQ, dR) = n (1JACCQ, 1JACCR); V gives n (-1JACCQ, 1JACCR). P jets give n 1JACC about X.

**Per-axis state.**
- Each axis keeps three things: the TJ register in T6 counts, a skip flag, and a turn-off time.
- Each 100 ms: run RATELOOP, the skip test, `tjetlaw_xp`, then the 150 ms and 13.75 ms rules. `AxisJetTimer` and `JetState` are the reference implementation; they are scalar Python.
- `tjetlaw_xp` needs float64 (`jax_enable_x64`) to stay bit-identical.

**Using the simulator's jet accelerations in the law.**
```python
acc = jet_accels(m)
w = dict(acc.words, **{"1JACC": round(a_p / (math.pi / 4) * 16384),
                       "1JACCU": round(a_u / (math.pi / 2) * 16384)})
prm = accont(m, db, accels=acc._replace(p=a_p, u=a_u, v=a_u, words=w))
```
Here a_p is the acceleration per P jet and a_u the U-axis acceleration per U jet, both in rad/s^2. Only these two words feed 1/ACCONT.

## 11. Test results (test_lm_dap.py)

**Parameter set.** The values in section 5 are asserted word by word:
- POWERDB = 364.
- 1JACCQ = 0.041753 rad/s^2.
- 1JACC/Q/R/U = 856/871/724/555, and EPSILON/COEFFQ/COEFFR.
- U and P 1/ANET and ACCFUN.
- FLAT = 0, FIREDB = COASTDB = DB, AXISDIST = 0, and 1/ACOAST = POSMAX.

**Scalar against vectorized.** `tjetlaw` and `tjetlaw_xp` (numpy) agree exactly in all 7 output fields on 234,000 points. Of these, 72,000 use the nominal parameters. The rest cover:
- the drift and ALLOWGTS blocks;
- AOS of +/-0.015, +/-0.027 and +0.04/-0.06 rad/s^2;
- masses of 15,000 and 6,900 kg;
- deadbands of 0.3 and 5 deg;
- random SENSETYP and TJ register values, and exact threshold words.

Coverage:
- Every zone code (1-5 and the four rough-law codes) and every branch code is reached.
- The nominal set never reaches zones 2 or 3, or the zone-4 continuation.

Other checks:
- All jet times are whole T6 counts.
- The smallest time through CHKMINTJ is 20.000 ms.
- Every FULLTIME exit is 400 counts.
- The largest TJ is 3.9994 s.
- P uses 4 jets only when |TJ| >= 258 counts.

**Spot checks.**
- FULLTIME: -250 ms.
- Zone 3 (drift block): 7.5 ms from TJETLAW, which the timer turns into 13.75 ms on one jet.
- Stepping E one count at a time past DB at 0.01 deg/s gives 0, 0, 27.5, 41.25 ... ms, so the jets come on 0.022 deg past DB.

**Closed loop.** These runs are a double integrator at 7,327 kg, using the unquantized 1/ACCS accelerations as truth (U 6.096 deg/s^2; P 4.701 deg/s^2 with 2 jets and 9.402 with 4). The law runs every 100 ms with RATELOOP carry-over, skip logic and T6 turn-offs. Initial errors were 0.5, 3, 10 and 30 deg, with rates of -5, -2, 0, 2 and 5 deg/s.

| Initial error | Settling time, U | Settling time, P |
|---|---|---|
| 0.5 deg | 0-3.4 s | 0-3.9 s |
| 3 deg | 1.3-3.8 s | 1.7-4.1 s |
| 10 deg | 2.7-7.3 s | 2.5-7.2 s |
| 30 deg | 5.6-9.8 s | 4.6-10.0 s |

Settling time is the time after which |E| <= DB + 0.05 deg.

- **Deadband hold.** Over the last 60 s of each 120 s run, the worst |E| is 1.0253 deg (U) and 1.0210 deg (P): at most 0.026 deg past DB.
- **Slew rate.** The 30 deg cases cruise at 6.46-6.58 deg/s. P overshoots up to +0.08 deg/s on a 4-jet pass; overshoots under 20 ms worth (0.094 deg/s) are left alone.
- **10 deg from rest.** Zone 5 builds only 4.5 deg/s. It stops firing as soon as a coast decelerating at AMIN would reach the near edge of the deadband, and in this run nothing decelerates the vehicle. The zone-1 braking then starts up to one pass (0.45 deg) late and overshoots to -1.32 deg.

## 12. The trim gimbal (GtsDap, dg_tick_xp; variant DG)

**Ported** (TRIM = TRIM_GIMBAL_CONTROL_SYSTEM.agc):
- Q,RORGTS / TRYGTS / CHKINGTS (QR:59-63, 437-466). GTS runs when COTROLER >= 0, ALLOWGTS > 0 and no Q,R jet is on (channel 5). A GTS pass sets COTROLER = -1, so the next pass is RCS: while the gimbal has control, GTS and RCS passes alternate. If a jet is still on and INGTS > 0, TIMEGMBL runs, INGTS = 0, then RCS.
- GTS (TRIM:44-256, 519-571), R axis first, then Q. Per axis, with theta = error, omega = rate, alpha = AOS, K = .3 ACCDOT:
  - DEL = sgn(omega + alpha |alpha| / 2K); X = DEL omega + alpha^2 / 2K;
  - NEGUSUM = K theta + alpha (DEL omega + alpha^2 / 3K) + DEL sqrt(K X) X (the root term is skipped when DEL = 0); NEGU = sgn(NEGUSUM); the drive is -NEGU. K = 0 gives NEGU = 0.
  - Old x new NEGU > 0: the drive continues. < 0: the drive stops now and ACDT+C12 is requested. = 0: ACDT+C12 is requested.
  - Each GTS pass sets INGTS = 2 and both gimbal timers to 2 passes.
- ACDT+C12 (TRIM:266-300): drive = -NEGU on both axes, run by PAXFILT at the start of the next pass (PAX:387-406).
- PRETIMCK (PAX:437-447): a timer > 0 counts down; at 0 the drive and NEGU are zeroed and the timer goes to -1 (inactive).
- TIMEGMBL (TRIM:349-440): sets ALLOWGTS = 1. Per axis, if ACCDOT > 0 and AOS != 0: NEGU = sgn(AOS), drive time td = 0.4 |AOS| / ACCDOT; td >= 2 s gives a 25-pass timer and ALLOWGTS = 0 (NOTALLOW); else n = trunc(10 td) passes (0 means no drive). Then ACDT+C12 at once.
- AOSTASK (AOS:255-348), every 2 s, between passes: LEMMASS, ACCDOT = T L,PVT-CG 1JACC / TORKJET1 (TORKJET1 = 550 ft lbf / 0.2 deg/s), K = MP(ACCDOT, .6) (.3 ACCDOT); TIMEGMBL unless INGTS; then 1/ACCONT with FLAT = 0.8 deg when ALLOWGTS and the AOS words (ROT-TOUV of AOSQ, AOSR).
- L,PVT-CG (AOS:419-427): (.0410511917 / (m/65536 - .025233) + .155044) x 8 ft: 1.534 m at 7,327 kg, 1.080 m at 11,000 kg.
- 1/ACCONT's U and V blocks with AOS (BOTHAXES: NOTMUCH, NOAOS, SOMEAOS, BIGAOS, NETNEG, FIXMIN): `uv_words`, branch-free in `uv_words_xp`.

**Modelling choices.**
- AOS is the gimbal's true offset acceleration, T L sin(angle) / I, and the rates are the true body rates (no AOS filter, no trap filter).
- theta, omega and alpha are truncated to AGC words (pi, pi/4, pi/2 scales); the law is then evaluated in floating point.
- No centre-of-mass offset: at zero gimbal the thrust passes through the centre of mass. L,PVT-CG is taken as the truth. (The offset of Apollo 11's Table A-I was added later as variant DGEC; see section 14.)
- The gimbal moves 0.2 deg/s while driven, within +-6 deg, starting at each tick from the drive written in the previous tick. The thrust tilts with it: in body axes the thrust is T (-sin gq, sin gr, ...) at a pivot L below the centre of mass, which gives the torque T L (sin gr, sin gq, 0) about body X (R) and Y (Q).
- AOSTASK runs at tick mod 240 = 6 (50 ms after a pass) at 120 Hz.

**Tests** (test_lm_dap.py sections 7-8):
- L,PVT-CG, TORKJET1, ACCDOTQ (word 2379 = 0.003564 rad/s^3 at hover, 7,327 kg) and KQ.
- The GTS law: signs, K = 0, the switching surface through the last arc of the time-optimal path; `gts_negu_xp` equals `gts_negu` on 20,000 points.
- `uv_words_xp` equals `uv_words` in all 16 words and ACCSW on 9,660 cases; `uv_words` equals `accont()`'s U and V blocks.
- GtsDap (scalar) and dg_tick_xp (numpy) in lockstep closed loop, 9 runs: every logic word equal every tick; jets and gimbal angles within 4.5e-13. Under jax.jit + lax.scan, dg_tick_xp equals numpy in every logic word (6 runs, 22,800 ticks), floats within 2.2e-16.
- Behaviour at 7,327 kg, hover: a 0.5 deg pitch step is nulled by the gimbal alone in about 5 s and held within 0.02 deg; up to 1.2 deg no U,V jet fires; 3 and 10 deg steps use 0.4 and 4.0 jet-seconds, then the gimbal holds; a 2 deg gimbal offset is too big to null in 2 s, so TIMEGMBL gives NOTALLOW.

## 13. The rate and AOS estimator (RateEstimator, GtsDapE, dge_tick_xp; variant DGE)

**Ported** (PAX = P-AXIS_RCS_AUTOPILOT.agc, KAL = KALMAN_FILTER.agc, IDLE = DAPIDLER_PROGRAM.agc). Every pass, before the jet laws and GTS:
- Read CDUX, CDUY, CDUZ (PAX:52-57).
- Jet-seconds of the pass just ended (KAL:37-93, PAX:138-142): a whole pass (.1 s, 1638 counts of 2^-14 s) when the jet register held more than 161 T6 counts, else TJ x 11 (short firings count 7.4 % long); times NO.PJETS, NO.UJETS, NO.VJETS. JETRATE = 1JACC P, JETRATEQ = 1JACCQ (U - V), JETRATER = 1JACCR (U + V).
- CDU rate (PAX:144-246): the CDU differences through M11..M32, times 40 (DV by 1/40, word 410). One CDU count over a pass is 39 rate counts (0.107 deg/s). A difference whose high word exceeds 409 saturates the rate.
- Trap (PAX:162-246): TRAPED -= half of JETRATE (and, on Q, R, of AOSTERM), then TRAPED += CDU rate - OMEGA, saturated.
- Correction (PAX:247-345): when |TRAPED| >= 512 (LMTRAP = 77001 = -510): dw = TRAPED/N, OMEGA += dw; on Q, R also AOS += 5 dw/(N + LMKAOSN) with LMKAOSN = 60; TRAPED = 0, N = LMOMEGAN = 0. Every pass N += 1 and OMEGA += JETRATE (+ AOSTERM on Q, R).
- WORKTIME (PAX:347-377), powered flight: AOS (double precision) += QACCDOT x CALLCODE (26, .1016 s); AOSTERM = AOS x .2 (D200MS), the rate AOS adds in a pass. QACCDOT is the channel 12 drive times ACCDOT.
- STARTDAP (IDLE:96-165): OMEGA, TRAPED, AOS zero; N = 2; the old CDUs are the CDUs at the first pass.
- GTS, TIMEGMBL and 1/ACCONT read AOSQ's and AOSR's high words (the double-precision value truncated). The jet laws and GTS get OMEGAP/Q/R. Without this estimator (DG) they got the true rates and the gimbal's true offset acceleration.

**The IMU.**
- Stable member = the simulator's world axes (x downrange, y crossrange, z up), aligned with the landing site. Gimbal order as the LM's: inner about Q (body y), middle about R (body x), outer about P (body z, the thrust axis). Body <- stable = R3(CDUX) R1(CDUZ) R2(CDUY) in the simulator's axes.
- Angles from the body axes in world coordinates (rows of body <- stable): Z = asin(-bz[1]), Y = atan2(bz[0], bz[2]), X = atan2(bx[1], by[1]); each read as whole counts (floor), 2^15 a turn (0.011 deg).
- The simulator calls R = +body x, so its P, Q, R are left-handed. In its axes the rate matrix is P = dX - sin Z dY, Q = cos X cos Z dY - sin X dZ, R = sin X cos Z dY + cos X dZ: Luminary's (M11 = sin Z, M22 = sin X, M31 = -sin X cos Z) with the three sine terms of the other sign.
- M11..M32 are recomputed from the CDUs at every pass and truncated to words. Where Luminary refreshes them is not in the files read.
- The IMU is ideal apart from the quantization: no drift, no misalignment.

**Modelling choices.**
- Pad loads LMTRAP, LMOMEGAN, LMKAOSN: the values ERASABLE_ASSIGNMENTS lists for the LM alone (ERAS:1684-1689), not Apollo 11's load.
- Words passed between the floating-point simulator and the word logic go in as (k + 0.5 sgn k) LSB, because k LSB / LSB truncates to k - 1 for about one word in six.
- The true offset accelerations and body rates are written into the state each tick for the record only (slots 62-66); the DAP never reads them.

**Tests** (test_lm_dap.py sections 9-10):
- The rate matrix against finite differences (300 attitudes, 1.3e-6); cdu_counts_xp gives whole counts; one CDUY count = 39 rate counts on Q only; trap at 511 / +512 / -512; WORKTIME's AOS step.
- A constant 0.5 deg/s about P, Q or R at 30 deg pitch: OMEGA within 2 counts (0.006 deg/s) after 40 s. The rate error first loads AOS on Q and R, which then unloads (about 20 counts, 0.05 deg/s, remain at 10 s).
- A constant offset acceleration with no feed-forward: AOS reaches 74 % of it at 10 s, 93-94 % at 20 s, 99-101 % at 40 s.
- Two U jets for 1 s: the feed-forward carries OMEGAQ within 2 counts of the truth without a trap correction.
- est_pass_xp equals RateEstimator on 2,400 random passes. GtsDapE (scalar) and dge_tick_xp (numpy) in lockstep closed loop, 9 runs: every word equal every tick, jets and gimbal angles within 4.1e-13; in the last 10 s OMEGAQ and OMEGAR are within 0.10 deg/s of the true rates. Under jax.jit, dge_tick_xp equals numpy in every logic word; floats within 2.2e-16.
- Behaviour at 7,327 kg, hover (predict_dge.py): equivalent bandwidth omega_90 0.66 / 0.55 / 0.44 / 0.37 rad/s at 0.25 / 0.5 / 1 / 2 deg (DG with the truth: 0.75 / 0.60 / 0.47 / 0.38), 0.85-1.07 rad/s from 3 deg on. The estimate lags the truth by up to one pass while jets fire: up to 0.9 deg/s for a moment in steps of 2 deg and more.

## 14. Eagle's centre of gravity off the thrust axis (plant only; variant DGEC)

**Not Luminary: the plant.** `cg_offset_xp`, `cg_torque_xp`, `cg_trim_xp` in lm_dap.py; variant DGEC in sim.py (DGE otherwise). The DAP is unchanged: it meets the offset only as AOS, through its estimator.
- Source: Apollo 11 Mission Report, Table A-I: the centre of gravity at YA, ZA = 0.2, 0.8 in at DOI cutoff (33,401.6 lb) and 0.4, 1.6 in at lunar landing (16,153.2 lb). The engine pivot is on the X axis, so at zero gimbal the thrust misses the centre of gravity by (YA, ZA).
- Between the two rows, per axis a + b / mass (the dry mass's fixed lateral moment over the total mass): YA = 0.0127 + 2,837.7 / m, ZA = 0.0508 + 11,351 / m (in, m in kg). At touchdown (7,327 kg) 1.02 cm along LM Y and 4.06 cm along LM Z.
- Simulator body axes (x = LM Z, y = LM Y, a mirror image of the LM's): ox = ZA, oy = YA. Pivot at (-ox, -oy, -L,PVT-CG), thrust T (-sin gq, sin gr, c), c = sqrt(1 - sin^2 gq - sin^2 gr); torque about the centre of gravity T (L sin gr - oy c, L sin gq + ox c, -(ox sin gr + oy sin gq)).
- Trim (thrust through the centre of gravity): sin gq = -ox c / L, sin gr = oy c / L. Q -1.45 deg, R +0.36 deg at the simulator's start (11,190 kg, L,PVT-CG 1.07 m); -1.52 deg, +0.38 deg at landing (7,327 kg, 1.53 m). The offset grows as the tanks empty, and so does L,PVT-CG: the trim moves only 0.06 deg over the descent.
- The simulator starts the gimbal at the trim: it starts minutes after ignition, when the GTS would have trimmed. Untrimmed at touchdown the offset gives T ox / I_Q = 1.49 deg/s^2 about Q.
- The trim angles are written into the state for the record only (slots 70, 71) and into the trace (trim_q_deg, trim_r_deg); the DAP never reads them.

**Tests** (test_lm_dap.py section 11):
- Table A-I's two rows reproduced; the torque equals (pivot - centre of gravity) x thrust on 2,000 random cases (6e-17 of T L); zero torque at the trim from 6,900 to 15,300 kg.
- Rigid body with GtsDapE, Eagle at touchdown, holding pitch 0. Started at the trim: nothing moves (no jet, the gimbal stays on the trim). Started at 0: the jets fire 3.5 s, and after about 30 s the gimbal is on the trim and the attitude within 0.2 deg; then the gimbal hunts about the trim by whole drives (0.02-0.08 deg, 0.001 deg on average) and the attitude stays within 0.08 deg. (predict_dgec.py's pitch-and-roll plant, same start: the pitch error reaches 2.9 deg.)

**Flown** (DGEC_zh.md; 96 runs, forecast before flying in dgec_prediction.json):
- The DAP hardly notices the offset. From 440 s the gimbal sits on the trim (each run's mean offset within 0.01 deg, the largest 0.12 deg, medians); rate and AOS estimate errors, trap corrections (Q+R 36 from 380 s) and RCS use (26.4 kg) are as in DGE; no 33 s swing (on v_x less its late median: 5.2 s, ratio 0.89, as DGE's 5.2 s, 0.88).
- The example guidance drifts: it points the body axis, the trimmed thrust leans 1.5 deg off it, and its velocity loop is proportional only. In the hover the body leans back 1.57 deg (the thrust vertical within 0.05 deg) and the velocity settles where 0.25 v = g tan(trim): 0.176 m/s downrange, 0.045 m/s crossrange (0.172, 0.043 in closed form). Touchdown horizontal speed 0.18 m/s (DGE 0.008); all 96 soft.
- Against DGE run by run the landing point moves 100 m downrange (33-185 m) and 24 m crossrange (17-30 m), 41 m of it in the first 90 s. For the first minute the thrust is about 42 kN at about 82 deg pitch, so the trimmed thrust mostly lifts the vehicle (128 m higher at 60 s, 219 m at 90 s, medians); the guidance takes the height back by 180 s.

**Flown with the guidance aiming the thrust** (DGECT_zh.md; 96 runs, forecast before flying in dgect_prediction.json; the example guidance patched in the WSL working copy only, patch_controller_aim.py and patch_main_aim.py). The guidance low-passes the DAP's gimbal angles (20 s) and commands the attitude that puts the thrust, not the body z axis, along its acceleration.
- The drift is gone: 0.0002 m/s downrange from 440 s (median; DGEC 0.176), touchdown horizontal speed 0.0067 m/s (DGE 0.0074). The body still leans back 1.56 deg in the hover, with no velocity error holding it there.
- The landing point is back on DGE's: run by run -0.4 m downrange (IQR -3.2 to +1.9 m) and +0.7 m crossrange (medians); DGEC was +100 m and +24 m. The DAP side is unchanged: no 33 s swing, RCS 27.4 kg (DGE 27.6 kg).
