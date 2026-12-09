"""Bridge test of the patched controller (arm DGECT) against upstream's, over UDP, as main.py drives it.

1. Aim off (no APOLLO_GUIDANCE_AIM): replies are 48 bytes and bit-identical to upstream's, with a 20- or 22-f64 packet.
2. Aim on with a 22-f64 packet: 64-byte replies; throttle and rate command bit-identical to upstream's; the filtered
   angles follow lp += min(dt/tau, 1) (g - lp) from the first packet's angles; and the thrust, T (-sin q, sin r, c)
   in body axes rotated by the commanded quaternion, points where upstream's body z axis points.
3. Aim on with a 20-f64 packet: upstream's reply (48 bytes, identical).
"""
import math
import os
import random
import socket
import struct
import subprocess
import sys
import time

T = sys.argv[1]
UP = f"{T}/up/target/release/apollo-lander-controller"
AIM = f"{T}/aim/target/release/apollo-lander-controller"
TAU = 20.0


def rotate(q, v):
    x, y, z, w = q
    t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])]
    return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]),
            v[2] + w * t[2] + (x * t[1] - y * t[0])]


class Ctl:
    def __init__(self, binary, sp, cp, aim):
        env = dict(os.environ, ELODIN_MC_PORT_STATE=str(sp), ELODIN_MC_PORT_COMMAND=str(cp))
        env.pop("APOLLO_GUIDANCE_AIM", None)
        if aim:
            env["APOLLO_GUIDANCE_AIM"] = "1"
            env["APOLLO_GUIDANCE_AIM_TAU_S"] = str(TAU)
        self.sp = sp
        self.rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx.bind(("127.0.0.1", cp))
        self.rx.settimeout(2.0)
        self.tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.proc = subprocess.Popen([binary], env=env)

    def ask(self, payload):
        self.tx.sendto(payload, ("127.0.0.1", self.sp))
        raw, _ = self.rx.recvfrom(128)
        return raw

    def stop(self):
        self.proc.kill()
        self.proc.wait()


up = Ctl(UP, 19113, 19112, False)
off = Ctl(AIM, 19153, 19152, False)
on = Ctl(AIM, 19193, 19192, True)
on20 = Ctl(AIM, 19233, 19232, True)
time.sleep(0.5)
rng = random.Random(7)
n = 0
worst_dir = 0.0
worst_lp = 0.0
mismatch = 0
lp = None
t_prev = None
gq_c, gr_c = math.radians(-1.517), math.radians(0.379)
try:
    for k in range(4000):
        t = 0.125 * k
        h = 9000.0 * (1 - k / 4000) + 20.0
        vx = 1500.0 * (1 - k / 4000) ** 2 + rng.uniform(-3, 3)
        vals = [t, h, rng.uniform(-40, -0.5), vx, rng.uniform(-3, 3), rng.uniform(-40, -0.5), 15000 - 2 * k,
                h + rng.uniform(-200, 200), rng.uniform(-40, -0.5), 1.62, 45040.0, 1.0, 0.1, 0.5, 1.0,
                -400000 * (1 - k / 4000) + rng.uniform(-500, 500), rng.uniform(-300, 300),
                -400000 * (1 - k / 4000), 1500.0 * (1 - k / 4000) ** 2, rng.uniform(0, 3)]
        gq = gq_c + math.radians(rng.uniform(-0.1, 0.1)) + math.radians(4.0) * math.sin(k / 300)
        gr = gr_c + math.radians(rng.uniform(-0.1, 0.1)) - math.radians(3.0) * math.sin(k / 500)
        p20 = struct.pack("<20d", *vals)
        p22 = p20 + struct.pack("<2d", gq, gr)
        r_up = up.ask(p20)
        r_off20 = off.ask(p20)
        r_off22 = off.ask(p22) if k % 2 else off.ask(p20)  # alternate; the throttle latch sees the same sequence
        r_on = on.ask(p22)
        r_on20 = on20.ask(p20)
        assert len(r_up) == 48 and len(r_off20) == 48 and len(r_off22) == 48 and len(r_on20) == 48, (k, len(r_on20))
        assert len(r_on) == 64, len(r_on)
        if not (r_up == r_off20 == r_off22 == r_on20):
            mismatch += 1
        u = struct.unpack("<6d", r_up)
        a = struct.unpack("<8d", r_on)
        if a[0] != u[0] or a[5] != u[5]:
            mismatch += 1
        # the filter
        if lp is None:
            lp = [gq, gr]
        else:
            dt = t - t_prev
            al = min(dt / TAU, 1.0)
            lp = [lp[0] + al * (gq - lp[0]), lp[1] + al * (gr - lp[1])]
        t_prev = t
        worst_lp = max(worst_lp, abs(a[6] - lp[0]), abs(a[7] - lp[1]))
        # the thrust direction
        sq, sr = math.sin(a[6]), math.sin(a[7])
        thr = rotate(a[1:5], [-sq, sr, math.sqrt(max(1 - sq * sq - sr * sr, 0.0))])
        bz = rotate(u[1:5], [0.0, 0.0, 1.0])
        worst_dir = max(worst_dir, math.dist(thr, bz))
        n += 1
finally:
    for c in (up, off, on, on20):
        c.stop()
print(f"bridge test: {n} exchanges; replies differing from upstream (aim off, or aim on without gimbal, or throttle and"
      f" rate with aim on): {mismatch}")
print(f"aim on: worst |filtered angle - expected| {worst_lp:.2e} rad; worst |thrust direction - upstream body z| "
      f"{worst_dir:.2e}")
print("bridge test", "ok" if mismatch == 0 and worst_lp < 1e-12 and worst_dir < 1e-9 else "FAILED")
