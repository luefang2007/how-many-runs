"""The controller's rotate() (Hamilton, [x, y, z, w], active) against Elodin's Quaternion @ vector, as sim.py applies
the thrust (pos.angular() @ f_body); and quat_from_body_z's attitude carrying body z onto the requested direction."""
import math

import elodin as el
import jax.numpy as jnp
import numpy as np


def rotate(q, v):
    x, y, z, w = q
    t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])]
    return np.array([v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]),
                     v[2] + w * t[2] + (x * t[1] - y * t[0])])


def quat_from_body_z(d):
    d = np.asarray(d, float) / np.linalg.norm(d)
    q = np.array([-d[1], d[0], 0.0, 1.0 + d[2]])
    return q / np.linalg.norm(q)


rng = np.random.default_rng(11)
worst = 0.0
for _ in range(300):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    v = rng.normal(size=3)
    e = np.asarray(el.Quaternion(jnp.array(q)) @ jnp.array(v))
    worst = max(worst, float(np.abs(e - rotate(q, v)).max()))
worst_z = 0.0
for _ in range(300):
    tilt, az = math.radians(rng.uniform(0, 84)), rng.uniform(0, 2 * math.pi)
    d = np.array([math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), math.cos(tilt)])
    q = quat_from_body_z(d)
    e = np.asarray(el.Quaternion(jnp.array(q)) @ jnp.array([0.0, 0.0, 1.0]))
    worst_z = max(worst_z, float(np.abs(e - d).max()))
print(f"Elodin Quaternion @ v vs rotate(): worst {worst:.2e}; quat_from_body_z carries body z to d: worst {worst_z:.2e}")
print("quaternion convention", "ok" if worst < 1e-12 and worst_z < 1e-12 else "FAILED")
