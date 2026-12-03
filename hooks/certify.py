"""post_campaign hook: write the campaign certificate and enforce the gate.

Add to a campaign file:

    [hooks]
    post_run = "hooks/score.py"
    post_campaign = "hooks/certify.py"

and name the claim with the MCCERT_CLAIM environment variable (default
campaigns/gate/claim.toml). The certificate is written to <out>/post_campaign/. If the
claim file sets a gate, the hook fails, and with it the `elodin monte-carlo run`
command, unless the gate claim is certified: a refuted claim, insufficient evidence
and a record that does not match its plan all stop the pipeline.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mccert import campaign, certificate  # noqa: E402


def post_campaign(ctx):
    out_dir = Path(ctx.out_dir)
    claim_path = Path(os.environ.get("MCCERT_CLAIM", ROOT / "campaigns" / "gate" / "claim.toml"))
    claim = certificate.load_claim(claim_path)
    cert = certificate.build(campaign.load(out_dir), claim)
    json_path, _ = certificate.write(cert, out_dir / "post_campaign")
    print(certificate.render(cert))

    gate = cert["gate"]
    if gate and gate["verdict"] != certificate.CERTIFIED:
        raise SystemExit(
            f"gate not met: P(pass) >= {gate['claim']} is {gate['verdict']} "
            f"(see {json_path})"
        )
    return {
        "certificate": str(json_path),
        "gate": gate["verdict"] if gate else None,
        "lower_bound": (cert["anytime_valid_reading"] or {}).get("lower_bound"),
    }
