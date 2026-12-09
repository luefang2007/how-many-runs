#!/usr/bin/env bash
# Build upstream's and the patched controller in /tmp (not the working copy), run the aim selftest, the bridge test
# and the quaternion check, and apply both main.py patches to a copy. Output: aim_test_out.txt.
set -uo pipefail
source ~/elodin-venv/bin/activate; source ~/.cargo/env; export PATH=~/.local/bin:$PATH
SRC=${SRC:-$(cd "$(dirname "$0")/../.." && pwd)}  # this repository (the flights ran it from a Windows checkout)
E=$SRC/experiments/eagle_inertia
T=/tmp/aimtest
rm -rf $T; mkdir -p $T/up $T/aim
rsync -a --exclude target $SRC/apollo/controller/ $T/up/
rsync -a --exclude target $SRC/apollo/controller/ $T/aim/
python $E/patch_controller_aim.py $T/aim/src/main.rs || exit 1
python $E/patch_controller_aim.py $T/aim/src/main.rs; echo "second apply exit $?"
(cd $T/up && cargo build --release 2>&1 | tail -2)
(cd $T/aim && cargo build --release 2>&1 | grep -E "^(warning|error)|-->|Finished" | head -30)
$T/aim/target/release/apollo-lander-controller --selftest; echo "selftest exit $?"
cp $SRC/apollo/main.py $T/main.py
python $E/patch_main_dge.py $T/main.py && python $E/patch_main_aim.py $T/main.py && python -m py_compile $T/main.py \
  && echo "main.py patched and compiles"
python $E/patch_main_aim.py $T/main.py; echo "second apply exit $?"
grep -n "_GUIDANCE_AIM\|last_aim\|gimbal_q\"\|recvfrom\|_aim_vals" $T/main.py
python $E/aim_bridge_test.py $T
python $E/aim_quat_check.py 2>&1 | grep -v -i "warn"
