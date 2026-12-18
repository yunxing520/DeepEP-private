"""Exercise the production idle loop without an NPU or wall-clock delays."""
from pathlib import Path
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[2] / 'scripts/run_gpt_acceptance.sh'


class DeviceIdleTests(unittest.TestCase):
    def run_wait(self, limit, interrupted):
        source = SCRIPT.read_text()
        loop = source[source.index('start=$SECONDS\n'):source.index('# The SHMEM parser')]
        with tempfile.TemporaryDirectory() as folder:
            script = '''set -euo pipefail
SECONDS=0
logdir=$1
PHASE1_IDLE_WAIT=$2
interrupted=$3
sleep() { SECONDS=$((SECONDS+$1)); }
npu-smi() {
  for ((i=0;i<16;i++)); do printf 'Ascend950PR | OK\\n'; done
  if [[ "$interrupted" == 1 ]] && (( SECONDS < 5 || (SECONDS >= 40 && SECONDS < 45) )); then
    printf 'External workload is running\\n'
  else
    for ((i=0;i<16;i++)); do printf 'No running processes found in NPU %s\\n' "$i"; done
  fi
}
''' + loop + '\nprintf "IDLE_CONFIRMED_AT=%s\\n" "$SECONDS"\n'
            return subprocess.run(['bash', '-c', script, 'idle-test', folder, str(limit), str(int(interrupted))],
                                  capture_output=True, text=True, timeout=5)

    def test_transient_idle_does_not_start_suite(self):
        result = self.run_wait(120, True)
        self.assertEqual(result.returncode, 0, result.stderr)
        confirmed = int(result.stdout.rsplit('IDLE_CONFIRMED_AT=', 1)[1].strip())
        self.assertGreaterEqual(confirmed, 105)

    def test_wait_deadline_expires_before_idle_is_stable(self):
        result = self.run_wait(50, False)
        self.assertEqual(result.returncode, 75, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
