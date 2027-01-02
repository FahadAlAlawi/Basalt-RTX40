"""--community is refused in Basalt-RTX40. An ordinary report can print a label."""
import json
import subprocess
import sys


def main(bench, engine):
    for extra in (["--submitter", "test", "--power-label", "75.5"], ["--power-label", "75.5"]):
        r = subprocess.run([bench, "--community", "--model", "m.basalt", *extra, "--print-command"],
                           capture_output=True, text=True)
        assert r.returncode == 2 and "--community" in r.stderr and "Basalt-RTX40" in r.stderr, (extra, r)
    out = subprocess.check_output([bench, "--engine", engine, "-t", "prose", "-o", "json", "--no-windows",
                                   "--power-label", "test", "--", "continuous"])
    assert json.loads(out)["power_limit"] == "test"


if __name__ == "__main__":
    main(*sys.argv[1:])
