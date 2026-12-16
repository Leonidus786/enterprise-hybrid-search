"""Reproducible offline contract/core/client regression; run with installed frontend dependencies."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

FRONT = Path(__file__).resolve().parents[1]

def run(args, marker=None):
    result = subprocess.run([str(x) for x in args], cwd=FRONT, check=True, timeout=120,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    text = result.stdout.decode("utf-8", errors="replace")
    print(text, end="", flush=True)
    if marker and text.splitlines().count(marker) != 1:
        raise RuntimeError("Missing or repeated acceptance marker: " + marker)

def main():
    node = shutil.which("node")
    tsc = FRONT / "node_modules/typescript/bin/tsc"
    if not node or not tsc.is_file():
        raise RuntimeError("Install locked frontend dependencies first (npm ci)")
    if any(k.startswith("NEXT_PUBLIC_") and k.endswith(("KEY", "TOKEN", "SECRET")) for k in os.environ):
        raise RuntimeError("Unexpected public credential environment variable")
    run([sys.executable, FRONT / "scripts/generate-api-contract.py", FRONT / "contracts/openapi.v1.json", "--check"], "Generated 16 5 43")
    run([node, tsc, "--version"])
    files = [FRONT / "src/lib/api" / name for name in ("contract.generated.ts", "validation.ts", "client.ts", "server/transport-core.ts", "server/bff-core.ts")]
    with tempfile.TemporaryDirectory(prefix="ehs-frontend-tests-") as tmp:
        out = Path(tmp)
        run([node, tsc, "--strict", "--skipLibCheck", "--noEmitOnError", "--target", "ES2020", "--module", "commonjs", "--outDir", out, *files])
        (out / "package.json").write_text('{"type":"commonjs"}', encoding="utf-8")
        for filename, marker in (
            ("api-contract.test.mjs", "PHASE6B_CONTRACT_TESTS_PASS 91"),
            ("api-transport.test.mjs", "PHASE6B_TRANSPORT_TESTS_PASS 49"),
            ("api-bff.test.mjs", "PHASE6B_BFF_CORE_TESTS_PASS 38"),
            ("api-client.test.mjs", "PHASE6B_CLIENT_TESTS_PASS 26"),
        ):
            run([node, FRONT / "tests" / filename, out], marker)
    print("PHASE6B_REPRODUCIBLE_CORE_PASS 204", flush=True)

if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.stdout:
            print(exc.stdout.decode("utf-8", errors="replace"), file=sys.stderr)
        print("FRONTEND_CORE_FAIL:", exc, file=sys.stderr)
        sys.exit(1)
