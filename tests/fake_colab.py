"""A stand-in for the `colab` program (google-colab-cli), for tests: same commands, same printed formats.

State lives in the folder named by FAKE_COLAB: `token` (logged in), `balance` (a number), `sessions.json`,
`content/` (the remote /content). `exec` really runs the uploaded script, with /content mapped into that
folder, so a trial trained "on Colab" is a real training with real tracking. FAKE_COLAB_FAIL=<command>
makes that command fail.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ST = Path(os.environ["FAKE_COLAB"])
URL = (
    "https://accounts.google.com/o/oauth2/auth?client_id=fake&code_challenge=abc&token_usage=remote"
)


def sessions():
    f = ST / "sessions.json"
    return json.loads(f.read_text()) if f.exists() else []


def save(rows):
    (ST / "sessions.json").write_text(json.dumps(rows))


def local(remote):
    return ST / "content" / remote.removeprefix("/content/")


def login():
    if (ST / "token").exists():
        return
    print("\nTo authorize colab-cli, visit this URL in any browser:\n", file=sys.stderr)
    print("  " + URL + "\n", file=sys.stderr)
    print(
        "After approving, Google will display an authorization code.", file=sys.stderr, flush=True
    )
    sys.stdout.write("Enter the authorization code: ")
    sys.stdout.flush()
    try:
        code = input().strip()
    except EOFError:
        sys.exit(1)
    if code != "good-code":
        print("invalid_grant: bad code", file=sys.stderr)
        sys.exit(1)
    (ST / "token").write_text("t")


def main(argv):
    cmd = argv[0]
    if os.environ.get("FAKE_COLAB_FAIL") == cmd:
        print(f"[colab] {cmd} failed (fake)")
        sys.exit(1)
    if cmd == "version":
        print("Version: 0.8.1")
        return
    if cmd == "logout":
        (ST / "token").unlink(missing_ok=True)
        print("Logged out.")
        return
    login()
    rows = sessions()
    if cmd == "usage":
        bal = float((ST / "balance").read_text()) if (ST / "balance").exists() else 50.0
        if os.environ.get("FAKE_COLAB_ODD"):
            print("compute units: plenty")
            return
        print(
            f"Current balance: {bal:.2f} compute units\nUsage rate: {1.76 * len(rows):.2f}/hr\nActive assignments: {len(rows)}"
        )
    elif cmd == "sessions":
        if os.environ.get("FAKE_COLAB_ODD"):
            print("something new: 1 session")
        if not rows and not os.environ.get("FAKE_COLAB_ODD"):
            print("[colab] No active sessions found on server.")
        for r in rows:
            print(
                f"[{r['name']}] ep-{r['name']} | Hardware: {r['gpu']} | Shape: Standard | Variant: GPU | Status: IDLE"
            )
    elif cmd == "new":
        name = argv[argv.index("-s") + 1]
        gpu = argv[argv.index("--gpu") + 1] if "--gpu" in argv else "NONE"
        if not rows:  # a new machine is empty (real Colab gives a fresh VM each time)
            shutil.rmtree(ST / "content", ignore_errors=True)
        save([*rows, {"name": name, "gpu": gpu}])
        print(f"[colab] Creating session '{name}'...\n[colab] Session '{name}' ready.")
    elif cmd == "stop":
        name = argv[argv.index("-s") + 1]
        if name not in {r["name"] for r in rows}:
            print(f"[colab] No session named '{name}'.")
            sys.exit(1)
        save([r for r in rows if r["name"] != name])
        print(f"[colab] Stopped '{name}'.")
    elif cmd == "upload":
        src, dst = argv[-2], argv[-1]
        local(dst).parent.mkdir(parents=True, exist_ok=True)
        local(dst).write_bytes(Path(src).read_bytes())
        print(f"[colab] Uploaded '{src}' to '{dst}'")
    elif cmd == "download":
        src, dst = local(argv[-2]), argv[-1]
        if not src.exists():
            print(f"[colab] Download failed: {argv[-2]} not found")
            sys.exit(1)
        Path(dst).write_bytes(src.read_bytes())
    elif cmd == "exec":
        script = (
            Path(argv[argv.index("-f") + 1]).read_text().replace("/content", str(ST / "content"))
        )
        p = subprocess.run([sys.executable, "-c", script], check=False)
        sys.exit(p.returncode)
    else:
        print(f"unknown command {cmd}")
        sys.exit(2)


if __name__ == "__main__":
    main(sys.argv[1:])
