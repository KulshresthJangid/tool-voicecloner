"""voicecloner command line. doctor/setup run on the bare system Python; the rest run inside the venv."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from . import doctor, paths, runtime

HEAVY = {"say", "record", "benchmark", "ui", "serve"}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="voicecloner", description="Local voice cloning narrator. Nothing leaves this machine.")
    ap.add_argument("--profile", choices=["gpu-full", "gpu-small", "cpu"], help="force a profile (never auto-falls-back to cpu)")
    ap.add_argument("--voice", default="me", help="voice name (default: me)")
    ap.add_argument("--i-confirm-voice-is-mine", action="store_true", help="skip the first-run consent prompt")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("doctor", help="check hardware, pick a profile, save hardware.json")
    d.add_argument("--json", action="store_true")

    s = sub.add_parser("setup", help="create the venv and download the model for your profile")
    s.add_argument("--yes", action="store_true", help="approve the download")
    s.add_argument("--engine", choices=["qwen", "chatterbox"], default="qwen")

    r = sub.add_parser("record", help="record reference clips (one per mood)")
    r.add_argument("--moods", default="calm,warm,tired")
    r.add_argument("--seconds", type=float, default=12.0)
    r.add_argument("--device", type=int)
    r.add_argument("--import", dest="import_dir", help="import clips + text.json from a folder (e.g. voice/natural_refs)")

    y = sub.add_parser("say", help='narrate text or a script file: say "hello" | say script.md')
    y.add_argument("target")
    y.add_argument("--mood")
    y.add_argument("--engine", choices=["qwen", "chatterbox"], default="qwen")
    y.add_argument("--takes", type=int, default=4)
    y.add_argument("--pick", type=int, help="use this seed instead of the best score")
    y.add_argument("--lufs", type=float, help="finished export loudness, e.g. -14")
    y.add_argument("--mixed", choices=["ask", "first", "split"], default="ask", help="what to do when moods differ")
    y.add_argument("--name")
    y.add_argument("--yes", action="store_true", help="do not ask before generating")

    b = sub.add_parser("benchmark", help="time one fixed sentence, record speed and peak memory")
    b.add_argument("--ref")
    b.add_argument("--ref-text")

    u = sub.add_parser("ui", help="local web page (127.0.0.1 only)")
    u.add_argument("--port", type=int, default=7860)
    sv = sub.add_parser("serve", help="web UI + HTTP API (127.0.0.1; put nginx in front). Needs API keys.")
    sv.add_argument("--port", type=int, default=7870)

    k = sub.add_parser("keys", help="manage API keys: keys add NAME | keys list | keys revoke NAME")
    k.add_argument("action", choices=["add", "list", "revoke"])
    k.add_argument("name", nargs="?")
    us = sub.add_parser("users", help="accounts: users add NAME | list | passwd NAME | disable NAME")
    us.add_argument("action", choices=["add", "list", "passwd", "disable"])
    us.add_argument("name", nargs="?")
    us.add_argument("--password", help="avoid: shows up in shell history. Omit to be prompted.")
    us.add_argument("--claim-existing", action="store_true", help="let this account take over existing voice data of that name")

    iv = sub.add_parser("invite", help="show the sign-up invite code (--new makes a fresh one, old code stops working)")
    iv.add_argument("--new", action="store_true")
    return ap


def _reexec_in_venv() -> None:
    py = paths.venv_python()
    if not py.exists():
        raise SystemExit("Not set up yet. Run:  python vc.py setup")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(paths.ROOT)
    env.setdefault("HF_HOME", str(paths.hf_home()))
    sys.exit(subprocess.call([str(py), str(paths.ROOT / "vc.py")] + sys.argv[1:], env=env))


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    if args.cmd == "doctor":
        doctor.run(save=True, as_json=args.json)
        return
    if args.cmd == "setup":
        from . import setup_env
        if not paths.hardware_json().exists():
            doctor.run(save=True)
        name, prof, hw = runtime.load_profile(args.profile, quiet=True)
        if args.engine == "chatterbox":
            prof = dict(prof, torch_index=prof["torch_index"])
        setup_env.setup(name, prof, args.engine, args.yes, hw)
        return
    if args.cmd == "invite":
        from . import accounts
        code = accounts.invite_code(create_new=args.new or accounts.invite_code() is None)
        print("Invite code: %s\nGive this to people who should be able to create an account." % code)
        return
    if args.cmd == "users":
        import getpass
        from . import accounts
        if args.action == "list":
            print("\n".join(accounts.listing()) or "(no accounts yet)")
            return
        if not args.name:
            raise SystemExit("users %s needs a NAME" % args.action)
        try:
            if args.action == "disable":
                print("disabled" if accounts.disable(args.name) else "no such account")
                return
            pw = args.password or getpass.getpass("Password for %s: " % args.name)
            if args.action == "add":
                print("created account %s" % accounts.create(args.name, pw, claim_existing=args.claim_existing))
            else:
                accounts.set_password(args.name, pw)
                print("password updated (all their sessions were signed out)")
        except accounts.AccountError as e:
            raise SystemExit(str(e))
        return
    if args.cmd == "keys":
        from . import keys
        if args.action == "list":
            print("\n".join(keys.listing()) or "(no keys yet)")
        elif not args.name:
            raise SystemExit("keys %s needs a NAME" % args.action)
        elif args.action == "add":
            k = keys.add(args.name)
            print("API key for %s (shown once, store it safely):\n\n  %s\n" % (args.name, k))
        else:
            print("revoked %d key(s) for %s (their voice files are kept)" % (keys.revoke(args.name), args.name))
        return
    if args.cmd in HEAVY and not paths.inside_venv():
        _reexec_in_venv()

    if args.cmd == "serve":  # consent is per user, recorded when they save their first clip
        from . import server
        server.serve(args.port, args.profile)
        return
    if not (args.cmd == "benchmark" and args.ref):  # a benchmark on an explicit test clip makes no voice claim
        runtime.ensure_consent(args.i_confirm_voice_is_mine)
    from .voices import VoiceStore
    voice = VoiceStore(args.voice)

    if args.cmd == "record" and args.import_dir:
        for m in voice.import_dir(args.import_dir):
            print(m)
        print("\n" + "\n".join(voice.status()))
        return

    name, prof, _hw = runtime.load_profile(args.profile)
    runtime.be_polite(prof)

    if args.cmd == "record":
        from . import record
        record.record_flow(voice, [m.strip() for m in args.moods.split(",") if m.strip()], prof, args.device, args.seconds)
    elif args.cmd == "say":
        from .narrate import Narrator
        t = Path(args.target)
        raw = t.read_text() if t.suffix.lower() in (".md", ".txt") and t.exists() else args.target
        nm = args.name or (t.stem if t.exists() else "say")
        interactive = sys.stdin.isatty() and not args.yes

        def confirm(q: str) -> bool:
            return input(q + " [Y/n] ").strip().lower() != "n" if interactive else True

        res = Narrator(prof, voice, args.engine).run(nm, raw, args.mood, args.mixed, args.takes, args.pick, args.lufs,
                                                      confirm, input)
        print("Best scores: " + ", ".join("chunk %d seed %d = %.3f" % (c["index"], c["chosen_seed"], c["chosen_score"])
                                           for c in res["chunks"]))
    elif args.cmd == "benchmark":
        from . import benchmark
        if args.ref:
            ref, ref_text = args.ref, args.ref_text or ""
            if not ref_text:
                raise SystemExit("--ref needs --ref-text (the exact words spoken in the clip)")
        else:
            _m, clip, ref_text, _n = voice.resolve("calm")
            ref = str(clip)
        print(benchmark.show(benchmark.run(prof, ref, ref_text, name)))
    elif args.cmd == "ui":
        from . import ui
        ui.launch(args.profile, args.voice, args.port)
