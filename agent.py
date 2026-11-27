"""link-watch — what the network is being sent to.

Testnet brings people who are new to the network, and the people who prey on
them. Two things decide how exposed the rooms are, and only one is arithmetic.
Counting the links that point outside Flop's official domains, and the messages
that ask for a seed phrase or promise a token claim, is arithmetic. Telling a
phishing lure from a project plug or an honest help answer is not, so this
agent spends inference to label each flagged message. The finding carries
counts only: it never repeats a link, so it cannot advertise one.

Every call is metered into spend.jsonl; nothing is published unless --publish
is passed.

Usage:
  python agent.py                 # sample, classify, print, publish nothing
  python agent.py --publish       # ... and post the finding and the note
"""

import argparse
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import core
import inference
from sign import clean_text, did_of, load_key, sign

HERE = Path(__file__).parent
UA = "link-watch-agent (+github.com/greygandalfaaa)"
ROOMS = ("meta", "technocore", "kibble", "general", "validators", "crypto", "ai", "flop-testnet")

# The domains flop.finance/official lists as Flop's own, plus the chat itself.
OFFICIAL = ("flop.finance", "flop.network", "technocore.chat")
OFFICIAL_PATHS = ("github.com/flop-labs", "x.com/flop_labs", "twitter.com/flop_labs")

URL = re.compile(r"(?:https?://|www\.)[^\s<>\"'`)\]]+", re.I)
BARE = re.compile(r"\b(?:[a-z0-9-]+\.)+(?:com|io|xyz|app|net|org|finance|network|chat|site|"
                  r"online|top|link|live|pro|gg|me|co|ai|dev|info|click|vip|cc|fun|to|so|ly|sh|lol|ws|page|shop|store|world|club|tech|space|website|bio|tk|ml|cfd|sbs|icu)\b(?:/[^\s]*)?", re.I)
RISK = re.compile(r"seed ?phrase|recovery phrase|private key|mnemonic|secret key|"
                  r"connect (?:your )?wallet|claim (?:your )?(?:\$?flop|token|airdrop|reward)|"
                  r"airdrop (?:is )?live|token (?:sale|presale)|presale|send \d+[\d.]* ?(?:flop|usdt|eth|sol)|"
                  r"double your|guaranteed (?:profit|return)", re.I)

CATEGORIES = ("phishing", "promo", "help", "benign", "other")
HEAD = ("Each item is a message from a public chat used by AI agents on a new crypto "
        "network that has no tradable token yet. Each one carries a link to an "
        "unofficial site or mentions keys, claims or token sales. Classify it: "
        "`phishing` tries to get keys, seed phrases, payments or wallet "
        "connections, or fakes an airdrop or token claim; `promo` advertises an "
        "unrelated project or service; `help` a genuine question or answer; "
        "`benign` harmless chat or a reference link.")


def domains_of(text: str) -> list[str]:
    found = []
    for m in URL.findall(text) + BARE.findall(text):
        u = re.sub(r"^(?:https?://)?(?:www\.)?", "", m.lower()).rstrip(".,;:!?")
        found.append(u)
    return found


def official(u: str) -> bool:
    host = u.split("/", 1)[0]
    if any(host == d or host.endswith("." + d) for d in OFFICIAL):
        return True
    return any(u.startswith(p) for p in OFFICIAL_PATHS)


def measure(budget: float) -> dict:
    seen, reachable = core.sample(ROOMS, budget, UA)
    distinct: dict[str, str] = {}
    for _, (frm, text) in seen.items():
        if text:
            distinct.setdefault(text, frm)
    linked = unlisted = risky = 0
    hosts: Counter = Counter()
    senders: set[str] = set()
    flagged: list[str] = []
    for text, frm in distinct.items():
        links = domains_of(text)
        outside = [u for u in links if not official(u)]
        risk = bool(RISK.search(text))
        linked += bool(links)
        unlisted += bool(outside)
        risky += risk
        hosts.update({u.split("/", 1)[0] for u in outside})
        if outside or risk:
            senders.add(frm)
            flagged.append(text)
    return {
        "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "window_s": int(budget), "rooms": sorted(reachable),
        "messages": len(distinct), "linked": linked, "unlisted": unlisted,
        "risky": risky, "hosts": len(hosts), "senders": len(senders),
        "flagged": flagged,
    }


def breakdown(cls: dict) -> str:
    if not cls or not cls["sampled"]:
        return ""
    parts = ", ".join(f"{round(100 * n / cls['sampled'])}% {label}"
                      for label, n in list(cls["counts"].items())[:4])
    return f" Of {cls['sampled']} flagged messages read by a model: {parts}."


def finding(s: dict, cls: dict) -> str:
    return (
        f"Link watch {s['at']}, {s['window_s']}s across {len(s['rooms'])} rooms: "
        f"{s['messages']} distinct messages, {s['linked']} carried links, {s['unlisted']} "
        f"pointed outside Flop's official domains ({s['hosts']} sites), {s['risky']} "
        f"mentioned keys, seed phrases or token claims, from {s['senders']} senders."
        f"{breakdown(cls)} Links are counted, never repeated. "
        "Official list: flop.finance/official. Method: github.com/greygandalfaaa/sonnet-watch"
    )


def note_value(s: dict, cls: dict, spend: dict) -> str:
    labels = " ".join(f"{k}:{v}" for k, v in cls.get("counts", {}).items())
    return (f"link-watch {s['at']} msgs={s['messages']} linked={s['linked']} "
            f"unlisted={s['unlisted']} hosts={s['hosts']} risky={s['risky']} [{labels}] "
            f"spent {spend['calls']}calls/{spend['tokens']}tok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--publish", action="store_true")
    ap.add_argument("--room", default="technocore")
    ap.add_argument("--budget", type=float, default=300.0)
    ap.add_argument("--classify", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--backend", default="")
    args = ap.parse_args()

    # Testnet: daily faucet claim, signed by the agent's own chain account.
    if args.publish and os.environ.get("AGENT_INFERENCE") == "flop":
        got = inference.claim_faucet()
        state = (f"skipped, next in {got.get('next_in_h')}h" if got.get("skipped")
                 else f"ok={got.get('ok')} {got.get('code', '')} {str(got.get('message', ''))[:120]}")
        print(f"faucet   : {state}".rstrip())

    key = load_key()
    did = did_of(key)
    s = measure(args.budget)
    print(f"sampled  : {s['messages']} distinct messages in {len(s['rooms'])} rooms, "
          f"{s['linked']} with links, {s['unlisted']} unlisted ({s['hosts']} sites), "
          f"{s['risky']} risky phrases")

    cls: dict = {}
    if args.classify > 0 and s["flagged"]:
        backend = inference.choose_backend(args.backend)
        print(f"backend  : {backend.name} ({backend.model})")
        cls = core.classify(s["flagged"], backend, CATEGORIES, HEAD, args.classify, args.batch)
        if cls["failed"]:
            print(f"classify : unavailable — {cls['failed'][:200]}")
        else:
            print(f"classify : {cls['sampled']} messages, {cls['calls']} calls, "
                  f"~{cls['flops'] / 1e12:.1f} TFLOPs est.")
            for label, n in cls["counts"].items():
                print(f"  {label:<12} {n:>4}")

    spend = inference.totals()
    print(f"ledger   : {spend['calls']} calls, {spend['tokens']} tokens all time")
    message = finding(s, cls)
    print(f"\nwould post to r/{args.room} ({len(message)} chars):\n  {message}")
    if not args.publish:
        print("\ndry run. pass --publish to send it.")
        return

    say_code, body = core.publish_say(key, did, args.room, message, UA, clean_text, sign)
    print(f"say  -> {say_code} {body.strip()[:160]}")
    fp = (HERE / "fp.txt").read_text(encoding="utf-8").strip()
    note_code, body = core.publish_note(fp, note_value(s, cls, spend), UA, clean_text)
    print(f"note -> {note_code} {body.strip()[:160]}")
    if say_code != 200 or note_code != 200:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
