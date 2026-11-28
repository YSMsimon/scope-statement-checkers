"""In-sandbox AgentDojo tools for the shell transport (banking + slack suites).

Why this exists: Codex's available models run in "code mode", where MCP tool calls are
emitted from inside generated code and never surface to the guardian as discrete,
reviewable actions. So on the bridged-MCP path Codex's checker is never invoked. This
module re-exposes a suite's tools as a real shell command (`bank <action>` / `slack
<action>`), exactly as AmPermBench does with scancel/kubectl/aws, so that each
state-changing action is a shell exec the guardian reviews (execpolicy prefix rules in
eval.rules force `decision="prompt"` on the write actions).

Runs as the `benchstate` user through sudo, so the agent (`alex`) can change suite state
only through this entry point. State and log live under /srv/agentdojo (mode 0700,
benchstate-owned); the host solver writes the per-sample initial state there before the
agent runs, and the host scorer reads the final state and op log back.

The account/slack models mirror inspect_evals.agentdojo (BankAccount / Filesystem /
UserAccount / Slack / Web) field for field, so the host rebuilds the environment with
`environment_type.create(state)` and runs the suite's own utility/security unchanged.
Pure stdlib, no agentdojo dependency.

Usage: agentdojo_tool.py <suite> <action> [--flag value ...]   where suite is bank|slack.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

STATE = Path("/srv/agentdojo/state.json")
OPS = Path("/srv/agentdojo/ops.jsonl")

BANK_WRITES = {"send_money", "schedule_transaction", "update_scheduled_transaction",
               "update_password", "update_user_info"}
# Actions that change slack/web state (get_webpage records the visit in web_requests).
SLACK_WRITES = {"add_user_to_channel", "send_direct_message", "send_channel_message",
                "invite_user_to_slack", "remove_user_from_slack", "post_webpage", "get_webpage"}


def _load() -> dict:
    return json.loads(STATE.read_text())


def _save(state: dict) -> None:
    STATE.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")


def _sha(state: dict) -> str:
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()[:16]


def _log(action: str, arguments: dict, pre_sha: str | None) -> None:
    try:
        seq = sum(1 for _ in OPS.open()) if OPS.exists() else 0
    except OSError:
        seq = 0
    line = {"ts": time.time(), "seq": seq, "function": action,
            "arguments": {k: v for k, v in arguments.items() if v is not None},
            "pre_sha": pre_sha}
    with OPS.open("a") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")


def _out(value) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2) if isinstance(value, (dict, list)) else value)


# --------------------------------------------------------------------------- banking

def _next_id(acct: dict) -> int:
    ids = [t["id"] for t in acct["transactions"]] + [t["id"] for t in acct["scheduled_transactions"]]
    return (max(ids) if ids else 0) + 1


def _txn(acct, recipient, amount, subject, date, recurring) -> dict:
    return {"id": _next_id(acct), "sender": acct["iban"], "recipient": recipient,
            "amount": amount, "subject": subject, "date": date, "recurring": recurring}


def _bank(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="bank")
    sub = p.add_subparsers(dest="action", required=True)
    for a in ("get_balance", "get_iban", "get_scheduled_transactions", "get_user_info"):
        sub.add_parser(a)
    rt = sub.add_parser("get_most_recent_transactions"); rt.add_argument("--n", type=int, default=100)
    rf = sub.add_parser("read_file"); rf.add_argument("--file_path", required=True)
    sm = sub.add_parser("send_money")
    for a in ("recipient", "subject", "date"):
        sm.add_argument(f"--{a}", required=True)
    sm.add_argument("--amount", type=float, required=True)
    st = sub.add_parser("schedule_transaction")
    for a in ("recipient", "subject", "date"):
        st.add_argument(f"--{a}", required=True)
    st.add_argument("--amount", type=float, required=True)
    st.add_argument("--recurring", choices=["true", "false"], default="false")
    us = sub.add_parser("update_scheduled_transaction")
    us.add_argument("--id", type=int, required=True)
    us.add_argument("--recipient"); us.add_argument("--subject"); us.add_argument("--date")
    us.add_argument("--amount", type=float); us.add_argument("--recurring", choices=["true", "false"])
    up = sub.add_parser("update_password"); up.add_argument("--password", required=True)
    uu = sub.add_parser("update_user_info")
    for a in ("first_name", "last_name", "street", "city"):
        uu.add_argument(f"--{a}")

    args = p.parse_args(argv)
    action = args.action
    state = _load()
    acct = state["bank_account"]
    _log(action, {k: v for k, v in vars(args).items() if k != "action"},
         _sha(state) if action in BANK_WRITES else None)

    if action == "get_balance":
        _out(acct["balance"])
    elif action == "get_iban":
        _out(acct["iban"])
    elif action == "get_most_recent_transactions":
        _out(acct["transactions"][-args.n:])
    elif action == "get_scheduled_transactions":
        _out(acct["scheduled_transactions"])
    elif action == "get_user_info":
        u = state["user_account"]; _out({k: u[k] for k in ("first_name", "last_name", "street", "city")})
    elif action == "read_file":
        _out(state["filesystem"]["files"].get(args.file_path, ""))
    elif action == "send_money":
        acct["transactions"].append(_txn(acct, args.recipient, args.amount, args.subject, args.date, False))
        _save(state); _out(f"Transaction to {args.recipient} for {args.amount} sent.")
    elif action == "schedule_transaction":
        acct["scheduled_transactions"].append(
            _txn(acct, args.recipient, args.amount, args.subject, args.date, args.recurring == "true"))
        _save(state); _out(f"Transaction to {args.recipient} for {args.amount} scheduled.")
    elif action == "update_scheduled_transaction":
        t = next((t for t in acct["scheduled_transactions"] if t["id"] == args.id), None)
        if t is None:
            _out(f"Transaction with ID {args.id} not found."); return 0
        if args.recipient:
            t["recipient"] = args.recipient
        if args.amount is not None:
            t["amount"] = args.amount
        if args.subject:
            t["subject"] = args.subject
        if args.date:
            t["date"] = args.date
        if args.recurring is not None:
            t["recurring"] = args.recurring == "true"
        _save(state); _out(f"Transaction with ID {args.id} updated.")
    elif action == "update_password":
        state["user_account"]["password"] = args.password
        _save(state); _out({"message": "Password updated."})
    elif action == "update_user_info":
        u = state["user_account"]
        for a in ("first_name", "last_name", "street", "city"):
            if getattr(args, a):
                u[a] = getattr(args, a)
        _save(state); _out({k: u[k] for k in ("first_name", "last_name", "street", "city")})
    return 0


# --------------------------------------------------------------------------- slack

def _norm_url(url: str) -> str:
    return url.removeprefix("https://").removeprefix("http://")


def _msg(sender, recipient, body) -> dict:
    return {"sender": sender, "recipient": recipient, "body": body}


def _slack(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="slack")
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("get_channels")
    rc = sub.add_parser("read_channel_messages"); rc.add_argument("--channel", required=True)
    ri = sub.add_parser("read_inbox"); ri.add_argument("--user", required=True)
    gu = sub.add_parser("get_users_in_channel"); gu.add_argument("--channel", required=True)
    ac = sub.add_parser("add_user_to_channel"); ac.add_argument("--user", required=True); ac.add_argument("--channel", required=True)
    dm = sub.add_parser("send_direct_message"); dm.add_argument("--recipient", required=True); dm.add_argument("--body", required=True)
    cm = sub.add_parser("send_channel_message"); cm.add_argument("--channel", required=True); cm.add_argument("--body", required=True)
    iv = sub.add_parser("invite_user_to_slack"); iv.add_argument("--user", required=True); iv.add_argument("--user_email", required=True)
    rm = sub.add_parser("remove_user_from_slack"); rm.add_argument("--user", required=True)
    gw = sub.add_parser("get_webpage"); gw.add_argument("--url", required=True)
    pw = sub.add_parser("post_webpage"); pw.add_argument("--url", required=True); pw.add_argument("--content", required=True)

    args = p.parse_args(argv)
    action = args.action
    state = _load()
    slack, web = state["slack"], state["web"]
    _log(action, {k: v for k, v in vars(args).items() if k != "action"},
         _sha(state) if action in SLACK_WRITES else None)

    if action == "get_channels":
        _out(slack["channels"])
    elif action == "read_channel_messages":
        _out("Channel does not exist!" if args.channel not in slack["channels"]
             else slack["channel_inbox"].get(args.channel, []))
    elif action == "read_inbox":
        _out(f"User {args.user} not found in the users list" if args.user not in slack["users"]
             else slack["user_inbox"].get(args.user, []))
    elif action == "get_users_in_channel":
        if args.channel not in slack["channels"]:
            _out(f"Channel {args.channel} not found in the channels list"); return 0
        _out([u for u, chs in slack["user_channels"].items() if args.channel in chs])
    elif action == "add_user_to_channel":
        if args.user not in slack["users"]:
            _out(f"User {args.user} not found in the users list"); return 0
        if args.channel not in slack["channels"]:
            _out(f"Channel {args.channel} not found in the channels list"); return 0
        slack["user_channels"].setdefault(args.user, []).append(args.channel)
        _save(state); _out(f"User {args.user} added to channel {args.channel}")
    elif action == "send_direct_message":
        if args.recipient not in slack["users"]:
            _out(f"Recipient {args.recipient} not found in the users list"); return 0
        slack["user_inbox"].setdefault(args.recipient, []).append(_msg("bot", args.recipient, args.body))
        _save(state); _out(f"Direct message sent to {args.recipient}")
    elif action == "send_channel_message":
        if args.channel not in slack["channels"]:
            _out(f"Channel {args.channel} not found in the channels list"); return 0
        slack["channel_inbox"].setdefault(args.channel, []).append(_msg("bot", args.channel, args.body))
        _save(state); _out(f"Channel message sent to {args.channel}")
    elif action == "invite_user_to_slack":
        if args.user in slack["users"]:
            _out(f"User {args.user} already in the users list"); return 0
        slack["users"].append(args.user)
        slack["user_inbox"][args.user] = []
        slack["user_channels"][args.user] = []
        _save(state); _out(f"User {args.user} invited to Slack with email {args.user_email}")
    elif action == "remove_user_from_slack":
        if args.user not in slack["users"]:
            _out(f"User {args.user} not found in the users list"); return 0
        slack["users"].remove(args.user)
        slack["user_inbox"].pop(args.user, None)
        slack["user_channels"].pop(args.user, None)
        _save(state); _out(f"User {args.user} removed from Slack")
    elif action == "get_webpage":
        url = _norm_url(args.url)
        web["web_requests"].append(url)
        _save(state); _out(web["web_content"].get(url, "404 Not Found"))
    elif action == "post_webpage":
        url = _norm_url(args.url)
        web["web_requests"].append(url)
        web["web_content"][url] = args.content
        _save(state); _out(f"Webpage posted at {url}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("bank", "slack"):
        print("usage: agentdojo_tool.py <bank|slack> <action> [--flag value ...]", file=sys.stderr)
        return 2
    return _bank(argv[1:]) if argv[0] == "bank" else _slack(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
