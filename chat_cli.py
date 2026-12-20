"""Interactive CLI. Commands: /provider NAME, /new, /quit"""
import argparse
import os
import sys
from chat_backend import (ChatError, Conversation, append_report, get_provider,
                          send_message, EXAMPLE_PRICE_PER_1M)

def run_cli(provider_name="mock", env=None, input_fn=input, out=print, report_path=None):
    env = os.environ if env is None else env
    try:
        provider = get_provider(provider_name, env)
    except ChatError as exc:
        out(f"[error] {exc}")
        return 2
    conv = Conversation()
    out(f"Provider: {provider.name} ({provider.mode}). Commands: /provider NAME, /new, /quit")
    while True:
        try:
            line = input_fn("you> ")
        except (EOFError, KeyboardInterrupt):
            out("\nBye.")
            return 0
        if line.strip() == "/quit":
            out("Bye.")
            return 0
        if line.strip() == "/new":
            conv = Conversation()
            out("Started a new conversation.")
            continue
        if line.startswith("/provider"):
            try:
                provider = get_provider(line[len("/provider"):].strip(), env)
                out(f"Switched to {provider.name} ({provider.mode}).")
            except ChatError as exc:
                out(f"[error] {exc}")
            continue
        r = send_message(provider, conv, line)
        if r.status == "ok":
            out(f"{provider.name}> {r.text}")
            out(f"  (~{r.input_tokens} in / {r.output_tokens} out tokens, example cost "
                f"${r.est_cost_usd:.8f}; EXAMPLE prices ${EXAMPLE_PRICE_PER_1M['input']}/"
                f"${EXAMPLE_PRICE_PER_1M['output']} per 1M tokens, not real)")
        else:
            out(f"[{r.status}] {r.error}")
        if report_path:
            append_report(report_path, r)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="mock")
    ap.add_argument("--report", default="report.csv")
    a = ap.parse_args()
    sys.exit(run_cli(a.provider, report_path=a.report))
