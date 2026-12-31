"""Time a running MoEMetal server the way a person meets it. Standard library only.

    python3 benchmarks/chat.py --model nemochonk

Writes 800 tokens after a prompt that asks for a story (the model is still thinking then), then holds a
four-message chat twice, without and with reading ahead (docs/les/chat-turns.md). Restart the server before each run. When experts go through the macOS file
cache, a repeated run looks faster than it is."""
import argparse, json, time, urllib.request

STORY = ("Raconte une nouvelle d'environ 600 mots sur une gardienne de phare en Bretagne qui découvre que la lumière "
         "attire autre chose que des bateaux. Style sobre, au passé simple, avec une fin ouverte.")
CHAT = ["Compare optimistic and pessimistic concurrency control for a ticket-booking service with 50,000 concurrent "
        "users. Cover failure modes, database isolation levels, retries, and give a recommendation with SQL examples.",
        "Merci. Donne-moi un exemple concret, en deux phrases.", "Et quel est le principal inconvénient ?",
        "Résume notre échange en une phrase."]


def ask(options, messages, limit, **extra):
    body = dict(model=options.model, messages=messages, max_tokens=limit, temperature=0, seed=42, cache_prompt=True,
                stream=False, **extra)
    request = urllib.request.Request(options.url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=600) as response:
        reply = json.load(response)
    return reply["choices"][0]["message"].get("content") or "", reply.get("timings", {}), time.monotonic() - start


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--url", default="http://127.0.0.1:8080")
parser.add_argument("--model", required=True)
options = parser.parse_args()

ask(options, [{"role": "user", "content": "Hi"}], 1)  # Loads the model.
_, timings, _ = ask(options, [{"role": "user", "content": STORY}], 800)
print(f"story: {timings['predicted_n']} tokens, {timings['predicted_per_second']:.2f} tok/s")
for ahead in (False, True):
    messages = []
    for turn, question in enumerate(CHAT, 1):
        messages.append({"role": "user", "content": question})
        answer, timings, _ = ask(options, messages, 150, thinking_budget_tokens=40)
        print(f"{'reading ahead' if ahead else 'plain chat'}, message {turn}: "
              f"wait {timings['prompt_ms']/1000:.2f} s, {timings['predicted_per_second']:.2f} tok/s")
        messages.append({"role": "assistant", "content": answer})
        if ahead:
            _, _, seconds = ask(options, messages + [{"role": "user", "content": ""}], 0)
            print(f"  exchange read in {seconds:.2f} s")
