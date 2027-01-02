"""Chat with a running MoEMetal server from the Terminal. Standard library only.

    moemetal-chat [--url http://127.0.0.1:8080] [--model nemochonk] [--thinking 512]

While you read an answer, the model already reads the exchange, so the next answer starts sooner
(docs/les/chat-turns.md). Nothing is saved. /new starts over, /quit or Ctrl-D leaves."""
import argparse, json, re, sys, threading, time, urllib.error, urllib.request


def post(options, body):
    body = dict(body, model=options.model, temperature=0, cache_prompt=True)
    if options.thinking >= 0:
        body["thinking_budget_tokens"] = options.thinking
    request = urllib.request.Request(options.url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    return urllib.request.urlopen(request, timeout=900)


def answer(options, messages):
    """Prints the answer as it comes. Returns its text, without the reasoning."""
    dim, plain = ("\033[2m", "\033[0m") if sys.stdout.isatty() else ("", "")
    text, thinking, timings, start = "", False, {}, time.monotonic()
    with post(options, dict(messages=messages, stream=True, max_tokens=options.limit)) as response:
        for line in response:
            if not line.startswith(b"data: ") or line[6:].strip() == b"[DONE]":
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise OSError(event["error"].get("message", "the server stopped the answer"))
            timings = event.get("timings") or timings
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                if delta.get("reasoning_content") and not thinking:
                    thinking = True
                    print(f"{dim}thinking…{plain}", end="", flush=True)
                if delta.get("content"):
                    if thinking and not text:
                        print(f"\r{' ' * 9}\r", end="")
                    text += delta["content"]
                    print(delta["content"], end="", flush=True)
    speed = f", {timings['predicted_per_second']:.1f} tokens/s" if "predicted_per_second" in timings else ""
    print(f"\n{dim}{time.monotonic() - start:.1f} s{speed}{plain}\n")
    return re.sub(r"(?s)<think>.*?(</think>|$)", "", text).strip()


def load(options):
    """Loads the model while the first question is typed."""
    try:
        request = urllib.request.Request(options.url + "/models/load", json.dumps({"model": options.model}).encode(),
                                         {"Content-Type": "application/json"})
        urllib.request.urlopen(request, timeout=900).close()
    except OSError:
        pass  # The first question loads it, and reports what is wrong.


def read_ahead(options, messages):
    try:
        with post(options, dict(messages=messages + [{"role": "user", "content": ""}], stream=False, max_tokens=0)) as response:
            response.read()
    except (OSError, ValueError):
        pass  # Only a head start is lost. The next question reports a server that is gone.


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", help="default: the first model of the server")
    parser.add_argument("--thinking", type=int, default=512, help="tokens of reasoning before the answer, -1 for no limit")
    parser.add_argument("--limit", type=int, default=4096, help="most tokens in one answer, reasoning included")
    options = parser.parse_args()
    try:
        with urllib.request.urlopen(options.url + "/v1/models", timeout=5) as response:
            models = [model["id"] for model in json.load(response)["data"]]
            options.model = options.model or models[0]
    except (OSError, ValueError, LookupError) as error:
        sys.exit(f"No MoEMetal server at {options.url} ({error}). Start it first: moemetal")
    print(f"{options.model}  ·  /new to start over, /quit to leave\n")
    if len(models) == 1:  # With several, another application may be using one: wait for a question.
        threading.Thread(target=load, args=(options,), daemon=True).start()
    messages = []
    while True:
        try:
            question = input("› ").strip()
        except EOFError:
            print()
            return
        if question in ("/quit", "/exit"):
            return
        if question == "/new":
            messages = []
            print("New chat.\n")
            continue
        if not question:
            continue
        messages.append({"role": "user", "content": question})
        try:
            text = answer(options, messages)
        except KeyboardInterrupt:  # Closing the connection stops the engine.
            print("\nStopped.\n")
            messages.pop()
            continue
        except urllib.error.HTTPError as error:
            print(f"The server refused the request: {error.read().decode(errors='replace')[:300]}\n")
            messages.pop()
            continue
        except (OSError, ValueError) as error:
            print(f"No answer: {error}\n")
            messages.pop()
            continue
        if not text:
            print("Empty answer: the limit was reached while thinking. Try --limit or --thinking.\n")
            messages.pop()
            continue
        messages.append({"role": "assistant", "content": text})
        threading.Thread(target=read_ahead, args=(options, list(messages)), daemon=True).start()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
