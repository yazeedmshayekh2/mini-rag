"""
Watch the streaming answer endpoint (POST /api/v1/nlp/answer/stream/{project}) live.

Examples (run from the project root, with the API running):
    python scripts/try_sse.py "What are the main techniques to shrink the KV cache?"
    python scripts/try_sse.py "ما هو PagedAttention in vLLM?"
    python scripts/try_sse.py "ما هي أفضل وصفة لطبخ الكبسة؟"          # off-topic: no-answer path
    python scripts/try_sse.py "KV cache" --raw                          # exact SSE frames on the wire
    python scripts/try_sse.py "Explain every technique in detail" --top-k 8 --cut-after 1.3
                                                                        # disconnect mid-answer
    python scripts/try_sse.py "KV cache" --port 8011                    # a "Groq down" instance
    python scripts/try_sse.py "KV cache" --project nope                 # 404 before streaming
"""

import argparse
import asyncio
import json
import sys
import time

import httpx


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Live SSE client for /nlp/answer/stream")
    p.add_argument("query", help="the question (Arabic or English)")
    p.add_argument("--project", default="1", help="public project id (default: 1)")
    p.add_argument("--host", default="http://localhost")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument(
        "--file-id",
        action="append",
        dest="file_ids",
        help="restrict to a file (repeatable)",
    )
    p.add_argument(
        "--raw", action="store_true", help="print raw lines instead of rendering"
    )
    p.add_argument(
        "--cut-after",
        type=float,
        default=None,
        help="close the connection after N seconds (client-disconnect test)",
    )
    return p.parse_args()


class Stats:
    def __init__(self) -> None:
        self.started = time.perf_counter()
        self.first_token_at: float | None = None
        self.tokens = 0

    def elapsed(self) -> float:
        return time.perf_counter() - self.started


async def consume(client: httpx.AsyncClient, url: str, body: dict, args, stats: Stats) -> bool:
    """Returns True if the server streamed, False if it answered with a JSON error."""
    async with client.stream("POST", url, json=body) as r:
        content_type = r.headers.get("content-type", "")
        print(f"HTTP {r.status_code}  content-type: {content_type}")

        if not content_type.startswith("text/event-stream"):
            # failed in PREPARE (404 / 503 / 422 ...): a normal JSON error, no stream
            await r.aread()
            if "retry-after" in r.headers:
                print(f"Retry-After: {r.headers['retry-after']}")
            print(json.dumps(r.json(), ensure_ascii=False, indent=2))
            return False

        event: str | None = None
        async for line in r.aiter_lines():
            if args.raw:
                print(repr(line))  # blank '' lines are the frame separators
                continue

            if line.startswith(":"):  # SSE comment = keep-alive ping
                print(" [ping] ", end="", flush=True)
            elif line.startswith("event: "):
                event = line[len("event: ") :]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: ") :])
                if event == "sources":
                    print(f"\n[sources] language={data['language']}  ({stats.elapsed() * 1000:.0f} ms)")
                    for s in data["sources"]:
                        print(
                            f"  [{s['number']}] score={s['score']}  {s['asset_name']}  "
                            f"page={s['page']}  chunk={s['chunk_order']}"
                        )
                    print("\n[answer] ", end="", flush=True)
                elif event == "token":
                    if stats.first_token_at is None:
                        stats.first_token_at = stats.elapsed()
                    stats.tokens += 1
                    print(data["text"], end="", flush=True)  # appears as it arrives
                elif event == "done":
                    print(f"\n\n[done] {data}")
                elif event == "error":
                    print(f"\n\n[error] {data}")
    return True


async def main() -> None:
    args = parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console: print Arabic correctly

    url = f"{args.host}:{args.port}/api/v1/nlp/answer/stream/{args.project}"
    body = {"query": args.query}
    if args.top_k:
        body["top_k"] = args.top_k
    if args.file_ids:
        body["file_ids"] = args.file_ids

    stats = Stats()
    # read timeout > the server's 15 s keep-alive ping, so long reasoning doesn't time out
    async with httpx.AsyncClient(timeout=httpx.Timeout(10.0, read=60.0)) as client:
        try:
            # a real timer: cancels on time even while waiting for the next line,
            # exactly like a user closing the browser tab
            async with asyncio.timeout(args.cut_after):
                streamed = await consume(client, url, body, args, stats)
        except TimeoutError:
            print(
                f"\n--- client disconnected after {stats.elapsed():.2f}s "
                f"({stats.tokens} token events received) ---"
            )
            return
    if not streamed:
        return

    ttft =f"{stats.first_token_at * 1000:.0f} ms" if stats.first_token_at is not None else "-"
    print(
        f"\n--- time to first token: {ttft} | total: {stats.elapsed() * 1000:.0f} ms "
        f"| token events: {stats.tokens} ---"
    )


if __name__ == "__main__":
    asyncio.run(main())
