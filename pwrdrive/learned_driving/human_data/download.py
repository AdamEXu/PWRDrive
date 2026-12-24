"""Download every Zebra MotionWorks match for the given seasons from The Blue Alliance.

    TBA_API_KEY=... uv run python -m pwrdrive.learned_driving.human_data.download

Probes matches spread across each event, then fetches every match of events with a hit.
Rerunning continues where it stopped; --refresh revalidates saved answers by ETag.
"""

from __future__ import annotations

import argparse
import gzip
import http.client
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://www.thebluealliance.com/api/v3"
RAW = Path("runs/learned_driving/human_data/raw")
YEARS = (2022, 2023, 2024)
MAX_WORKERS = 4
LEVELS = ("qm", "ef", "qf", "sf", "f")

# status, body, ETag, Retry-After seconds
Response = tuple[int, bytes, str | None, float]
Transport = Callable[[str, str | None], Response]


class AuthError(RuntimeError):
    pass


class FetchError(RuntimeError):
    pass


def retry_after_seconds(value: str | None) -> float:
    try:
        return max(0.0, float(value or 0))
    except ValueError:
        return 0.0


def tba_transport(key: str) -> Transport:
    def send(path: str, etag: str | None) -> Response:
        request = urllib.request.Request(
            BASE + path,
            headers={"User-Agent": "frc-data-downloader/1.0", "Accept-Encoding": "gzip"},
        )
        # urllib resends ordinary headers to wherever a redirect points.
        request.add_unredirected_header("X-TBA-Auth-Key", key)
        if etag:
            request.add_header("If-None-Match", etag)
        try:
            with urllib.request.urlopen(request, timeout=30) as reply:
                body = reply.read()
                if reply.headers.get("Content-Encoding") == "gzip":
                    body = gzip.decompress(body)
                return reply.status, body, reply.headers.get("ETag"), 0.0
        except urllib.error.HTTPError as error:
            return error.code, b"", None, retry_after_seconds(error.headers.get("Retry-After"))

    return send


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(data)
    os.replace(partial, path)


class Store:
    """Saved API answers, plus a log of every answered path including those without data."""

    def __init__(self, root: Path):
        self.root = root
        self.log_path = root / "fetch_log.jsonl"
        self.log: dict[str, dict] = {}
        self._lock = threading.Lock()
        root.mkdir(parents=True, exist_ok=True)
        if self.log_path.exists():
            text = self.log_path.read_text()
            for line in text.splitlines():
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self.log[entry["path"]] = entry
            if text and not text.endswith("\n"):
                with self.log_path.open("a") as f:
                    f.write("\n")

    def file(self, path: str) -> Path:
        parts = path.strip("/").split("/")
        if parts[0] == "events":
            return self.root / "events" / f"{parts[1]}.json"
        if parts[0] == "event":
            return self.root / "matches" / f"{parts[1]}.json"
        return self.root / "zebra" / parts[1].split("_")[0] / f"{parts[1]}.json"

    def known(self, path: str) -> dict | None:
        entry = self.log.get(path)
        if entry and entry["has_data"] and not self.file(path).exists():
            return None
        return entry

    def save(self, path: str, status: int, body: bytes, etag: str | None) -> None:
        has_data = status == 200 and json.loads(body) is not None
        if has_data:
            write_atomic(self.file(path), body)
        entry = {"path": path, "status": status, "has_data": has_data, "etag": etag}
        with self._lock:
            self.log[path] = entry
            with self.log_path.open("a") as f:
                f.write(json.dumps(entry) + "\n")

    def load(self, path: str):
        entry = self.known(path)
        return json.loads(self.file(path).read_bytes()) if entry and entry["has_data"] else None


class Client:
    def __init__(
        self,
        store: Store,
        send: Transport,
        refresh: bool = False,
        attempts: int = 7,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.store, self.send, self.refresh = store, send, refresh
        self.attempts, self.sleep = attempts, sleep
        self.failed: dict[str, str] = {}
        self.requests = 0
        self._revalidated: set[str] = set()
        self._lock = threading.Lock()
        self._resume_at = 0.0

    def get(self, path: str):
        known = self.store.known(path)
        if known and (not self.refresh or path in self._revalidated):
            return self.store.load(path)
        etag = known["etag"] if known else None
        problem = "no attempt made"
        for attempt in range(self.attempts):
            wait = self._resume_at - time.monotonic()
            if wait > 0:
                self.sleep(wait)
            with self._lock:
                self.requests += 1
            try:
                status, body, new_etag, retry_after = self.send(path, etag)
                if status in (200, 404):
                    self.store.save(path, status, body, new_etag)
            except (OSError, EOFError, ValueError, http.client.HTTPException) as error:
                status, retry_after, problem = 0, 0.0, type(error).__name__
            if status in (200, 304, 404):
                self._revalidated.add(path)
                return self.store.load(path)
            if status in (401, 403):
                raise AuthError(f"TBA refused the key (HTTP {status})")
            if status:
                problem = f"HTTP {status}"
                if status != 429 and status < 500:
                    break
            pause = max(retry_after, min(60.0, 2.0**attempt))
            if status == 429:
                with self._lock:
                    self._resume_at = max(self._resume_at, time.monotonic() + pause)
            else:
                self.sleep(pause)
        self.failed[path] = problem
        raise FetchError(f"{path}: {problem}")

    def get_many(self, paths: Iterable[str], workers: int) -> dict[str, object]:
        def one(path: str):
            try:
                return path, self.get(path)
            except FetchError:
                return path, None

        pool = ThreadPoolExecutor(min(workers, MAX_WORKERS))
        try:
            return dict(pool.map(one, paths))
        finally:
            pool.shutdown(cancel_futures=True)


def zebra_path(match_key: str) -> str:
    return f"/match/{match_key}/zebra_motionworks"


def match_order(match: dict) -> tuple[int, int, int]:
    return LEVELS.index(match["comp_level"]), match["set_number"], match["match_number"]


def probe_keys(matches: list[dict], count: int) -> list[str]:
    """Evenly spaced matches in playing order, always including the first and last."""
    ordered = [m["key"] for m in sorted(matches, key=match_order)]
    if len(ordered) <= count:
        return ordered
    return [ordered[round(i * (len(ordered) - 1) / (count - 1))] for i in range(count)]


def match_metadata(match: dict, event: dict) -> dict:
    return {
        "key": match["key"],
        "year": event["year"],
        "event_key": event["key"],
        "event_name": event["name"],
        "event_type": event["event_type_string"],
        "week": event.get("week"),
        "comp_level": match["comp_level"],
        "set_number": match["set_number"],
        "match_number": match["match_number"],
        "time": match.get("actual_time") or match.get("time"),
        "alliances": match["alliances"],
        "score_breakdown": match.get("score_breakdown"),
        "winning_alliance": match.get("winning_alliance") or None,
    }


def download_year(
    client: Client, year: int, probes: int, workers: int, every_match: bool = False
) -> tuple[dict, list[dict]]:
    events = client.get(f"/events/{year}") or []
    by_event = client.get_many([f"/event/{e['key']}/matches" for e in events], workers)
    matches = {e["key"]: by_event[f"/event/{e['key']}/matches"] or [] for e in events}

    probe = {k: [m["key"] for m in ms] if every_match else probe_keys(ms, probes)
             for k, ms in matches.items()}  # fmt: skip
    client.get_many([zebra_path(k) for keys in probe.values() for k in keys], workers)

    def has_data(match_key: str) -> bool:
        entry = client.store.known(zebra_path(match_key))
        return bool(entry and entry["has_data"])

    hits = {k: sum(map(has_data, keys)) for k, keys in probe.items()}
    client.get_many([zebra_path(m["key"]) for k, n in hits.items() if n for m in matches[k]],
                    workers)  # fmt: skip

    metadata = [
        match_metadata(m, e)
        for e in events
        for m in sorted(matches[e["key"]], key=match_order)
        if has_data(m["key"])
    ]
    summary = {
        "events_listed": len(events),
        "events_without_matches": sorted(k for k, ms in matches.items() if not ms),
        "matches_listed": sum(map(len, matches.values())),
        "events_with_zebra": {
            k: {
                "probed": len(probe[k]),
                "probe_hits": n,
                "matches": len(matches[k]),
                "with_zebra": sum(has_data(m["key"]) for m in matches[k]),
            }
            for k, n in hits.items()
            if n
        },
        "matches_with_zebra": len(metadata),
    }
    return summary, metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--years", type=int, nargs="+", default=list(YEARS))
    parser.add_argument("--probes", type=int, default=10, help="matches probed per event")
    parser.add_argument("--every-match", action="store_true", help="ask for every match")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS, choices=range(1, 5))
    parser.add_argument("--refresh", action="store_true", help="revalidate saved answers")
    parser.add_argument("--out", type=Path, default=RAW)
    args = parser.parse_args()
    if args.probes < 2:
        parser.error("--probes must be at least 2")
    key = os.environ.get("TBA_API_KEY")
    if not key:
        parser.error("set TBA_API_KEY")

    client = Client(Store(args.out), tba_transport(key), refresh=args.refresh)
    for year in args.years:
        try:
            summary, metadata = download_year(
                client, year, args.probes, args.workers, args.every_match
            )
        except (AuthError, FetchError) as error:
            print(error, file=sys.stderr)
            return 1
        lines = "".join(json.dumps(m) + "\n" for m in metadata)
        write_atomic(args.out / "metadata" / f"{year}.jsonl", lines.encode())
        write_atomic(args.out / "summary" / f"{year}.json", json.dumps(summary, indent=1).encode())
        print(
            f"{year}: {summary['matches_with_zebra']} matches at "
            f"{len(summary['events_with_zebra'])} of {summary['events_listed']} events "
            f"({client.requests} requests so far)",
            flush=True,
        )
    write_atomic(args.out / "failed.json", json.dumps(client.failed, indent=1).encode())
    print(f"{len(client.failed)} failed requests")
    return 1 if client.failed else 0


if __name__ == "__main__":
    sys.exit(main())
