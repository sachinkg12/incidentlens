"""Bounded, read-only GitHub receipt-clock demonstration (not a case registry).

Run with ``PYTHONPATH=src python -m incidentlens.availability --help``.
Raw response bodies and a hash-linked request journal are the primary evidence.
First receipt is reconstructed from the journal, never from event timestamps.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import os
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, HTTPRedirectHandler, build_opener

API_VERSION = "2026-03-10"
BASE = "https://api.github.com"
LIMITATIONS = [
    "First receipt is local response-body completion, an upper bound on local receipt; not server publication time.",
    "Local UTC is not independently time-attested. Monotonic durations and server Date are diagnostics only.",
    "Bootstrap records are historical catch-up, not measured live publication delays.",
    "Repository issue events omit comments and issue creation; pull requests are excluded from normalized issue records.",
    "Pagination is non-atomic; capped pages, deletions, edits and missed polling intervals prevent a completeness guarantee.",
    "Timeline checks concern sampled issues only, and do not validate coverage of an arrival population.",
    "No forecasting cohort, independent outcome adjudication, audited webhook registry or external validation is established.",
]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def stamp(value):
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("Timestamp must include a UTC offset")
    return result.astimezone(timezone.utc)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def load_journal(out):
    """Fail closed on interrupted lines, altered bodies, reordered or missing records."""
    path = out / "requests.jsonl"
    records = []
    previous = "0" * 64
    config_hash = sha((out / 'collection.json').read_bytes())
    config = json.loads((out / 'collection.json').read_text())
    if config.get('schema_version') == 2 and sha((out / 'collector_source.py').read_bytes()) != config['source_sha256']:
        raise ValueError('Preserved collector source hash mismatch')
    if not path.exists():
        return records
    for line in path.read_text().splitlines():
        record = json.loads(line)
        claimed = record.pop("chain_sha256")
        if record["sequence"] != len(records) or record["previous_sha256"] != previous:
            raise ValueError("Broken journal sequence/chain")
        if record['collection_sha256'] != config_hash:
            raise ValueError('Collection metadata hash mismatch')
        if claimed != sha(canonical(record)):
            raise ValueError("Journal record hash mismatch")
        body_path = out / record["body_file"]
        if body_path.parent != out / "responses" or sha(body_path.read_bytes()) != record["body_sha256"]:
            raise ValueError("Response evidence hash/path mismatch")
        if stamp(record["received_at"]) < stamp(record["started_at"]):
            raise ValueError("Local wall clock moved backwards within request")
        record["chain_sha256"] = claimed
        previous = claimed
        records.append(record)
    return records


def next_link(headers):
    for part in headers.get("link", "").split(","):
        match = re.search(r'<([^>]+)>;\s*rel="next"', part)
        if match:
            return match.group(1)
    return None


def safe_url(url, repo):
    parsed = urlparse(url)
    if (parsed.scheme != "https" or parsed.netloc != "api.github.com"
            or not (parsed.path.startswith(f"/repos/{repo}/issues/")
                    or re.fullmatch(r'/repositories/[0-9]+/issues/(events|[0-9]+/timeline)', parsed.path))):
        raise ValueError("Unexpected API pagination/redirect URL")
    return url


def cooldown_seconds(records, interval, now=None):
    """Honor polling, Retry-After and primary reset across process restarts."""
    if not records:
        return 0.
    now = now or datetime.now(timezone.utc)
    latest = records[-1]
    # A paginated cycle can exceed 20 requests. Retain the greatest observed
    # directive conservatively, even if recent timeline responses omit it.
    poll_interval = max(interval, *(int(r['headers'].get('x-poll-interval', 0)) for r in records))
    remaining = poll_interval - (now - stamp(latest['received_at'])).total_seconds()
    for record in records:
        headers = record['headers']
        retry = headers.get('retry-after')
        if retry:
            until = (stamp(record['received_at']).timestamp() + float(retry)
                     if retry.isdigit() else parsedate_to_datetime(retry).timestamp())
            remaining = max(remaining, until - now.timestamp())
        if headers.get('x-ratelimit-remaining') == '0' and headers.get('x-ratelimit-reset'):
            remaining = max(remaining, float(headers['x-ratelimit-reset']) - now.timestamp())
        if record['status'] in (403,429) and not retry:
            remaining = max(remaining, 60 - (now - stamp(record['received_at'])).total_seconds())
    return max(0., remaining)


def request_once(out, url, repo, records, poll, kind, issue=None):
    class RestrictedRedirect(HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, response_headers, newurl):
            safe_url(newurl, repo)  # validate before forwarding any authorization header
            return super().redirect_request(req, fp, code, msg, response_headers, newurl)
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": API_VERSION,
               "User-Agent": "IncidentLens-receipt-clock-demonstration"}
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = "Bearer " + token
    earlier = next((r for r in reversed(records) if r["url"] == url and r["status"] == 200), None)
    if earlier and earlier["headers"].get("etag"):
        headers["If-None-Match"] = earlier["headers"]["etag"]
    started, mono = utc_now(), time.monotonic()
    error, response_headers, status = None, {}, 0
    try:
        try:
            response = build_opener(RestrictedRedirect()).open(Request(safe_url(url, repo), headers=headers), timeout=30)
        except HTTPError as exc:
            response = exc
        with response:
            safe_url(response.geturl(), repo)
            status = response.code
            response_headers = {k.lower(): v for k, v in response.headers.items()}
            body = response.read(20_000_001)
            if len(body) > 20_000_000:
                raise ValueError("Response exceeds evidence size cap")
    except (OSError, URLError, ValueError) as exc:
        body = b""
        error = type(exc).__name__  # never log request credentials or a full exception URL
    received, elapsed = utc_now(), time.monotonic() - mono
    number = len(records)
    body_file = f"responses/{number:06d}_{sha(body)}.body"
    with (out / body_file).open("xb") as stream:
        stream.write(body); stream.flush(); os.fsync(stream.fileno())
    retained = ["date", "etag", "link", "x-poll-interval", "retry-after", "x-ratelimit-limit",
                "x-ratelimit-remaining", "x-ratelimit-reset", "x-github-request-id", "x-github-api-version-selected"]
    record = dict(sequence=number, poll=poll, kind=kind, issue=issue, url=url, started_at=started,
                  received_at=received, monotonic_elapsed_seconds=elapsed, status=status, error=error,
                  headers={k: response_headers[k] for k in retained if k in response_headers},
                  body_file=body_file, body_sha256=sha(body),
                  collection_sha256=sha((out / 'collection.json').read_bytes()),
                  previous_sha256=records[-1]["chain_sha256"] if records else "0" * 64)
    record["chain_sha256"] = sha(canonical(record))
    with (out / "requests.jsonl").open("a") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n"); stream.flush(); os.fsync(stream.fileno())
    records.append(record)
    return record


def payload(out, record, records):
    if record["status"] == 304:
        record = next((r for r in reversed(records[:record["sequence"]])
                       if r["url"] == record["url"] and r["status"] == 200 and not r["error"]), None)
        if record is None:
            raise ValueError("304 has no verified prior representation")
    if record["status"] != 200 or record["error"]:
        return []
    rows = json.loads((out / record["body_file"]).read_bytes())
    if not isinstance(rows, list):
        raise ValueError("Expected a GitHub event array")
    return rows


def normalize(out, records, config):
    seen, skipped, revisions = {}, {}, 0
    timeline_ids, repository_ids = set(), set()
    first_poll = min((r["poll"] for r in records), default=0)
    for record in records:
        if record["status"] != 200 or record["error"]:
            continue
        for event in payload(out, record, records):
            issue = event.get("issue", {})
            reason = None
            if record["kind"] == "repository" and "pull_request" in issue:
                reason = "pull_request"
            number = record["issue"] if record["kind"] == "timeline" else issue.get("number")
            # Timeline comments can share numeric IDs with issue events; namespace by type.
            if event.get("id") is None or not event.get("created_at") or number is None:
                reason = reason or "missing_id_created_at_or_issue"
            if reason:
                skipped[reason] = skipped.get(reason, 0) + 1
                continue
            created = stamp(event["created_at"])
            event_id = f"{config['repo']}:{number}:{event.get('event', 'unknown')}:{event['id']}"
            (timeline_ids if record["kind"] == "timeline" else repository_ids).add(event_id)
            stable = dict(case_id=f"{config['repo']}#{number}", event_id=event_id,
                          event_time=created.isoformat(), event_type=event.get("event", "unknown"),
                          is_terminal=int(event.get("event") == "closed"))
            if event_id in seen:
                # Only compare endpoint-invariant identity/type/time, not hydrated issue state.
                if any(seen[event_id][key] != value for key, value in stable.items()):
                    revisions += 1
                continue
            received = stamp(record["received_at"])
            bootstrap = record["poll"] == first_poll
            seen[event_id] = dict(**stable, available_at=record["received_at"],
                                  first_request_sequence=record["sequence"], bootstrap=bootstrap,
                                  event_predates_collection=created < stamp(config["started_at"]),
                                  event_to_receipt_seconds=(received - created).total_seconds())
    fields = ["case_id", "event_id", "event_time", "available_at", "event_type", "is_terminal",
              "first_request_sequence", "bootstrap", "event_predates_collection", "event_to_receipt_seconds"]
    with (out / "event_receipts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(seen.values())
    bad = [r for r in records if r["status"] not in (200, 304) or r["error"]]
    capped = 0
    for r in records:
        original = next((x for x in reversed(records[:r['sequence']]) if x['url'] == r['url']
                         and x['status'] == 200), None) if r['status'] == 304 else r
        capped += int(bool(original and next_link(original['headers']))
                      and 'page=' + str(config['max_pages']) in r['url'])
    prospective = [r for r in seen.values() if not r["bootstrap"] and not r["event_predates_collection"]]
    summary = dict(schema_version=1, repo=config["repo"], started_at=config["started_at"],
                   last_response_at=records[-1]["received_at"] if records else None,
                   requests=len(records), polls=len({r['poll'] for r in records}),
                   normalized_unique_events=len(seen), bootstrap_events=sum(r['bootstrap'] for r in seen.values()),
                   observed_post_start_events=len(prospective),
                   prospective_receipt_lags_seconds=[r['event_to_receipt_seconds'] for r in prospective],
                   failed_requests=len(bad), pagination_capped_responses=capped,
                   revised_identity_observations=revisions, skipped_observations=skipped,
                   timeline_unique_events=len(timeline_ids), repository_unique_events=len(repository_ids),
                   sampled_endpoint_overlap=len(timeline_ids & repository_ids),
                   negative_clock_lags=sum(r['event_to_receipt_seconds'] < 0 for r in seen.values()),
                   inter_request_clock_regressions=sum(stamp(r['started_at']) < stamp(records[i-1]['received_at'])
                                                       for i, r in enumerate(records) if i),
                   complete_case_registry=False, forecasting_validation=False, limitations=LIMITATIONS,
                   final_chain_sha256=records[-1]['chain_sha256'] if records else '0' * 64)
    write_json(out / "clock_report.json", summary)
    return summary


def run(args):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", args.repo):
        raise ValueError("Use a public OWNER/REPO name")
    if not 1 <= args.polls <= 30 or not 1 <= args.max_pages <= 10 or args.interval < 60:
        raise ValueError("Bound polls to 1..30, max-pages to 1..10, interval >=60 seconds")
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    # Exclusive lock prevents two writers from creating competing first-receipt histories.
    lock = out / ".collector.lock"
    with lock.open("x"):
        pass
    try:
        path = out / "collection.json"
        settings = dict(repo=args.repo, max_pages=args.max_pages, api_version=API_VERSION,
                        timeline_sample_size=2, source_sha256=sha(Path(__file__).read_bytes()), schema_version=2)
        if path.exists():
            config = json.loads(path.read_text())
            if any(config[k] != v for k, v in settings.items()):
                raise ValueError("Collection settings/source changed; start a new evidence directory")
        else:
            if any(out.iterdir()) and set(p.name for p in out.iterdir()) != {lock.name}:
                raise ValueError("New collection directory is not empty")
            config = dict(**settings, started_at=utc_now(), limitations=LIMITATIONS)
            write_json(path, config); (out / "responses").mkdir()
            (out / 'collector_source.py').write_bytes(Path(__file__).read_bytes())
        records = load_journal(out)
        targets = []
        if records:
            targets = sorted({r['issue'] for r in records if r['kind'] == 'timeline'})
        for step in range(args.polls):
            # On resume, respect the most recent request's server polling directive.
            if records:
                remaining = cooldown_seconds(records, args.interval)
                if remaining > 0:
                    time.sleep(remaining)
            poll = max((r['poll'] for r in records), default=-1) + 1
            endpoints = [(f"{BASE}/repos/{args.repo}/issues/events?per_page=100&page=1", 'repository', None)]
            # Sample two non-PR issues from the bootstrap repository response, and keep fixed thereafter.
            index = 0
            while index < len(endpoints):
                url, kind, issue = endpoints[index]; index += 1
                for page in range(1, args.max_pages + 1):
                    record = request_once(out, url, args.repo, records, poll, kind, issue)
                    if record['status'] not in (200, 304) or record['error']:
                        normalize(out, records, config)
                        raise RuntimeError(f"Collection stopped on recorded HTTP/transport failure ({record['status']})")
                    if record['headers'].get('x-ratelimit-remaining') == '0':
                        normalize(out, records, config)
                        raise RuntimeError('Recorded primary quota exhausted; stopped before another request')
                    rows = payload(out, record, records)
                    if kind == 'repository' and not targets:
                        targets = sorted({e['issue']['number'] for e in rows
                                          if e.get('issue') and 'pull_request' not in e['issue']})[:2]
                        endpoints.extend((f"{BASE}/repos/{args.repo}/issues/{n}/timeline?per_page=100&page=1", 'timeline', n)
                                         for n in targets)
                    previous = next((r for r in reversed(records[:-1]) if r['url'] == url and r['status'] == 200), None)
                    links = previous['headers'] if record['status'] == 304 and previous else record['headers']
                    url = next_link(links)
                    if not url:
                        break
                # Existing targets need to be scheduled on every resumed/subsequent poll.
                if kind == 'repository' and not any(e[1] == 'timeline' for e in endpoints):
                    endpoints.extend((f"{BASE}/repos/{args.repo}/issues/{n}/timeline?per_page=100&page=1", 'timeline', n)
                                     for n in targets)
            summary = normalize(out, records, config)
            print(json.dumps({k: summary[k] for k in ['polls', 'requests', 'normalized_unique_events',
                                                     'observed_post_start_events', 'failed_requests']}), flush=True)
    finally:
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', default='python/cpython')
    parser.add_argument('--out', required=True)
    parser.add_argument('--polls', type=int, default=3)
    parser.add_argument('--max-pages', type=int, default=2)
    parser.add_argument('--interval', type=float, default=60)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if args.verify_only:
        out = Path(args.out).resolve()
        records = load_journal(out)
        if not records:
            raise ValueError('Empty receipt journal')
        config = json.loads((out / 'collection.json').read_text())
        # Reconstruct in a temporary tree so verification cannot repair damaged outputs.
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            temp = Path(folder)
            (temp / 'responses').symlink_to(out / 'responses', target_is_directory=True)
            expected = normalize(temp, records, config)
            if expected != json.loads((out / 'clock_report.json').read_text()):
                raise ValueError('Derived clock report or trailing journal records differ')
            if (temp / 'event_receipts.csv').read_bytes() != (out / 'event_receipts.csv').read_bytes():
                raise ValueError('Derived first-receipt table differs')
        print(json.dumps(dict(all_checks_passed=True, requests=len(records),
                              final_chain_sha256=expected['final_chain_sha256']), indent=2))
    else:
        run(args)


if __name__ == '__main__':
    main()
