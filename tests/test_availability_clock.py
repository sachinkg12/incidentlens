"""Offline adversarial tests; no network or publication-delay claims."""
import argparse
import json
from pathlib import Path

import pandas as pd
import pytest
from incidentlens import availability as c


def event(i=1, number=42, created='2026-01-01T00:00:00Z', kind='closed', pr=False):
    issue = dict(number=number)
    if pr:
        issue['pull_request'] = {}
    return dict(id=i, event=kind, created_at=created, issue=issue)


class Response:
    def __init__(self, body, headers=None, status=200):
        self.code = status; self.headers = headers or {}; self.body = body
    def geturl(self):
        return 'https://api.github.com/repos/owner/repo/issues/events'
    def read(self, limit):
        return self.body[:limit]
    def __enter__(self):
        return self
    def __exit__(self, *_):
        return False


@pytest.fixture
def collection(tmp_path, monkeypatch):
    out = tmp_path/'capture'; out.mkdir(); (out/'responses').mkdir()
    config = dict(repo='owner/repo', started_at='2026-01-02T00:00:00Z', max_pages=1)
    c.write_json(out/'collection.json',config)
    pending = []
    class Opener:
        def open(self,*args,**kwargs):
            return pending.pop(0)
    monkeypatch.setattr(c,'build_opener',lambda *_:Opener())
    clock = iter(['2026-01-02T00:00:01Z','2026-01-02T00:00:02Z',
                  '2026-01-02T00:01:01Z','2026-01-02T00:01:02Z',
                  '2026-01-02T00:02:01Z','2026-01-02T00:02:02Z'])
    monkeypatch.setattr(c,'utc_now',lambda:next(clock))
    records = []
    def append(rows, poll=0, kind='repository', issue=None, headers=None, status=200):
        pending.append(Response(json.dumps(rows).encode() if rows is not None else b'',headers,status))
        return c.request_once(out,'https://api.github.com/repos/owner/repo/issues/events?per_page=100&page=1',
                              'owner/repo',records,poll,kind,issue)
    return out,config,records,append


def test_first_receipt_deduplicates_and_distinguishes_bootstrap(collection):
    out,config,records,append = collection
    append([event(),event(2,pr=True),dict(id=3,event='cross-referenced')])
    append([event(),event(4,created='2026-01-02T00:00:30Z'),
            event(5,created='2025-12-01T00:00:00Z')],poll=1)
    report = c.normalize(out,records,config)
    rows = pd.read_csv(out/'event_receipts.csv')
    assert len(rows) == 3
    assert rows.iloc[0].available_at == '2026-01-02T00:00:02Z'
    assert report['observed_post_start_events'] == 1
    assert report['prospective_receipt_lags_seconds'] == [32.]
    assert report['bootstrap_events'] == 1 and not report['complete_case_registry']
    assert report['skipped_observations']['pull_request'] == 1
    assert report['skipped_observations']['missing_id_created_at_or_issue'] == 1
    assert c.load_journal(out) == records


def test_timeline_namespace_and_overlap_do_not_invent_new_receipts(collection):
    out,config,records,append = collection
    append([event()])
    append([event(),event(kind='commented')],poll=1,kind='timeline',issue=42)
    report = c.normalize(out,records,config)
    rows = pd.read_csv(out/'event_receipts.csv')
    assert len(rows) == 2 and report['sampled_endpoint_overlap'] == 1
    assert rows.iloc[0].available_at == '2026-01-02T00:00:02Z'


def test_conditional_poll_preserves_cap_and_first_seen(collection):
    out,config,records,append = collection
    headers = {'ETag':'x','Link':'<https://api.github.com/repositories/7/issues/events?page=2>; rel="next"'}
    append([event()],headers=headers)
    second = append(None,poll=1,status=304)
    assert c.payload(out,second,records)[0]['id'] == 1
    report = c.normalize(out,records,config)
    assert report['normalized_unique_events'] == 1
    assert report['pagination_capped_responses'] == 2
    assert report['observed_post_start_events'] == 0


def test_304_without_prior_body_fails(collection):
    out,config,records,append = collection
    response = append(None,status=304)
    with pytest.raises(ValueError,match='no verified prior'):
        c.payload(out,response,records)


def test_failure_is_recorded_and_never_treated_as_empty_success(collection):
    out,config,records,append = collection
    append(dict(message='rate limited'),status=403,headers={'Retry-After':'120'})
    report = c.normalize(out,records,config)
    assert report['failed_requests'] == 1 and report['normalized_unique_events'] == 0
    assert records[0]['headers']['retry-after'] == '120'


def test_negative_lag_flagged_instead_of_clamped_or_retimed(collection):
    out,config,records,append = collection
    append([event(created='2026-01-02T00:00:10Z')])
    report = c.normalize(out,records,config)
    assert report['negative_clock_lags'] == 1
    assert pd.read_csv(out/'event_receipts.csv').iloc[0].event_to_receipt_seconds == -8


@pytest.mark.parametrize('attack',['body','metadata','chain','remove_first','broken_line'])
def test_journal_and_metadata_tampering_rejected(collection,attack):
    out,config,records,append = collection
    append([event()]); append([event(2)],poll=1)
    path = out/'requests.jsonl'
    if attack == 'body':
        (out/records[0]['body_file']).write_text('[]')
    elif attack == 'metadata':
        config['started_at']='2020-01-01T00:00:00Z'; c.write_json(out/'collection.json',config)
    elif attack == 'chain':
        rows = path.read_text().splitlines(); item=json.loads(rows[0]); item['received_at']='2026-01-02T00:00:03Z'
        rows[0]=json.dumps(item); path.write_text('\n'.join(rows)+'\n')
    elif attack == 'remove_first':
        path.write_text(path.read_text().splitlines()[1]+'\n')
    else:
        path.write_text(path.read_text()+'{"incomplete":')
    with pytest.raises((ValueError,KeyError)):
        c.load_journal(out)


@pytest.mark.parametrize('url', ['https://evil.example/repos/owner/repo/issues/events',
    'http://api.github.com/repos/owner/repo/issues/events', 'https://api.github.com/repos/other/repo/issues/events'])
def test_pagination_and_redirects_cannot_escape_allowlist(url):
    with pytest.raises(ValueError):
        c.safe_url(url,'owner/repo')


def test_canonical_numeric_repository_links_supported():
    url='https://api.github.com/repositories/81598961/issues/events?per_page=100&page=2'
    assert c.safe_url(url,'owner/repo') == url


def test_verify_detects_derived_report_and_trailing_record_deletion(collection,monkeypatch):
    out,config,records,append = collection
    append([event()]); append([event(2)],poll=1)
    c.normalize(out,records,config)
    monkeypatch.setattr('sys.argv',['collector','--out',str(out),'--verify-only'])
    c.main()
    (out/'requests.jsonl').write_text((out/'requests.jsonl').read_text().splitlines()[0]+'\n')
    with pytest.raises(ValueError,match='Derived clock report'):
        c.main()


def test_two_writers_and_changed_settings_fail_closed(tmp_path):
    out=tmp_path/'locked'; out.mkdir(); (out/'.collector.lock').write_text('')
    args=argparse.Namespace(repo='owner/repo',polls=1,max_pages=1,interval=60,out=str(out))
    with pytest.raises(FileExistsError):
        c.run(args)
    (out/'.collector.lock').unlink(); c.write_json(out/'collection.json',{'repo':'different'})
    with pytest.raises((KeyError,ValueError)):
        c.run(args)


@pytest.mark.parametrize('headers,expected', [
    ({'Retry-After':'120'},120),
    ({'Retry-After':'Fri, 02 Jan 2026 00:03:02 GMT'},180),
    ({'X-RateLimit-Remaining':'0','X-RateLimit-Reset':'1767312302'},300),
    ({'X-Poll-Interval':'90'},90)])
def test_rate_and_poll_cooldowns_survive_restart(collection,headers,expected):
    out,config,records,append = collection
    append([event()],headers=headers)
    assert c.cooldown_seconds(records,60,now=c.stamp('2026-01-02T00:00:02Z')) == expected


def test_large_page_cycles_cannot_forget_server_polling_limit():
    records=[dict(headers={'x-poll-interval':'300'},status=200,received_at='2026-01-02T00:00:02Z')]
    records.extend(dict(headers={},status=200,received_at='2026-01-02T00:00:02Z') for _ in range(30))
    assert c.cooldown_seconds(records,60,now=c.stamp('2026-01-02T00:00:02Z')) == 300
