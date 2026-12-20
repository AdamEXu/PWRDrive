import json

import pytest

from pwrdrive.learned_driving.human_data import download as d


def match(event, number, level="qm"):
    return {
        "key": f"{event}_{level}{number}",
        "comp_level": level,
        "set_number": 1,
        "match_number": number,
        "alliances": {},
        "winning_alliance": "",
    }


class FakeTBA:
    def __init__(self, zebra=("2022aa_qm3",), scripted=None):
        self.calls = []
        self.scripted = scripted or {}
        events = [
            {"key": k, "year": 2022, "name": k, "event_type_string": "Offseason"}
            for k in ("2022aa", "2022bb", "2022cc")
        ]
        self.answers = {"/events/2022": events, "/event/2022cc/matches": []}
        for event in ("2022aa", "2022bb"):
            matches = [match(event, n) for n in range(1, 6)]
            self.answers[f"/event/{event}/matches"] = matches
            for m in matches:
                data = {"key": m["key"]} if m["key"] in zebra else None
                self.answers[d.zebra_path(m["key"])] = data

    def __call__(self, path, etag):
        self.calls.append((path, etag))
        if self.scripted.get(path):
            result = self.scripted[path].pop(0)
            if isinstance(result, Exception):
                raise result
            return result
        if etag:
            return 304, b"", None, 0.0
        return 200, json.dumps(self.answers[path]).encode(), f"tag:{path}", 0.0


def client(root, tba, **kw):
    return d.Client(d.Store(root), tba, sleep=lambda s: None, **kw)


def test_probes_are_spread_in_playing_order():
    matches = [match("e", 1, "f"), *(match("e", n) for n in range(20, 0, -1))]
    assert d.probe_keys(matches, 3) == ["e_qm1", "e_qm11", "e_f1"]
    assert len(d.probe_keys(matches, 50)) == 21


def test_hit_events_are_fetched_in_full_and_others_only_probed(tmp_path):
    tba = FakeTBA()
    summary, metadata = d.download_year(client(tmp_path, tba), 2022, probes=3, workers=2)
    asked = {p for p, _ in tba.calls}
    assert {d.zebra_path(f"2022aa_qm{n}") for n in range(1, 6)} <= asked
    assert d.zebra_path("2022bb_qm2") not in asked
    assert [m["key"] for m in metadata] == ["2022aa_qm3"]
    assert metadata[0]["winning_alliance"] is None
    assert summary["events_with_zebra"]["2022aa"]["with_zebra"] == 1
    assert summary["events_without_matches"] == ["2022cc"]


def test_resume_asks_only_for_what_is_missing(tmp_path):
    first = client(tmp_path, FakeTBA())
    d.download_year(first, 2022, probes=3, workers=2)
    first.store.file(d.zebra_path("2022aa_qm3")).unlink()
    with first.store.log_path.open("a") as f:
        f.write('{"path": "/match/cut-off')

    tba = FakeTBA()
    summary, _ = d.download_year(client(tmp_path, tba), 2022, probes=3, workers=2)
    assert tba.calls == [(d.zebra_path("2022aa_qm3"), None)]
    assert summary["matches_with_zebra"] == 1
    tba = FakeTBA()
    d.download_year(client(tmp_path, tba), 2022, probes=3, workers=2)
    assert tba.calls == []


def test_refresh_revalidates_once_and_keeps_unchanged_data(tmp_path):
    d.download_year(client(tmp_path, FakeTBA()), 2022, probes=3, workers=2)
    tba = FakeTBA()
    again = client(tmp_path, tba, refresh=True)
    summary, _ = d.download_year(again, 2022, probes=3, workers=2)
    assert all(etag == f"tag:{path}" for path, etag in tba.calls)
    assert len(tba.calls) == len(set(tba.calls))
    assert summary["matches_with_zebra"] == 1


def test_retries_rate_limits_server_errors_and_truncated_bodies(tmp_path):
    path = d.zebra_path("2022aa_qm3")
    script = [(429, b"", None, 0.01), (503, b"", None, 0.0), TimeoutError(), (200, b'{"a', "t", 0)]
    c = client(tmp_path, FakeTBA(scripted={path: script}))
    assert c.get(path) == {"key": "2022aa_qm3"}
    assert c.requests == 5 and not c.failed


def test_a_lasting_failure_is_reported_and_retried_on_the_next_run(tmp_path):
    path = d.zebra_path("2022aa_qm3")
    c = client(tmp_path, FakeTBA(scripted={path: [(500, b"", None, 0.0)] * 2}), attempts=2)
    assert c.get_many([path], 1) == {path: None}
    assert c.failed == {path: "HTTP 500"}
    assert client(tmp_path, FakeTBA()).get(path) == {"key": "2022aa_qm3"}


def test_a_refused_key_stops_the_run(tmp_path):
    c = client(tmp_path, FakeTBA(scripted={"/events/2022": [(401, b"", None, 0.0)]}))
    with pytest.raises(d.AuthError):
        d.download_year(c, 2022, probes=3, workers=1)
