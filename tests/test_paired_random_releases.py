import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from paired_random_releases import stats


def test_catch_on_second_command_and_remaining_time():
    trials=[(True,20,1),(True,22,2),(True,44,3),(False,210,11)]
    rows=[{"expanded":{"caught":ok,"event_ms":ms,"decisions":k}} for ok,ms,k in trials]
    r=stats(rows,"expanded")
    assert r["caught"]==3 and r["reached_second"]==3 and r["total"]==4
    assert [r[k] for k in ("caught_on_first","caught_on_second","caught_later")]==[1,1,1]
    assert r["landing_ms_median"]==210 and r["interval95"][0]<.75<r["interval95"][1]
