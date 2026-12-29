"""Keep omissions visible when comparing old proposals to the maintained host."""

from scripts.refund_clarify_audit import run


def test_historical_controls_and_real_ledger_outcomes():
    report = run()
    assert report["cases"] == "098b4c87b6d7f6e196f6e5d69835c501a8ef78d43ded9def1e7a3318ee9d77cc"
    assert report["plans"]["old"] == dict(exact=137, hold=84, wrong=93, defer=53)
    assert report["plans"]["current"] == dict(exact=159, hold=129, defer=79)
    assert report["steps"] == dict(review=125, read=28, manual=214)
