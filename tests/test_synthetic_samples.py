import re

from src.synthetic_check import load_samples, score_samples
from src.train_model import build_pipeline

ALLOWED_CATEGORIES = {
    "credential_phishing",
    "classic_spam",
    "legit_plain",
    "legit_with_link",
    "legit_security_notice",
    "french",
}
RESERVED_SUFFIXES = ("example.com", "example.net", "example.org")


def test_samples_are_well_formed():
    samples = load_samples()
    ids = [s["id"] for s in samples]
    assert len(ids) == len(set(ids))
    for s in samples:
        assert set(s) == {"id", "category", "label", "subject", "body"}
        assert s["label"] in (0, 1)
        assert s["category"] in ALLOWED_CATEGORIES


def test_samples_only_use_reserved_domains():
    for s in load_samples():
        for host in re.findall(r"https?://([^/\s]+)", s["body"]):
            assert host.lower().endswith(RESERVED_SUFFIXES), f"{s['id']}: {host}"


def test_score_samples_returns_expected_columns():
    texts = ["win free money now", "cheap pills offer", "meeting agenda tomorrow", "please review report"] * 3
    labels = [1, 1, 0, 0] * 3
    pipeline = build_pipeline().set_params(tfidf__min_df=1).fit(texts, labels)
    out = score_samples(pipeline, load_samples())
    assert list(out.columns) == ["id", "category", "expected", "score", "predicted"]
    assert out["score"].between(0, 1).all()