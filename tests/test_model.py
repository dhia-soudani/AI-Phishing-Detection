import joblib

from src.train_model import build_pipeline


def _tiny_corpus():
    texts = [
        "win free money now click tok_url",
        "cheap pills special offer click tok_url",
        "urgent bank offer click here tok_url",
        "meeting agenda for tomorrow",
        "please review the attached report",
        "lunch with the team on friday",
    ]
    labels = [1, 1, 1, 0, 0, 0]
    return texts, labels


def test_pipeline_fits_and_predicts_binary_labels():
    texts, labels = _tiny_corpus()
    pipeline = build_pipeline().set_params(tfidf__min_df=1)
    pipeline.fit(texts, labels)
    predictions = pipeline.predict(["free money click tok_url", "agenda for the meeting"])
    assert set(predictions) <= {0, 1}
    assert pipeline.predict_proba(["anything"]).shape == (1, 2)


def test_pipeline_survives_save_and_load(tmp_path):
    texts, labels = _tiny_corpus()
    pipeline = build_pipeline().set_params(tfidf__min_df=1)
    pipeline.fit(texts, labels)
    path = tmp_path / "model.joblib"
    joblib.dump(pipeline, path)
    reloaded = joblib.load(path)
    assert list(reloaded.predict(texts)) == list(pipeline.predict(texts))