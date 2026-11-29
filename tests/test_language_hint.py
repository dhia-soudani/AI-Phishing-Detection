from src.language_hint import (
    LANGUAGE_NAMES_FR,
    STOPWORDS,
    detect_language_hint,
    stopword_ratios,
    words_of,
)

THRESHOLDS = {"fr": 0.20, "es": 0.20, "de": 0.20}

FRENCH = (
    "Bonjour à tous, je vous écris pour vous informer que la réunion de la semaine prochaine est déplacée "
    "et que nous avons besoin de votre réponse avant la fin du mois."
)
SPANISH = (
    "Hola a todos, les escribo para informarles que la reunión de la próxima semana se ha movido y que "
    "necesitamos su respuesta antes del final del mes."
)
GERMAN = (
    "Hallo zusammen, ich schreibe Ihnen, um Sie zu informieren, dass die Besprechung der nächsten Woche "
    "verschoben wird und wir Ihre Antwort vor dem Ende des Monats brauchen."
)
ENGLISH = (
    "Hello everyone, I am writing to let you know that next week's meeting has been moved and that we "
    "need your answer before the end of the month. Please review the attached report."
)


def test_each_language_is_recognized():
    assert detect_language_hint(FRENCH, THRESHOLDS) == "fr"
    assert detect_language_hint(SPANISH, THRESHOLDS) == "es"
    assert detect_language_hint(GERMAN, THRESHOLDS) == "de"


def test_english_text_is_not_flagged():
    assert detect_language_hint(ENGLISH, THRESHOLDS) is None


def test_no_thresholds_means_no_detection():
    assert detect_language_hint(FRENCH, None) is None
    assert detect_language_hint(FRENCH, {}) is None


def test_empty_or_non_text_inputs_do_not_raise():
    for value in ("", "   ", None, 123):
        assert detect_language_hint(value, THRESHOLDS) is None
        assert set(stopword_ratios(value)) == set(STOPWORDS)


def test_links_and_numbers_do_not_count_as_words():
    assert words_of("Visit http://a.example.com/le/la/les 2024 now") == ["visit", "now"]


def test_ratios_are_shares_of_all_words():
    ratios = stopword_ratios("le chat et la souris")
    assert abs(ratios["fr"] - 3 / 5) < 1e-9
    assert ratios["de"] == 0.0


def test_threshold_is_inclusive_and_per_language():
    text = "le chat noir"  # fr : 1 mot-outil sur 3
    assert detect_language_hint(text, {"fr": 1 / 3}) == "fr"
    assert detect_language_hint(text, {"fr": 0.5}) is None


def test_a_few_foreign_words_inside_an_english_email_stay_below_the_threshold():
    mixed = ENGLISH + " Merci pour la réponse."
    assert detect_language_hint(mixed, THRESHOLDS) is None


def test_language_names_cover_every_supported_language():
    assert set(LANGUAGE_NAMES_FR) == set(STOPWORDS)
