from src.diagnose_url_mismatches import (
    CAT_COLLISION,
    CAT_LOST,
    analyse_row,
    brand_hits,
    categorize_row,
    shape,
)


def test_identical_rows_have_no_category():
    assert categorize_row("http://a.example.com/x http://b.example.org/y") == {}


def test_trailing_question_mark_is_reported_by_character_only():
    categories = categorize_row("http://a.example.com/x?")
    assert list(categories) == ["extracteur coupe avant le caractère '?'"]


def test_link_embedded_in_longer_token_is_reported():
    categories = categorize_row("href=http://a.example.com/x")
    assert list(categories) == ["lien intégré dans un élément plus long (précédé de '=')"]


def test_duplicates_collapsed_by_normalization_are_not_real_losses():
    categories = categorize_row("http://a.example.com/x http://a.example.com/x)")
    assert dict(categories) == {CAT_COLLISION: 1}


def test_really_lost_link_is_reported_with_its_shape_only():
    categories, _, lost = analyse_row("http://`")
    assert dict(categories) == {CAT_LOST: 1}
    assert list(lost) == ["http://`"]


def test_shape_hides_letters_and_digits_but_keeps_the_scheme():
    assert shape("https://Secret.Example.com/page42?id=7") == "https://a.a.a/a0?a=0"
    assert shape("www.example.com/a") == "www.a.a/a"


def test_suffix_shapes_show_only_the_cut_part():
    _, suffixes, _ = analyse_row("http://a.example.com/x?abc)")
    assert list(suffixes) == [")"]


def test_brand_hits_name_the_brand_and_where_it_appears():
    text = "https://paypal.verify.example.net/ https://www.example.com/ https://secure-paypal.com/"
    assert brand_hits(text) == {"paypal (sous-domaine)": 1, "paypal (domaine principal)": 1}


def test_longest_matching_prefix_is_chosen_whatever_the_set_order():
    categories = categorize_row("http://a.example.com/p) http://a.example.com)")
    assert dict(categories) == {"extracteur coupe avant le caractère ')'": 2}
