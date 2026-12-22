from librivox_mult.pron import same_sound


def test_homophones_and_lexicon():
    assert same_sound("jamb", "jam")
    assert same_sound("eye", "i")
    assert same_sound("leiter-wagon", "lighter wagon")
    assert not same_sound("said", "spoke")
    assert not same_sound("he", "it")


def test_uk_us_spelling():
    from librivox_mult.pron import same_word
    assert same_word("colour", "color") and same_word("centre", "center") and same_word("realised", "realized")
    assert same_word("travelled", "traveled") and same_word("grey", "gray") and same_word("defence", "defense")
    assert not same_word("here", "her")
