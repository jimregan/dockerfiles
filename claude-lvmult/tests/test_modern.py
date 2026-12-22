from librivox_mult.modern import modernise


def test_closed_list_only():
    assert modernise("Good-bye, till to-morrow. To-night!") == "Goodbye, till tomorrow. Tonight!"
    assert modernise("an old-fashioned, blood-stained un-dead") == "an old-fashioned, blood-stained un-dead"
    assert modernise("TO-DAY") == "TODAY"
