import pytest

from classifier import NewsClassifier


@pytest.fixture(scope="module")
def clf():
    return NewsClassifier()


def test_formal_report_scores_real(clf):
    text = ("The finance ministry said on Tuesday it would present the budget to parliament, "
            "a spokesman told reporters in a statement.")
    assert clf.analyze(text).verdict == "real"


def test_clickbait_scores_fake(clf):
    text = "BREAKING: You won't believe what Hillary just did! Watch the shocking video here."
    assert clf.analyze(text).verdict == "fake"


@pytest.mark.parametrize("text", ["", "Hello", "zzzz qqqq", "12345 !!!"])
def test_too_little_text_gets_no_verdict(clf, text):
    assert clf.analyze(text).verdict == "insufficient"


def test_markup_keeps_original_text(clf):
    text = "DELHI (Reuters) - Officials said on Monday,\n\n<b>talks</b> would resume."
    result = clf.analyze(text)
    assert "".join(chunk for chunk, _ in clf.word_weights(text, result.contributions)) == text
