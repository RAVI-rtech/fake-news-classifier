"""Streamlit interface for the fake news classifier."""
from html import escape

import streamlit as st

from classifier import NewsClassifier, Result

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

EXAMPLES = {
    "Formal report": (
        "The finance ministry said on Tuesday that the government would present the "
        "revised budget to parliament next month. A ministry spokesman told reporters "
        "that officials were still reviewing spending proposals from several departments, "
        "and a statement with further details is expected on Friday."
    ),
    "Clickbait post": (
        "BREAKING: You won't believe what this senator just did! Watch the shocking "
        "video that the mainstream media doesn't want you to see. This is really getting "
        "out of hand, America. Share this before they take it down! Featured image via screenshot."
    ),
}

VERDICTS = {
    "real": ("Reads like a real news report", "Its wording is close to the genuine articles the model learned from."),
    "fake": ("Reads like fake news", "Its wording is close to the fabricated articles the model learned from."),
    "unsure": ("Not clear either way", "The text mixes signals from both groups. Check it against other sources."),
    "insufficient": ("Not enough to judge", "The model recognised too few words. Paste a longer passage in English."),
}

st.html("""
<style>
  .block-container {max-width: 820px; padding-top: 3.5rem;}
  .masthead {border-bottom: 3px double #14213D; padding-bottom: .9rem;}
  .masthead h1 {font-family: Newsreader, serif; margin: 0; padding: 0; font-size: 2.5rem; line-height: 1.15; color: #14213D;}
  .masthead p {margin: .4rem 0 0; color: #4A5572;}
  .verdict {border-left: 8px solid var(--tone); background: #fff; padding: 1.1rem 1.4rem;}
  .verdict h2 {font-family: Newsreader, serif; margin: 0; padding: 0; color: var(--tone); font-size: 1.75rem;}
  .verdict p {margin: .3rem 0 1.1rem; color: #14213D;}
  .scale {position: relative; height: 10px; border-radius: 5px;
          background: linear-gradient(90deg,#B3362B 0 35%,#C9CFDB 35% 65%,#1D7353 65% 100%);}
  .scale i {position: absolute; top: -5px; width: 4px; height: 20px; margin-left: -2px; background: #14213D;}
  .ends {display: flex; justify-content: space-between; font-size: .85rem; color: #4A5572; margin-top: .45rem;}
  .proof {background: #fff; border: 1px solid #D5DAE5; padding: 1.2rem 1.4rem; line-height: 2;
          white-space: pre-wrap; overflow-wrap: anywhere; max-height: 24rem; overflow-y: auto; color: #14213D;}
  .proof mark {color: inherit; padding: 0; background: transparent;}
  .proof .real {background: rgba(29,115,83,var(--a)); border-bottom: 2px solid #1D7353;}
  .proof .fake {background: rgba(179,54,43,var(--a)); border-bottom: 2px dashed #B3362B;}
  .proof .skip {color: #8B93A7; text-decoration: line-through;}
  .term {display: grid; grid-template-columns: 9.5rem 1fr; gap: .6rem; align-items: center; margin: .35rem 0;}
  .term b {height: 10px; display: block; border-radius: 0 3px 3px 0;}
</style>
""")


@st.cache_resource(show_spinner="Loading the model...")
def load_classifier() -> NewsClassifier:
    return NewsClassifier()


def verdict_card(result: Result) -> str:
    title, note = VERDICTS[result.verdict]
    tone = {"real": "#1D7353", "fake": "#B3362B"}.get(result.verdict, "#5B6478")
    scale = ""
    if result.verdict != "insufficient":
        pct = result.p_real * 100
        # Never show a flat 0% or 100%: the model is not that certain.
        shown = min(max(pct, 0.1), 99.9)
        scale = (
            f'<div class="scale" role="img" aria-label="{shown:.0f}% towards real">'
            f'<i style="left:{pct:.1f}%"></i></div>'
            f'<div class="ends"><span>Fake {100 - shown:.1f}%</span><span>Real {shown:.1f}%</span></div>'
        )
    return f'<div class="verdict" style="--tone:{tone}"><h2>{title}</h2><p>{note}</p>{scale}</div>'


def marked_text(clf: NewsClassifier, text: str, result: Result) -> str:
    strongest = max((abs(v) for v in result.contributions.values()), default=0) or 1
    parts = []
    for chunk, weight in clf.word_weights(text, result.contributions):
        safe = escape(chunk)
        if weight is None:
            parts.append(f'<span class="skip" title="Dateline, ignored by the model">{safe}</span>')
        elif weight:
            side = "real" if weight > 0 else "fake"
            alpha = 0.08 + 0.3 * abs(weight) / strongest
            parts.append(f'<mark class="{side}" style="--a:{alpha:.2f}" title="Leans {side}">{safe}</mark>')
        else:
            parts.append(safe)
    return f'<div class="proof">{"".join(parts)}</div>'


def term_bars(terms: list[tuple[str, float]], colour: str, strongest: float) -> str:
    if not terms:
        return "<p>No terms on this side.</p>"
    return "".join(
        f'<div class="term"><span>{escape(term)}</span>'
        f'<b style="width:{max(abs(value) / strongest * 100, 3):.0f}%;background:{colour}"></b></div>'
        for term, value in terms
    )


def use_example(name: str) -> None:
    st.session_state.article = EXAMPLES[name]
    st.session_state.analyzed = EXAMPLES[name]


def clear() -> None:
    st.session_state.article = ""
    st.session_state.analyzed = ""


clf = load_classifier()

st.html(
    '<div class="masthead"><h1>Fake News Detector</h1>'
    "<p>Checks how an English news article is written and shows which words drove the result. "
    "It does not verify facts.</p></div>"
)

check_tab, about_tab = st.tabs(["Check an article", "How it works"])

with check_tab:
    text = st.text_area(
        "Article text", key="article", height=220,
        placeholder="Paste a headline and a few paragraphs. Longer text gives a better reading.",
    )
    left, right = st.columns([3, 1])
    if left.button("Analyze article", type="primary"):
        st.session_state.analyzed = text
        if not text.strip():
            st.warning("Paste some article text first.")
    right.button("Clear", on_click=clear, width="stretch")

    st.caption("Or try a made-up example")
    for column, name in zip(st.columns(len(EXAMPLES)), EXAMPLES):
        column.button(name, on_click=use_example, args=(name,), width="stretch")

    analyzed = st.session_state.get("analyzed", "")
    # Hide the old result once the text has been edited.
    if analyzed.strip() and analyzed == text:
        result = clf.analyze(analyzed)
        st.html(verdict_card(result))

        if result.verdict != "insufficient":
            st.subheader("Your text, marked up")
            st.caption("Green with a solid underline leans real. Red with a dashed underline leans fake. Darker is stronger.")
            st.html(marked_text(clf, analyzed, result))

            st.subheader("Strongest terms")
            ranked = sorted(result.contributions.items(), key=lambda kv: kv[1])
            fake = [kv for kv in ranked if kv[1] < 0][:6]
            real = [kv for kv in reversed(ranked) if kv[1] > 0][:6]
            strongest = max(abs(v) for _, v in ranked) or 1
            fake_col, real_col = st.columns(2)
            with fake_col:
                st.markdown("**Towards fake**")
                st.html(term_bars(fake, "#B3362B", strongest))
            with real_col:
                st.markdown("**Towards real**")
                st.html(term_bars(real, "#1D7353", strongest))
            st.caption(
                f"The model recognised {result.known_terms} words and phrases. "
                "Terms are shown in their dictionary form."
            )

with about_tab:
    st.subheader("Method")
    st.markdown(
        "1. **Clean** the text: remove links, punctuation and common words, then reduce words to their base form.\n"
        "2. **Convert** it to TF-IDF scores over 5,000 words and two-word phrases.\n"
        "3. **Classify** with logistic regression, which gives each term a weight towards real or fake."
    )
    st.subheader("Test results")
    st.markdown("Measured on 8,980 articles held out from the same dataset (80/20 split).")
    a, b = st.columns(2)
    a.metric("Logistic regression (used here)", "98.35%")
    b.metric("Naive Bayes (baseline)", "94.34%")
    st.table({"": ["Actually fake", "Actually real"], "Predicted fake": [4597, 49], "Predicted real": [99, 4235]})
    st.subheader("Limitations")
    st.markdown(
        "- The model learns **writing style**, not truth. A false claim written like a wire report can score as real.\n"
        "- Words such as *said*, weekday names and *Reuters* push strongly towards real, "
        "because of how the training articles were written.\n"
        "- The 98% figure applies to this dataset. Expect lower accuracy on other publishers, topics, countries and years.\n"
        "- Training removed the headline from many real articles but not from fake ones, "
        "so the test accuracy is likely optimistic.\n"
        "- Only English is supported."
    )
