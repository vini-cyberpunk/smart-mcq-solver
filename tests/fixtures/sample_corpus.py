"""Offline deterministic fixtures for unit and integration tests."""

from __future__ import annotations

import httpx

from mcq_rag.schemas import Document, MCQQuestion


def make_sample_documents() -> list[Document]:
    return [
        Document(
            doc_id="wiki_101",
            title="Martin Heidegger",
            url="https://en.wikipedia.org/wiki/Martin_Heidegger",
            text=(
                "Martin Heidegger was a German philosopher known for Being and Time. "
                "According to Martin Heidegger, humans do not exist inside time as an external container; "
                "rather, human existence is fundamentally temporal, so Dasein is time itself. "
                "The relationship to the past is a present awareness of having been, and the future "
                "involves projecting ahead toward possibilities and engagements."
            ),
        ),
        Document(
            doc_id="wiki_102",
            title="Light-ion fusion",
            url="https://en.wikipedia.org/wiki/Light-ion_fusion",
            text=(
                "Accelerator-based light-ion fusion uses particle accelerators to give light ions "
                "enough kinetic energy to overcome the Coulomb barrier and induce fusion reactions. "
                "A simple tabletop apparatus requires only a vacuum tube, two electrodes, and a "
                "high-voltage transformer, with neutron production observable near 10 kV."
            ),
        ),
        Document(
            doc_id="wiki_103",
            title="Extinction (astronomy)",
            url="https://en.wikipedia.org/wiki/Extinction_(astronomy)",
            text=(
                "In astrophysics, interstellar reddening is a phenomenon associated with light-matter "
                "interactions in which dust scatters shorter blue wavelengths more strongly than longer "
                "red wavelengths, shifting the apparent spectrum without a Doppler velocity shift. "
                "Unlike cosmological redshift, reddening arises from dust absorption and scattering."
            ),
        ),
        Document(
            doc_id="wiki_104",
            title="CEERS-93316",
            url="https://en.wikipedia.org/wiki/CEERS-93316",
            text=(
                "CEERS-93316 is a candidate high-redshift galaxy observed by the James Webb Space Telescope. "
                "Initial photometric estimates placed CEERS-93316 at approximately z = 16.7, corresponding "
                "to roughly 235.8 million years after the Big Bang (later spectroscopic analysis revised it to z = 4.9)."
            ),
        ),
    ]


def make_sample_questions() -> list[MCQQuestion]:
    return [
        MCQQuestion(
            question_id="1",
            prompt="Pick the best possible answer: What is Martin Heidegger's view on the relationship between time and human existence? among the listed options.",
            clean_prompt="What is Martin Heidegger's view on the relationship between time and human existence?",
            options={
                "A": "Humans exist inside an infinite linear container of time.",
                "B": "Humans do not exist inside time, they are time; past is having-been and future is possibility.",
                "C": "Time has no effect on human consciousness or existence.",
                "D": "Human existence is strictly cyclical and predetermined.",
                "E": "Time is an illusion controlled externally.",
            },
            answer="B",
            canonical_id="C000",
        ),
        MCQQuestion(
            question_id="2",
            prompt="What is accelerator-based light-ion fusion?",
            clean_prompt="What is accelerator-based light-ion fusion?",
            options={
                "A": "A technique using particle accelerators for light-ion fusion observable near 10 kV with a vacuum tube and electrodes.",
                "B": "A heavy-ion fusion technique requiring complex superconducting arrays at 10 kV.",
                "C": "A light-ion fusion process impossible below 100 kV.",
                "D": "A heavy-ion fission process using 100 kV.",
                "E": "A chemical combustion reaction at room temperature.",
            },
            answer="A",
            canonical_id="C001",
        ),
        MCQQuestion(
            question_id="3",
            prompt="What is the estimated photometric redshift of CEERS-93316 observed by JWST?",
            clean_prompt="What is the estimated photometric redshift of CEERS-93316 observed by JWST?",
            options={
                "A": "Approximately z = 6.0, 1 billion years after the Big Bang.",
                "B": "Approximately z = 16.7, corresponding to 235.8 million years after the Big Bang.",
                "C": "Approximately z = 3.0, 5 billion years after the Big Bang.",
                "D": "Approximately z = 10.0, 13 billion years after the Big Bang.",
                "E": "Approximately z = 1.2, 7 billion years after the Big Bang.",
            },
            answer="B",
            canonical_id="C002",
        ),
    ]


def make_mock_wikipedia_transport() -> httpx.MockTransport:
    """Create deterministic MediaWiki API mock transport simulating search + 429 retry + extracts."""
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        params = dict(request.url.params)
        if calls["count"] == 1:
            return httpx.Response(429, text="rate limited")
        if params.get("list") == "search":
            q = params.get("srsearch", "").lower()
            if "ceers" in q:
                hits = [{"title": "CEERS-93316"}]
            elif "heidegger" in q:
                hits = [{"title": "Martin Heidegger"}]
            else:
                hits = []
            return httpx.Response(200, json={"query": {"search": hits}})
        if params.get("prop") == "extracts|info":
            titles = params.get("titles", "").split("|")
            pages = {}
            for idx, title in enumerate(titles, start=100):
                pages[str(idx)] = {
                    "pageid": idx,
                    "title": title,
                    "fullurl": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
                    "extract": f"{title} is an encyclopedic test article [1] about {title.lower()}.",
                }
            return httpx.Response(200, json={"query": {"pages": pages}})
        return httpx.Response(400, json={"error": "unexpected_params"})

    return httpx.MockTransport(handler)
