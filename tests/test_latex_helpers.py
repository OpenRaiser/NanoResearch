from nanoresearch.agents.writing._latex_helpers import _sanitize_prose_line


def test_literal_environments_preserve_latex_examples():
    example = r"\section{A&B}"
    for environment in ("verbatim", "lstlisting", "minted"):
        assert _sanitize_prose_line(example, [environment]) == example

    assert _sanitize_prose_line(example, []) == r"\section{A\&B}"
    assert _sanitize_prose_line(r"\caption{A&B}", ["table"]) == r"\caption{A\&B}"
