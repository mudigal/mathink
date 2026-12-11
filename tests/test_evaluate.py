from mathink.evaluate import summarize, to_markdown, to_terminal


def _make_records():
    """Two fake scored records for testing summarize()."""
    return [
        {"cer": 0.0, "edits": 0, "ref_len": 5, "cer_raw": 0.0,
         "exact": True, "norm_match": True, "sympy": True, "renders": True, "latency_s": 0.1},
        {"cer": 0.4, "edits": 2, "ref_len": 5, "cer_raw": 0.5,
         "exact": False, "norm_match": False, "sympy": False, "renders": True, "latency_s": 0.3},
    ]


def test_summarize_basic_fields():
    s = summarize(_make_records())
    assert s["n"] == 2
    assert s["cer"]["mean"] == 0.2            # (0.0 + 0.4) / 2
    assert s["cer_raw"]["mean"] == 0.25       # (0.0 + 0.5) / 2
    assert s["exact"]["mean"] == 0.5          # 1 of 2
    assert s["norm_match"]["mean"] == 0.5
    assert s["renders"]["mean"] == 1.0        # both render


def test_summarize_corpus_cer():
    s = summarize(_make_records())
    # corpus CER = total edits / total ref chars = 2 / 10
    assert s["cer_corpus"] == 0.2


def test_summarize_median_cer():
    s = summarize(_make_records())
    # median of [0.0, 0.4] = 0.2
    assert s["cer_median"] == 0.2


def test_summarize_sympy():
    s = summarize(_make_records())
    assert s["sympy"]["mean"] == 0.5          # 1 True, 1 False
    assert s["sympy"]["parse_rate"] == 1.0    # both parseable


def test_summarize_sympy_all_none():
    records = [
        {"cer": 0.0, "edits": 0, "ref_len": 3, "cer_raw": 0.0,
         "exact": True, "norm_match": True, "sympy": None, "renders": True, "latency_s": 0.0},
    ]
    s = summarize(records)
    assert s["sympy"]["mean"] is None
    assert s["sympy"]["parse_rate"] == 0.0


def test_summarize_latency():
    s = summarize(_make_records())
    assert s["latency_s"]["p50"] == 0.1 or s["latency_s"]["p50"] == 0.3  # median of 2 values


def test_to_markdown_format():
    s = summarize(_make_records())
    md = to_markdown("test-model", s)
    assert "| test-model |" in md
    assert "| Model |" in md
    # should have header + separator + row = 3 lines
    lines = [l for l in md.strip().split("\n") if l]
    assert len(lines) == 3


def test_to_terminal_format():
    s = summarize(_make_records())
    term = to_terminal("test-model", s)
    lines = term.split("\n")
    assert len(lines) == 3                    # header, separator, row
    assert "Model" in lines[0]
    assert "test-model" in lines[2]
    # all lines should be the same width (right-justified columns)
    assert len(lines[0]) == len(lines[1]) == len(lines[2])


def test_summarize_truncated_none():
    # records without finish_reason (old format or oracle/fake)
    s = summarize(_make_records())
    assert s["truncated"] == 0.0


def test_summarize_truncated_count():
    records = [
        {"cer": 0.0, "edits": 0, "ref_len": 5, "cer_raw": 0.0,
         "exact": True, "norm_match": True, "sympy": True, "renders": True,
         "latency_s": 0.1, "finish_reason": "stop"},
        {"cer": 1.0, "edits": 5, "ref_len": 5, "cer_raw": 1.0,
         "exact": False, "norm_match": False, "sympy": False, "renders": False,
         "latency_s": 0.3, "finish_reason": "length"},
    ]
    s = summarize(records)
    assert s["truncated"] == 0.5              # 1 of 2 truncated
