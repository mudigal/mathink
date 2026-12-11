from mathink.metrics import (clean_output, cer, exact_match, normalized_match,
                             normalize, renders, sympy_equiv, score)


def test_cer():
    assert cer("x^{2}", "x^{2}") == 0
    assert cer("x^{3}", "x^{2}") == 1 / 5          # one wrong character out of five


def test_cer_empty():
    assert cer("", "") == 0                          # both empty: no edits needed
    assert cer("x", "") == 1.0                       # pred has content, ref empty: 1 edit / max(0,1)
    assert cer("", "abc") == 1.0                     # 3 edits / 3 chars


def test_exact_and_normalized():
    assert exact_match("x^{2}", "x^{2}")
    assert not exact_match("x^2", "x^{2}")          # different text ...
    assert normalized_match("x^2", "x^{2}")          # ... but equal after normalizing
    assert normalized_match(r"\left(a\right)", "(a)")


def test_normalize_displaystyle():
    assert normalize(r"\displaystyle x^{2}") == "x^2"


def test_normalize_text_commands():
    assert normalize(r"\text{if}") == "if"
    assert normalize(r"\mathrm{d}x") == "dx"


def test_normalize_empty_groups():
    assert normalize("a{}b") == "ab"
    # both sides normalize the same way, so {} stripping is consistent
    assert normalize(r"\frac{}{}") == r"\frac"


def test_sympy():
    assert sympy_equiv("a+b", "b+a") is True        # different order, same maths
    assert sympy_equiv("x^{2}", "x^{3}") is False
    assert sympy_equiv("x=1", "x=1") is True


def test_sympy_unparseable_ref():
    # gibberish ref: metric should not apply
    result = sympy_equiv("x", "not valid latex @@!!")
    assert result is None


def test_sympy_empty():
    assert sympy_equiv("", "") is None or sympy_equiv("", "") is True  # both empty


def test_renders_and_clean():
    assert renders(r"\frac{a}{b}")
    assert not renders(r"\frac{a}{b")                # missing closing brace
    assert not renders("")                           # empty string
    assert clean_output("$x^{2}$") == "x^{2}"
    assert clean_output("$$x^{2}$$\n\n*(Note: something)*") == "x^{2}"

def test_clean_output_preamble():
    assert clean_output("Here is the LaTeX: x^{2}") == "x^{2}"
    assert clean_output("The expression is: x+1") == "x+1"
    assert clean_output("```latex\nx^2\n```") == "x^2"
    assert clean_output("The answer is: $x^2$") == "x^2"          # preamble + single $
    assert clean_output(r"f: X \to Y") == r"f: X \to Y"           # real colon untouched
    assert clean_output("\\[\nx^2\n\\]") == "x^2"
    assert clean_output(r"\(a+b\)") == "a+b"
    assert clean_output(r"\left[x\right]") == r"\left[x\right]"     # inner brackets untouched


def test_score_returns_all_keys():
    result = score("x^{2}", "x^{2}")
    expected_keys = {"cer", "edits", "ref_len", "cer_raw", "exact", "norm_match", "sympy", "renders"}
    assert set(result.keys()) == expected_keys
    assert result["cer"] == 0
    assert result["exact"] is True
