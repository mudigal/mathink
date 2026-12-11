"""Scoring functions: compare a model's prediction with the correct label."""

# --- Imports: bring in code from other libraries ---
import re                      # regular expressions: find and replace text patterns
import signal                  # lets us stop a calculation that takes too long (Mac/Linux)
import editdistance            # counts the edits needed to turn one string into another
import matplotlib
matplotlib.use("Agg")          # draw off-screen, without opening any windows
from matplotlib.mathtext import MathTextParser
from sympy import Eq, simplify
from sympy.parsing.latex import parse_latex

_mathtext = MathTextParser("path")   # LaTeX typesetter, created once and reused


# --- 0. Clean the model's raw reply ---

def clean_output(text: str) -> str:
    """Extract the LaTeX from a model's reply."""
    text = text.strip()
    m = re.search(r"\$\$(.+?)\$\$", text, re.S)          # 1. first $$...$$ block, if any
    if m:
        return m.group(1).strip()
    text = re.sub(r"^`{3}[a-zA-Z]*\s*", "", text)         # 2. opening code fence
    text = re.sub(r"\s*`{3}$", "", text)                  #    closing code fence
    text = re.sub(r"^[A-Z][a-z]+(?: [A-Za-z]+)+\s*:\s*", "", text)   # 3. "Here is the LaTeX:"

    m = (re.match(r"^\\\[(.+?)\\\]", text, re.S)          # new: \[ ... \] at the start
        or re.match(r"^\\\((.+?)\\\)", text, re.S))
    if m:
        return m.group(1).strip()

    text = text.strip().strip("$").strip()                # 4. single $ ... $
    return text

# --- 1. Character error rate (CER): lower is better ---

def cer(pred: str, ref: str) -> float:
    """Edits needed to turn pred into ref, divided by ref's length. 0.0 = perfect."""
    edits = editdistance.eval(pred, ref)     # insertions + deletions + substitutions
    return edits / max(len(ref), 1)          # max(..., 1) avoids dividing by zero


# --- 2. Exact match ---

def exact_match(pred: str, ref: str) -> bool:
    """True only if every character is identical."""
    return pred == ref


# --- 3. Normalized match ---

def normalize(s: str) -> str:
    """Remove LaTeX differences that don't change the maths."""
    s = s.strip().strip("$")
    s = re.sub(r"\\left|\\right", "", s)              # \left( and \right) only set bracket size
    s = re.sub(r"\\(displaystyle|textstyle)\b\s*", "", s)  # display/text style hints
    s = re.sub(r"\\(text|mathrm|mathit)\{([^}]*)\}", r"\2", s)  # \text{abc} -> abc
    s = re.sub(r"\\[,;:! ]", "", s)                   # spacing commands
    # strip empty groups {} used for spacing/grouping (e.g. a{}b -> ab)
    # but not command arguments — applied iteratively is too complex, so just strip all {}
    # since \frac{}{} normalizes the same on both sides anyway
    s = s.replace("{}", "")
    s = re.sub(r"\s+", "", s)                         # all ordinary spaces
    s = re.sub(r"([_^])\{(\w)\}", r"\1\2", s)         # x^{2} -> x^2 and a_{i} -> a_i
    return s


def normalized_match(pred: str, ref: str) -> bool:
    """True if both are identical after normalize()."""
    return normalize(pred) == normalize(ref)


# --- 4. SymPy equivalence: is it the same maths? ---

class _TooSlow(BaseException):
    """Raised when the countdown runs out."""


def _ring(signum, frame):
    raise _TooSlow()


def _as_expression(parsed):
    """Turn an equation a = b into a - b, so equations compare like expressions."""
    if isinstance(parsed, Eq):
        return parsed.lhs - parsed.rhs
    return parsed


def sympy_equiv(pred: str, ref: str, seconds: int = 2):
    """True = same maths, False = different, None = the label isn't parseable maths.

    Uses SIGALRM for timeouts — Unix only, not thread-safe.
    """
    signal.signal(signal.SIGALRM, _ring)
    signal.alarm(seconds)
    ref_parsed = False          # tracks whether the ref parsed successfully
    try:
        try:
            b = _as_expression(parse_latex(ref))
        except Exception:
            return None         # label can't be read as maths: metric doesn't apply
        ref_parsed = True
        try:
            a = _as_expression(parse_latex(pred))
        except Exception:
            return False        # label is maths but the prediction isn't: wrong
        try:
            return bool(simplify(a - b) == 0)
        except Exception:
            return a == b       # can't subtract (e.g. inequalities): compare directly
    except _TooSlow:
        # if ref hadn't parsed yet, we can't tell if it's parseable: return None
        # if ref parsed but pred or simplify timed out: the prediction is wrong
        return None if not ref_parsed else False
    finally:
        signal.alarm(0)


# --- 5. Renders: is it valid LaTeX? ---

def renders(pred: str) -> bool:
    """True if matplotlib's mathtext can typeset it. Only covers a subset of LaTeX —
    some valid LaTeX will return False. Treat as a rough validity proxy, not ground truth."""
    if not pred:
        return False
    try:
        _mathtext.parse(f"${pred}$")
        return True
    except Exception:
        return False


# --- 6. All scores for one sample ---

def score(pred: str, ref: str) -> dict:
    """Run every metric and return the results as a dictionary."""
    p, r = normalize(pred), normalize(ref)
    return {
        "cer": cer(p, r),                        # per-sample CER (normalized)
        "edits": editdistance.eval(p, r),        # for corpus CER
        "ref_len": len(r),                       # for corpus CER
        "cer_raw": cer(pred, ref),
        "exact": exact_match(pred, ref),
        "norm_match": normalized_match(pred, ref),
        "sympy": sympy_equiv(pred, ref),
        "renders": renders(pred),
    }