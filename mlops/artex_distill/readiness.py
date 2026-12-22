"""Is a goal narrow enough to submit? Text rules only: no LLM, no guess, and never a better question.

A ready goal asks one question about one staged file, at a place in it (``Path: file:symbol`` or
``file:address``), and its acceptance is a checkable end: which output line or location answers the question, and
which result is a clear negative. ``assess`` returns every reason a goal falls short, as (code, why):

  no_question                   there is no question at all (also once a "(Quote ...)" clause is taken out)
  no_staged_file                Path names no file
  no_symbol                     Path names a file and no symbol, address or section in it
  file_not_staged               the named file is not in the staging manifest (only when one is given)
  several_files                 the goal names more than one file
  several_questions             two questions, or one question that asks for several things
  no_acceptance                 no Acceptance (a "(Cite ...)" or "(Quote ...)" clause in the question counts as one)
  acceptance_restates_question  it adds no output, place or value to the question
  acceptance_no_evidence        it names no output that answers the question, only the negative or nothing
  acceptance_no_negative        it does not say which result is a clear negative; "Negative: none" names no result,
                                and "unverified", "not reached" and the like allow an inconclusive one (a literal in
                                capitals or quotes, such as UNKNOWN, is a value and counts)
  open_ended_verb               assess, analyze, review ... of something that is not a named symbol, address or file
  mechanism_not_constraint      it orders a tool ("use systemd-run") where it means a limit ("bounded memory")

These are word rules, so they can be wrong both ways. A wrong reason costs a person one rewrite; none of them drops
a goal. ``plain_lookup`` is advice only: such a goal is still proposed.
"""
from __future__ import annotations

import re
from typing import Collection

CODES = ("no_question", "no_staged_file", "no_symbol", "file_not_staged", "several_files", "several_questions", "no_acceptance",
         "acceptance_restates_question", "acceptance_no_evidence", "acceptance_no_negative", "open_ended_verb", "mechanism_not_constraint")

EXT = (r"(?:cpp|cc|c|h|hpp|py|sv|vhd|v|md|qsf|sdc|sh|toml|json|jsonl|ya?ml|dtsi?|tcl|go|js|ts|txt|csv|ini|conf|cfg|rst|"
       r"ldr|bin|img|elf|tar|fsr|dnt|ko|so|rbf|gz)")
# a file name, with its directories when it has any; "heb_app.bin.v5" and "a.b.c" are one name
FILE = re.compile(rf"(?<![\w./-])/?((?:[\w.-]+/)*[\w-][\w.-]*\.{EXT}(?:\.v\d+)?)(?![\w/-]|\.\w)", re.I)
TEXT_FILE = re.compile(r"\.(?:cpp|cc|c|h|hpp|py|sv|vhd|v|md|qsf|sdc|sh|toml|json|jsonl|ya?ml|dtsi?|tcl|go|js|ts|txt|csv|"
                       r"ini|conf|cfg|rst)(?:\.v\d+)?$", re.I)
CITED_LINE = re.compile(rf"\.{EXT}(?:\.v\d+)?:\d+", re.I)
# camelCase is a pattern of its own: under re.I it would match every word
_CAMEL = re.compile(r"\b[A-Za-z][a-z]+[A-Z]\w*")
_SYMBOL_NO_CAMEL = re.compile(r"\b0x[0-9a-f]+\b|\b(?:sw|dm|pm):[0-9a-fx]+\b|\b[a-z0-9]*[a-z][a-z0-9]*_\w+|\b\w+\(\)|"
                              rf"\b[\w-]+\.{EXT}\b", re.I)

_PAREN = re.compile(r"\([^()]*\)")
_ITEMS = re.compile(r"\((?:[1-9]|[a-e]|i{1,3})\)")
_ASK = r"list|identify|describe|report|determine|confirm|verify|extract|enumerate|disassemble|explain|find|give"
_TO = r"(?:(?:then|also|if so)\s+|(?:for|in|on|at|from|to|with|by|under)\s+(?=which|what))?"
# "exist and are loaded" and "a test, or is it undocumented" are one question: a second verb needs ", and"
_SECOND = re.compile(rf"(?:;|\band|\bor)\s+{_TO}(?:what|which|how|where|when|whether|why|who)\b|"
                     rf"(?:;|\band)\s+{_TO}(?:{_ASK})\b|(?:;|,\s+and)\s+(?:does|do|did|is|are|can|will)\b", re.I)
# "What are the A, B, and C": the asked things themselves are a list
_ASKED_LIST = re.compile(r"^\s*(?:what|which)\s[^,?]{1,80},\s[^?]*?(?:,|\band)\s", re.I)
_PARTS = re.compile(r"\b(?:including|quoting|specifically|covering|reporting)\b[^.?]*?\band\b", re.I)
_OPEN = re.compile(r"(?:^|[.;:,]\s+|\b(?:and|by|then|to)\s+)(assess(?:ing)?|analy[sz](?:e|ing)|review(?:ing)?|"
                   r"investigat(?:e|ing)|examin(?:e|ing)|evaluat(?:e|ing)|explor(?:e|ing)|audit(?:ing)?|study(?:ing)?|"
                   r"characteri[sz](?:e|ing)|understand(?:ing)?|look(?:ing)? (?:into|at))\s+((?:[^.,;?(]|\.(?=\w))*(?:\([^()]*\))?)",
                   re.I)
MECHANISMS = (
    (r"systemd-run|cgroups?|ulimit|prlimit", "bounded memory, CPU or time"),
    (r"docker|podman|firejail|bwrap|chroot", "isolated execution"),
    (r"nohup|tmux|screen", "the result is kept when the session ends"),
    (r"cron|crontab", "how often it has to happen"),
    (r"grep|rg|sed|awk|xxd|strings|binwalk|readelf|objdump|nm|dd|unsquashfs|python3?|perl|jq|ghidra|analyzeHeadless|"
     r"read tool|bash", "which output settles the question"),
)
_ORDER = re.compile(r"\b(?:use|using|via|run|running)\s+(?:(?:the|a|an|only|read-only)\s+)*(" +
                    "|".join(p for p, _ in MECHANISMS) + r")\b", re.I)
# "(Cite the declaration lines.)" at the end of a question: older goals carried their acceptance this way
_PAREN_CLAUSE = re.compile(r"\(\s*((?:quote|cite|show|produce|give)\b[^()]*)\)", re.I)
# a name with a number in it ("K07", "SPI2", "B01") names one thing, so an open verb on it is bounded
_NUMBERED_NAME = re.compile(r"\b[A-Z]{1,6}\d+[A-Za-z0-9]*\b")
_EVIDENCE_CLAUSE = re.compile(r"(?:[.?]\s+|\()((?:quote|cite|show|produce|trace|match|list the|give the)\b[^()]*)", re.I)
# "Negative: ..." decides by what follows it; without that label, these words state a negative result
_NEGATIVE_LABEL = re.compile(r"\bnegative\s*:\s*(.*)$", re.I | re.S)
_NO_RESULT = re.compile(r"^\W*(?:none|n/?a|nothing|tbd|-+)?\W*$", re.I)
# an outcome that is no answer; in capitals or quotes it is a literal value under test ("UNKNOWN") and counts
_INCONCLUSIVE = re.compile(r"\b(?:unverified|not (?:reached|verified|checked)|inconclusive|unknown|undetermined|"
                           r"cannot be (?:determined|answered))\b", re.I)
# what an acceptance asks to see when the answer is there
_EVIDENCE = re.compile(r"\b(?:quote|cite|show|produce|trace|match|list|give|report|name|state|print|copy|paste|"
                       r"identify|return|point|record|extract|dump|compare)\w*\b", re.I)
_EVIDENCE_NOUN = re.compile(r"\b(?:bytes?|values?)\b", re.I)
# a quote opens and closes outside a word: the apostrophes of "isn't ... don't" quote nothing
_QUOTED = re.compile(r"(?<!\w)'[^']*'(?!\w)|\"[^\"]*\"|`[^`]*`")
# a request after the question mark, or in a parenthesis, that is no evidence clause ("List the line." is one)
_TAIL_ASK = re.compile(r"(?:^\s*|[.;:(]\s*)(?:(?:then|also|and)\s+)?"
                       r"(?!(?:list|give) the (?:\w+ )?(?:line|byte|value|offset|address|instruction|declaration|"
                       r"definition|assignment)s?\b)"
                       r"(list|identify|describe|report|determine|confirm|verify|extract|enumerate|disassemble|explain|"
                       r"find|give|analy[sz]e)\b", re.I)
_NEGATIVE = re.compile(
    r"\bwhether [\w ]{1,40}\b(?:match|agree|differ|equal)\w*|"
    r"\b(?:otherwise|absent|absence|mismatch|missing|differs?|different|disagree\w*|unequal|"
    r"none|nothing)\b|\bnot (?:stated|found|present|resolved|identified|matched|defined|named)\b|"
    r"\bno (?:such|match\w*|[\w-]+ (?:found|names?|closes?|exists?|is|are|has|with))\b|'no[tn]?\b[^']*'", re.I)
_WORD = re.compile(r"[a-z0-9_]+")
_FILLER = frozenset("""a an and any are as at be by do does each every for from give given has have how if in is it its of on
    one or per quote quoted quoting cite cited show shown showing state stated stating say says answer answered question line
    output result evidence verdict confirm confirmed that the their them then there these this those to verify was what when
    where whether which who why will with value file raw exact exactly tool report reported yes no not true false""".split())
_PLACE_WORD = re.compile(r"\b(?:lines?|output|listing|instruction|declaration|definition|assignment|row|offset|address|"
                         r"entry|branch|call|constant|localparam)s?\b", re.I)
_VALUE_ASK = re.compile(r"^\s*(?:(?:what|which)\s+(?:(?:is|are)\s+(?:the\s+)?)?(?:\w+\s+){0,2}?"
                        r"(?:value|version|constant|default|number|size|length|name|checksum|line)s?\b|how many\b|"
                        r"(?:is|are|does|do)\b[^?]*\b(?:define|defined|contain|contains|mention|mentions|list|lists|"
                        r"present|stated?|states)\b)", re.I)


def has_symbol(s: str) -> bool:
    return bool(_SYMBOL_NO_CAMEL.search(s) or _CAMEL.search(s))


def files_named(*texts: str) -> list[str]:
    """The distinct files the texts name, in order. A bare name is the same file as a path ending in it."""
    found = list(dict.fromkeys(m.group(1) for t in texts for m in FILE.finditer(t or "")))
    # only a bare name folds into the one path ending in it: "src/a.c" and "vendor/src/a.c" are two files
    return [f for f in found if "/" in f or sum(o.endswith("/" + f) for o in found) != 1]


def path_file(place: str) -> str:
    """The one file a ``Path:`` value names: what precedes the first colon, when it looks like a file."""
    head, colon, symbol = (place or "").strip().partition(":")
    name = head.strip()
    # a name without an extension (Makefile, a carved image) is a file only when something in it is named
    return name if name and " " not in name and (FILE.fullmatch(name) or (symbol.strip() and not name.endswith("/"))) else ""


def _several(question: str) -> str:
    if len(_ITEMS.findall(question)) > 1:
        return "numbered parts"
    # a parenthesis is an aside, unless it asks something itself
    plain = _PAREN.sub(lambda m: m.group(0) if "?" in m.group(0) or _TAIL_ASK.match(m.group(0)) else " ", question)
    if plain.count("?") > 1:
        return "more than one question mark"
    head, _, tail = plain.partition("?")
    m = _SECOND.search(head)
    if m:
        return f"a second request: \"{' '.join(m.group(0).split())}\""
    m = _SECOND.search(tail) or _TAIL_ASK.search(tail)
    if m:
        said = m.group(m.lastindex or 0) if m.re is _TAIL_ASK else m.group(0)
        return f"a request after the question: \"{' '.join(said.split())}\""
    if _ASKED_LIST.match(head):
        return "asks for a list of things"
    m = _PARTS.search(head)
    return f"asks for several parts: \"{m.group(0).split()[0].lower()} ... and\"" if m else ""


def _restates(question: str, acceptance: str) -> bool:
    def words(s: str) -> set[str]:
        return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in _WORD.findall(s.lower())} - _FILLER
    if words(acceptance) - words(question) - {"negative"}:
        return False
    # "Quote the line. Negative: no line." adds no new word, but it names the output that settles the question
    places = {m.group(0).lower() for m in _PLACE_WORD.finditer(acceptance)} - \
        {m.group(0).lower() for m in _PLACE_WORD.finditer(question)}
    return not (places and (has_symbol(acceptance) or _negative(acceptance) == ""))


def _inconclusive(text: str) -> bool:
    return any(not m.group(0).isupper() for m in _INCONCLUSIVE.finditer(_QUOTED.sub(" ", text)))


def _asks_evidence(text: str) -> bool:
    """A clause of it asks for output: an evidence verb, or a place or symbol in a clause that states no negative
    outcome. The nouns of "No assignment exists." name what is absent, not what to show."""
    for clause in re.split(r"[.;,]", text):
        if _EVIDENCE.search(clause):
            return True
        if not _NEGATIVE.search(clause) and (_PLACE_WORD.search(clause) or _EVIDENCE_NOUN.search(clause)
                                             or has_symbol(clause)):
            return True
    return False


def _negative(acceptance: str) -> str:
    """'' when the acceptance names a clear negative result, else why not."""
    if _inconclusive(acceptance):
        return "it allows an inconclusive result (unverified, not reached ...): name a definite negative"
    label = _NEGATIVE_LABEL.search(acceptance)
    if label:
        return "the Negative: clause names no result (none, unverified ...)" if _NO_RESULT.search(label.group(1)) else ""
    return "" if _NEGATIVE.search(acceptance) else "say which result is a clear negative (\"Negative: ...\")"


def _mechanism(text: str) -> str:
    for sentence in re.split(r"(?<=[.?!;])\s+", text):
        m = None if sentence.rstrip().endswith("?") else _ORDER.search(sentence)     # a question about the target
        if m:
            means = next(c for p, c in MECHANISMS if re.fullmatch(p, m.group(1), re.I))
            return f"orders {m.group(1)}; state the constraint instead ({means})"
    return ""


def assess(question: str, place: str, acceptance: str, staged: Collection[str] | None = None) -> list[tuple[str, str]]:
    """[(code, why)] in the order of CODES; empty when the goal is ready."""
    out: dict[str, str] = {}
    file = path_file(place)
    if not file:
        said = files_named(place, question, acceptance)
        out["no_staged_file"] = "Path names no single file" + (f" (the text mentions {', '.join(said[:4])})" if said else "")
    else:
        if not place.partition(":")[2].strip():
            out["no_symbol"] = f"only {file} is named: add the symbol, address or section"
        if staged is not None and file not in staged:
            out["file_not_staged"] = f"{file} is not in the staging manifest"
    named = files_named(place, question, acceptance)
    if len(named) > 1:
        out["several_files"] = f"{len(named)} files: " + ", ".join(named[:4])
    why = _several(question)
    if why:
        out["several_questions"] = why
    asked = question
    if not acceptance.strip() and _PAREN_CLAUSE.search(question):
        acceptance = _PAREN_CLAUSE.search(question).group(1)
        asked = _PAREN_CLAUSE.sub(" ", question)
    if not re.sub(r"[\W_]+", "", asked):
        out["no_question"] = "the goal asks nothing" + (" but its acceptance" if asked != question else "")
    if not acceptance.strip():
        inside = _EVIDENCE_CLAUSE.search(question)
        out["no_acceptance"] = "none" + (
            f"; the question holds an evidence clause that belongs there: \"{inside.group(1).strip()[:80]}\"" if inside else "")
    else:
        if _restates(asked, acceptance):
            out["acceptance_restates_question"] = "it names no output, place or value the question does not"
        label = _NEGATIVE_LABEL.search(acceptance)
        if not _asks_evidence(acceptance[:label.start()] if label else acceptance):
            out["acceptance_no_evidence"] = "it names no output that answers the question (quote, cite, show ...)"
        why = _negative(acceptance)
        if why:
            out["acceptance_no_negative"] = why
    for m in _OPEN.finditer(question):
        if not (has_symbol(m.group(2)) or _NUMBERED_NAME.search(m.group(2))):
            out["open_ended_verb"] = f"\"{m.group(1).lower()}\" of something with no name or address"
            break
    why = _mechanism(question) or _mechanism(acceptance)
    if why:
        out["mechanism_not_constraint"] = why
    return [(c, out[c]) for c in CODES if c in out]


def plain_lookup(question: str, place: str, acceptance: str) -> str:
    """Why a script can answer this without ARTEX, or ''. Advice only."""
    named = files_named(place, question, acceptance)
    if not named or not all(TEXT_FILE.search(f) for f in named):
        return ""
    if CITED_LINE.search(acceptance):
        return "the acceptance already names the lines of a text file"
    if len(named) == 1 and not _several(question) and _VALUE_ASK.search(question):
        return "asks for a value or a presence in one text file"
    return ""
