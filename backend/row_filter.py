"""Keep look-alike spreadsheet rows away from the LLM.

Price tables hold many rows that differ in one value, and a small model easily
quotes the wrong one. When a question names a speed, drop retrieved rows that
contradict what it asks for, and add the rows that match all of it.

Applies to rows with "Product", "Provider", "Location..." and "Speed..." fields;
every other chunk passes through untouched.
"""
import re
from typing import Dict, List, Set

from llama_index.core.schema import NodeWithScore

MAX_ADDED = 5  # more matches than this means the question is too broad to pin down
_SPEED = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(g|m)(?:bps|b)?(?![\w/])", re.I)
_SIZE_CODE = re.compile(r"(?<![\w/])\d+/\d+(?![\w/])")  # appliance sizes such as 4/16
_GENERIC = {"cloud", "inc", "hosted", "connection", "microsoft"}


def _fields(text: str) -> Dict[str, str]:
    found = {}
    for name, value in re.findall(r"(?m)^([^:\n]+): (.*)$", text):
        key = next((k for k in ("product", "provider", "location", "speed")
                    if name.lower().startswith(k)), None)
        value = value.strip()
        # Placeholders say nothing about the row, so they never contradict
        if key and value not in ("", "—", "-", "All") and not value.startswith("Not "):
            found[key] = value
    return found


def _speeds(text: str) -> Set[str]:
    values = {str(round(float(n) * (1000 if u.lower() == "g" else 1))) for n, u in _SPEED.findall(text)}
    return values | set(_SIZE_CODE.findall(text))


def _mentions(question: str, phrase: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(phrase.lower())}(?!\w)", question.lower()) is not None


def _sites(value: str) -> List[str]:
    """Names a location cell can go by: "Mega-I or Equinix HK1, Hong Kong" is two sites."""
    return re.split(r"\s+or\s+", value.split(",")[0].strip())


def _wanted(question: str, rows: List[Dict[str, str]]) -> Dict[str, Set[str]]:
    """Which values of each field the question names, judged against the table."""
    wanted = {}
    # Words that name sites ("Equinix") are not providers, even if a provider column repeats them
    site_words = {w.lower() for r in rows if "location" in r for w in re.findall(r"\w+", r["location"])}
    for key in ("product", "provider", "location"):
        values = {r[key] for r in rows if key in r}
        if key == "product":
            hits = {v for v in values if _mentions(question, v.split()[0])}
        elif key == "provider":
            hits = {v for v in values
                    if any(_mentions(question, w) for w in re.findall(r"\w+", v.split("(")[0])
                           if w.lower() not in _GENERIC | site_words)}
        else:  # a named site wins over a city that several sites share
            hits = {v for v in values if any(_mentions(question, alt) for alt in _sites(v))} or \
                   {v for v in values if _mentions(question, v.split(",")[-1].strip())}
        if hits:
            wanted[key] = hits
    speeds = _speeds(question)
    if speeds:
        wanted["speed"] = speeds
    return wanted


def _matches(fields: Dict[str, str], key: str, values: Set[str], strict: bool = True) -> bool:
    if key == "speed":
        have = _speeds(fields[key])
        # A value that is no speed (a price in a shifted column) can't contradict a retrieved
        # row, but it is no proof of a match either, so it never qualifies a row as exact.
        return bool(have & values) or (not strict and not have)
    if key == "product":
        return fields[key].split()[0] in {v.split()[0] for v in values}
    return fields[key] in values


def filter_rows(question: str, results: list, nodes: list) -> list:
    """Return `results` with contradicting table rows replaced by matching ones."""
    table = [(n, f) for n, f in ((n, _fields(n.get_content())) for n in nodes) if f]
    wanted = _wanted(question, [f for _, f in table])
    if "speed" not in wanted or not ({"product", "provider"} & wanted.keys()):
        return results

    exact = [n for n, f in table
             if "speed" in f and all(k in f and _matches(f, k, v) for k, v in wanted.items())]
    if not exact or len(exact) > MAX_ADDED:
        return results

    kept = [r for r in results
            if all(_matches(_fields(r.node.get_content()), k, v, strict=False)
                   for k, v in wanted.items() if k in _fields(r.node.get_content()))]
    present = {r.node.node_id for r in kept}
    added = [NodeWithScore(node=n, score=1.0) for n in exact if n.node_id not in present]
    first = {n.node_id for n in exact}
    return added + sorted(kept, key=lambda r: r.node.node_id not in first)
