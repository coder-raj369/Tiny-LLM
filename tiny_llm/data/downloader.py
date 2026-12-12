"""
Build a real quantum-computing Q&A set from the Quantum Computing Stack Exchange dump.

Source: https://archive.org/details/stackexchange (CC BY-SA 4.0). Each pair keeps a link
to its question so the content can be attributed.

Usage: python -m tiny_llm.data.downloader   (writes data/raw/qa_pairs.jsonl)
"""

import html
import json
import re
import shutil
import subprocess
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List

from tiny_llm.constants import RAW_DATA_DIR
from tiny_llm.logging_config import DATA_LOGGER

DUMP_URL = "https://archive.org/download/stackexchange/quantumcomputing.stackexchange.com.7z"
SITE_URL = "https://quantumcomputing.stackexchange.com"

_PRE = re.compile(r"<pre\b.*?</pre>", re.S)  # code blocks: noise for a text model
_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:!?)])")


def clean_html(body: str) -> str:
    """Turn a Stack Exchange post body into plain text."""
    text = _PRE.sub(" ", body)
    text = _TAG.sub(" ", text)
    text = _SPACE.sub(" ", html.unescape(text)).strip()
    return _SPACE_BEFORE_PUNCT.sub(r"\1", text)


def truncate_at_sentence(text: str, max_chars: int) -> str:
    """Cut text to at most max_chars, at the last sentence end when there is one."""
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
    return cut[: end + 1] if end > max_chars // 3 else cut.rsplit(" ", 1)[0]


def extract_qa_pairs(
    posts_xml: Path, min_answer_score: int = 1, max_answer_chars: int = 1000
) -> List[Dict[str, str]]:
    """
    One pair per question: its title, and its accepted answer, or else its
    highest-scored answer with score >= min_answer_score.
    """
    questions: Dict[str, Dict] = {}
    answers: Dict[str, Dict] = {}
    for _, row in ET.iterparse(posts_xml):
        if row.tag != "row":
            continue
        a = row.attrib
        if a.get("PostTypeId") == "1":
            questions[a["Id"]] = {
                "title": a.get("Title", ""),
                "accepted": a.get("AcceptedAnswerId"),
            }
        elif a.get("PostTypeId") == "2":
            answers[a["Id"]] = {
                "parent": a.get("ParentId"),
                "score": int(a.get("Score", 0)),
                "body": a.get("Body", ""),
            }
        row.clear()

    best: Dict[str, Dict] = {}
    for ans_id, ans in answers.items():
        q = questions.get(ans["parent"])
        if q is None:
            continue
        if ans_id == q["accepted"]:
            best[ans["parent"]] = {**ans, "score": float("inf")}
        elif ans["score"] >= min_answer_score and ans["score"] > best.get(ans["parent"], {}).get(
            "score", -1
        ):
            best[ans["parent"]] = ans

    pairs = []
    for q_id, ans in best.items():
        answer = truncate_at_sentence(clean_html(ans["body"]), max_answer_chars)
        question = html.unescape(questions[q_id]["title"]).strip()
        if question and answer:
            pairs.append({"question": question, "answer": answer, "source": f"{SITE_URL}/q/{q_id}"})
    return pairs


def download_dump(raw_dir: Path = RAW_DATA_DIR) -> Path:
    """Download the dump (~30 MB) once and extract Posts.xml from it."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / "quantumcomputing.stackexchange.com.7z"
    posts = raw_dir / "Posts.xml"
    if not archive.exists():
        DATA_LOGGER.info(f"Downloading {DUMP_URL}")
        tmp = archive.with_suffix(".part")
        urllib.request.urlretrieve(DUMP_URL, tmp)
        tmp.rename(archive)
    if not posts.exists():
        tool = shutil.which("bsdtar") or shutil.which("7z") or shutil.which("7zz")
        if tool is None:
            raise RuntimeError("Need bsdtar (macOS built-in) or 7z to extract the .7z dump")
        args = [tool, "-xf", str(archive), "Posts.xml"]
        if "7z" in Path(tool).name:
            args = [tool, "e", str(archive), "Posts.xml", f"-o{raw_dir}", "-y"]
        subprocess.run(args, cwd=raw_dir, check=True)
    return posts


def main() -> None:
    posts = download_dump()
    pairs = extract_qa_pairs(posts)
    out = RAW_DATA_DIR / "qa_pairs.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")
    DATA_LOGGER.info(f"Wrote {len(pairs)} Q&A pairs to {out}")


if __name__ == "__main__":
    main()
