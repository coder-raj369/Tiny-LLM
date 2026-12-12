from tiny_llm.data.downloader import clean_html, extract_qa_pairs, truncate_at_sentence

POSTS = """<?xml version="1.0" encoding="utf-8"?>
<posts>
  <row Id="1" PostTypeId="1" AcceptedAnswerId="3" Score="5" Title="What is a qubit?" Body="" />
  <row Id="2" PostTypeId="2" ParentId="1" Score="50" Body="&lt;p&gt;High score, not accepted&lt;/p&gt;" />
  <row Id="3" PostTypeId="2" ParentId="1" Score="1" Body="&lt;p&gt;A &lt;b&gt;two-level&lt;/b&gt;, quantum system.&lt;/p&gt;&lt;pre&gt;code&lt;/pre&gt;" />
  <row Id="4" PostTypeId="1" Score="2" Title="No accepted answer?" Body="" />
  <row Id="5" PostTypeId="2" ParentId="4" Score="0" Body="&lt;p&gt;zero score&lt;/p&gt;" />
  <row Id="6" PostTypeId="2" ParentId="4" Score="3" Body="&lt;p&gt;best positive&lt;/p&gt;" />
  <row Id="7" PostTypeId="1" Score="1" Title="Unanswered" Body="" />
</posts>
"""


def test_clean_html_strips_tags_code_and_stray_spaces():
    html = "<p>A <a href='x'>link</a>, then <code>x</code>.</p><pre>drop me</pre>"
    assert clean_html(html) == "A link, then x."


def test_truncate_at_sentence():
    text = "First sentence here. Second sentence is longer than the limit."
    assert truncate_at_sentence(text, 30) == "First sentence here."
    assert truncate_at_sentence("short", 30) == "short"


def test_extract_prefers_accepted_then_best_positive(tmp_path):
    path = tmp_path / "Posts.xml"
    path.write_text(POSTS)
    pairs = {p["question"]: p for p in extract_qa_pairs(path)}

    assert pairs["What is a qubit?"]["answer"] == "A two-level, quantum system."
    assert pairs["What is a qubit?"]["source"].endswith("/q/1")
    assert pairs["No accepted answer?"]["answer"] == "best positive"
    assert "Unanswered" not in pairs
