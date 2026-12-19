"""Shared by every lab: load documents and split them into words."""
import re
from pathlib import Path

SAMPLE = [
    # inspection
    "Bridge inspection report: the steel girders show corrosion near the bearings and the deck has minor cracking.",
    "The inspection team found corrosion on the bridge deck drains and recommended cleaning the steel bearings.",
    "Inspectors rated the bridge deck in fair condition and noted cracking in the concrete piers.",
    "The inspection report recommends repainting the steel girders to stop corrosion.",
    # survey
    "Land survey of the parcel: boundary markers were located with GPS and the topographic map was updated.",
    "The survey crew used GPS and a total station to map the boundary of the highway right of way.",
    "The topographic survey shows the elevation of the parcel and the location of each boundary marker.",
    "The crew set control points with GPS before the boundary survey of the parcel.",
    # billing
    "Invoice for March: billable hours for the highway design project exceeded the approved budget.",
    "The project budget report shows billable hours and invoice totals for each design task.",
    "The billing team reviewed the invoice and corrected the billable hours for the project.",
    "The budget for the design project was approved after the billing report was reviewed.",
    # proposals
    "Proposal for highway resurfacing: our team has completed similar pavement design projects for the state.",
    "Request for proposal: the agency seeks a firm for bridge inspection and pavement design services.",
    "The proposal lists the project team and their experience with highway pavement design.",
    "The agency will review each proposal and select a firm for the resurfacing project.",
]

STOPWORDS = set(
    "a after an and are as at be before by each for from has in is of on or our "
    "the their to was were will with".split()
)


def load_docs(folder="corpus"):
    """Use your own .txt and .md files if the folder has any, else the sample."""
    p = Path(folder)
    files = sorted(list(p.glob("*.txt")) + list(p.glob("*.md"))) if p.is_dir() else []
    if files:
        return [f.read_text(encoding="utf-8", errors="ignore") for f in files]
    return SAMPLE


def tokenize(text, keep_stopwords=False):
    """Lowercase words only. Chapter 1 drops stopwords; chapter 2 keeps them."""
    words = re.findall(r"[a-z]+", text.lower())
    return words if keep_stopwords else [w for w in words if w not in STOPWORDS]
