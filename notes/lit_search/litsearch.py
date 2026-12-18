"""Systematic literature search via Semantic Scholar + arXiv APIs.
Writes results to a JSON file given as argv[1]."""
import json, sys, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET

QUERIES = {
    "T1 Bangla HCR CNN": [
        "Bangla handwritten character recognition convolutional neural network",
        "Bengali handwritten character recognition deep learning",
        "BanglaLekha-Isolated recognition",
        "Ekush Bangla handwritten",
        "AIBangla handwritten character",
        "Bangla compound character recognition deep",
    ],
    "T2 Bangla HCR transformer/ViT": [
        "vision transformer Bangla handwritten character recognition",
        "transformer Bengali handwritten character",
    ],
    "T3 Bangla HCR transfer learning": [
        "transfer learning Bangla handwritten character recognition pretrained",
        "ImageNet pretrained Bengali handwritten character fine-tuning",
    ],
    "T4 Bangla low-data / few-shot": [
        "few-shot Bangla handwritten character recognition",
        "self-supervised learning Bangla handwritten",
        "semi-supervised Bengali handwritten character",
        "limited labeled data Bangla handwritten character",
    ],
    "T5 Foundation models on handwritten chars (any script)": [
        "DINOv2 handwritten character recognition",
        "CLIP handwritten character recognition linear probe",
        "foundation model handwritten character recognition low-resource script",
        "self-supervised vision transformer handwritten Indic script",
        "self-supervised pretraining handwritten Devanagari character",
        "vision foundation models OCR non-Latin scripts evaluation",
        "linear probing self-supervised features handwritten characters",
    ],
    "T6 Cross-dataset Bangla": [
        "cross-dataset Bangla handwritten character recognition generalization",
        "domain adaptation Bangla handwritten character",
        "cross-dataset evaluation handwritten character recognition Indic",
    ],
    "T7 Label efficiency of foundation models": [
        "label efficiency self-supervised vision foundation models fine-grained",
        "data-efficient transfer DINOv2 CLIP comparison few labels",
    ],
    "T8 VLM/LLM Bangla OCR": [
        "multimodal large language model Bangla handwritten recognition",
        "GPT-4V Bengali OCR handwritten evaluation",
        "vision language model Indic script OCR benchmark",
    ],
}

S2 = "https://api.semanticscholar.org/graph/v1/paper/search"
FIELDS = "title,year,venue,citationCount,externalIds,abstract,authors,url"


def get(url, tries=3):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "lit-review-script/1.0"})
            with urllib.request.urlopen(req, timeout=25) as r:
                return r.read()
        except Exception as e:  # 429 etc.
            wait = 8 * (i + 1)
            print(f"  retry {i+1} after {wait}s: {e}", file=sys.stderr)
            time.sleep(wait)
    return None


def s2_search(q, limit=40):
    """OpenAlex works search (name kept for minimal changes)."""
    url = "https://api.openalex.org/works?" + urllib.parse.urlencode({"search": q, "per-page": limit})
    raw = get(url)
    if not raw:
        return []
    out = []
    for p in json.loads(raw).get("results", []):
        inv = p.get("abstract_inverted_index") or {}
        words = sorted(((i, w) for w, idx in inv.items() for i in idx))
        abstract = " ".join(w for _, w in words)[:1200]
        src = ((p.get("primary_location") or {}).get("source") or {})
        ids = {"DOI": (p.get("doi") or "").replace("https://doi.org/", ""), "OpenAlex": p.get("id")}
        out.append({
            "title": p.get("title"), "year": p.get("publication_year"), "venue": src.get("display_name"),
            "cites": p.get("cited_by_count"), "ids": ids, "abstract": abstract,
            "url": p.get("doi") or p.get("id"),
            "authors": ", ".join(a["author"]["display_name"] for a in (p.get("authorships") or [])[:4]),
            "src": "openalex",
        })
    return out


def arxiv_search(q, n=25):
    terms = " AND ".join(f'all:"{w}"' if " " in w else f"all:{w}" for w in q.split())
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        {"search_query": terms, "max_results": n, "sortBy": "relevance"})
    raw = get(url)
    if not raw:
        return []
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in ET.fromstring(raw).findall("a:entry", ns):
        out.append({
            "title": " ".join(e.find("a:title", ns).text.split()),
            "year": int(e.find("a:published", ns).text[:4]), "venue": "arXiv", "cites": None,
            "ids": {"ArXiv": e.find("a:id", ns).text.rsplit("/", 1)[-1]},
            "abstract": " ".join(e.find("a:summary", ns).text.split())[:1200],
            "url": e.find("a:id", ns).text,
            "authors": ", ".join(a.find("a:name", ns).text for a in e.findall("a:author", ns)[:4]),
            "src": "arxiv",
        })
    return out


def main(outpath):
    results = {}
    for theme, qs in QUERIES.items():
        for q in qs:
            print(f"[{theme}] {q}", file=sys.stderr, flush=True)
            hits = s2_search(q)
            time.sleep(3)
            hits += arxiv_search(q)
            time.sleep(3)
            for h in hits:
                key = (h["title"] or "").lower().strip().rstrip(".")
                if not key:
                    continue
                if key not in results:
                    h["themes"], h["queries"] = [theme], [q]
                    results[key] = h
                else:
                    r = results[key]
                    if theme not in r["themes"]:
                        r["themes"].append(theme)
                    r["queries"].append(q)
                    if r["cites"] is None and h["cites"] is not None:
                        r["cites"], r["venue"] = h["cites"], h["venue"] or r["venue"]
            json.dump(list(results.values()), open(outpath, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            print(f"  -> {len(hits)} hits, {len(results)} unique so far", file=sys.stderr, flush=True)
    json.dump(list(results.values()), open(outpath, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{len(results)} unique papers", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1])
