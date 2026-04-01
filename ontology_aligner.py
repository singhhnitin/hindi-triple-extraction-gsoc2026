"""
ontology_aligner.py
-------------------
Maps extracted Hindi predicates to DBpedia ontology properties
using multilingual sentence embeddings and cosine similarity.

Part of: hindi-triple-extraction-gsoc2026
Author : Nitin Singh (singhhnitin) — GSoC 2026 DBpedia Hindi Chapter
"""

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# ── DBpedia ontology properties with Hindi + English descriptions ──────────────
DBPEDIA_PROPERTIES = {
    "dbo:birthPlace":   "जन्म स्थान जन्मस्थान born place birth city",
    "dbo:deathPlace":   "मृत्यु स्थान निधन death place died",
    "dbo:builder":      "निर्माण निर्माता बनाया constructed built builder architect",
    "dbo:capital":      "राजधानी capital city headquarters",
    "dbo:spouse":       "पति पत्नी विवाह शादी married spouse partner",
    "dbo:nationality":  "राष्ट्रीयता देश nationality country citizen",
    "dbo:occupation":   "पेशा काम व्यवसाय occupation work profession",
    "dbo:award":        "पुरस्कार सम्मान award honour prize",
    "dbo:author":       "लेखक रचयिता लिखा author writer wrote",
    "dbo:director":     "निर्देशक फिल्म director film made",
}

# Copula constructions that signal implicit relations
# e.g. "X की राजधानी Y है" → dbo:capital
COPULA_PATTERNS = {
    "राजधानी": "dbo:capital",
    "पत्नी":   "dbo:spouse",
    "पति":     "dbo:spouse",
    "लेखक":    "dbo:author",
    "निर्देशक": "dbo:director",
    "पुरस्कार": "dbo:award",
}


class OntologyAligner:
    def __init__(self, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
                 threshold: float = 0.35):
        self.threshold = threshold
        self.embedder = SentenceTransformer(model_name)
        self.property_names = list(DBPEDIA_PROPERTIES.keys())
        self.property_embeddings = self.embedder.encode(
            list(DBPEDIA_PROPERTIES.values())
        )

    def align(self, extracted_predicate: str, sentence: str = "",
              top_k: int = 3) -> dict:
        """
        Align an extracted Hindi predicate to the best DBpedia property.

        Returns a dict with:
            - top_property  : best matching DBpedia property
            - score         : cosine similarity score
            - above_threshold: whether score meets the confidence threshold
            - needs_review  : True if score is below threshold (route to HITL)
            - method        : 'embedding' or 'copula_rule'
            - top_k_matches : list of top-k candidates
        """

        # ── Step 1: Check copula rule first (handles implicit relations) ──────
        for keyword, prop in COPULA_PATTERNS.items():
            if keyword in sentence:
                return {
                    "top_property":    prop,
                    "score":           1.0,
                    "above_threshold": True,
                    "needs_review":    False,
                    "method":          "copula_rule",
                    "top_k_matches":   [{"property": prop, "score": 1.0}],
                }

        # ── Step 2: Embedding similarity ─────────────────────────────────────
        pred_embedding = self.embedder.encode([extracted_predicate])
        similarities = cosine_similarity(pred_embedding, self.property_embeddings)[0]
        top_indices = np.argsort(similarities)[::-1][:top_k]

        top_k_matches = [
            {
                "property": self.property_names[i],
                "score":    round(float(similarities[i]), 4),
            }
            for i in top_indices
        ]

        best = top_k_matches[0]
        return {
            "top_property":    best["property"],
            "score":           best["score"],
            "above_threshold": best["score"] >= self.threshold,
            "needs_review":    best["score"] < self.threshold,
            "method":          "embedding",
            "top_k_matches":   top_k_matches,
        }


def evaluate_alignment(predictions: list, gold: list,
                        aligner: OntologyAligner) -> dict:
    """
    Evaluate alignment accuracy against gold DBpedia property annotations.

    Args:
        predictions : list of dicts with keys 'predicate' and 'sentence'
        gold        : list of gold DBpedia property strings (e.g. 'dbo:builder')
        aligner     : OntologyAligner instance

    Returns:
        dict with accuracy, flagged_count, and per-sample results
    """
    correct = 0
    flagged = 0
    results = []

    for pred, gold_prop in zip(predictions, gold):
        result = aligner.align(
            pred["predicate"], sentence=pred.get("sentence", "")
        )
        is_correct = result["top_property"] == gold_prop
        if is_correct:
            correct += 1
        if result["needs_review"]:
            flagged += 1

        results.append({
            "extracted":    pred["predicate"],
            "gold":         gold_prop,
            "predicted":    result["top_property"],
            "score":        result["score"],
            "correct":      is_correct,
            "needs_review": result["needs_review"],
            "method":       result["method"],
        })

    return {
        "accuracy":      correct / len(gold),
        "correct":       correct,
        "total":         len(gold),
        "flagged":       flagged,
        "results":       results,
    }


# ── Quick demo ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    aligner = OntologyAligner()

    test_cases = [
        {"predicate": "का निर्माण",  "sentence": "ताजमहल का निर्माण शाहजहाँ ने करवाया था।"},
        {"predicate": "was born in", "sentence": "अमिताभ बच्चन का जन्म इलाहाबाद में हुआ था।"},
        {"predicate": "है",          "sentence": "भारत की राजधानी नई दिल्ली है।"},
        {"predicate": "जन्म हुआ",    "sentence": "सचिन तेंदुलकर मुंबई में पैदा हुए थे।"},
        {"predicate": "was born in", "sentence": "महात्मा गांधी का जन्म पोरबंदर में हुआ था।"},
    ]
    gold = [
        "dbo:builder", "dbo:birthPlace", "dbo:capital",
        "dbo:birthPlace", "dbo:birthPlace"
    ]

    report = evaluate_alignment(test_cases, gold, aligner)

    print("=" * 60)
    print("ONTOLOGY ALIGNMENT EVALUATION")
    print("=" * 60)
    for r in report["results"]:
        flag = "✓" if r["correct"] else "✗"
        review = " [→ HITL]" if r["needs_review"] else ""
        print(f"\n  Extracted : '{r['extracted']}'")
        print(f"  Gold      : {r['gold']}")
        print(f"  Predicted : {r['predicted']} (score: {r['score']}) {flag}{review}")
        print(f"  Method    : {r['method']}")

    print(f"\n{'=' * 60}")
    print(f"Accuracy : {report['correct']}/{report['total']} = "
          f"{report['accuracy'] * 100:.1f}%")
    print(f"Flagged  : {report['flagged']} triple(s) routed to HITL review")
    print(f"{'=' * 60}")
