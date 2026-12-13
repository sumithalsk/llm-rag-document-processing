"""Calibrate a score floor on synthetic cases, then exercise it on a holdout."""

from argparse import ArgumentParser
from fractions import Fraction
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from src.rag.embeddings import create_embedder
from src.rag.llm import LLMClient
from src.rag.pipeline import INSUFFICIENT_EVIDENCE, RAGSystem
from src.rag.vector_store import LocalCosineVectorStore


class CountingLLM(LLMClient):
    """A local stand-in: records whether the gate would reach generation."""

    def __init__(self):
        self.calls = 0

    def answer(self, *, question: str, context: str) -> str:
        assert question and context
        self.calls += 1
        return "Offline stub: generation path reached."


def calibrate(rag, calibration):
    cases = [(case["source"], rag.retrieve(case["question"])) for case in calibration]
    scores = sorted({s.score for _, chunks in cases for s in chunks if isfinite(s.score)})
    floors = {-1.0, 1.0, *((a + b) / 2 for a, b in zip(scores, scores[1:]))}
    positives = sum(source is not None for source, _ in cases)
    negatives = len(cases) - positives
    if not positives or not negatives:
        raise ValueError("Calibration requires both supported and unsupported cases.")

    def objective(floor):
        retained = rejected = 0
        for source, chunks in cases:
            passed = [s.doc_id for s in chunks if isfinite(s.score) and s.score >= floor]
            retained += source is not None and source in passed
            rejected += source is None and not passed
        balanced = Fraction(retained, positives) + Fraction(rejected, negatives)
        # Prefer source coverage on ties, then the lowest tied threshold.
        return balanced, retained, -floor

    return max(floors, key=objective)


def measure(rag, llm, questions, floor):
    rag.min_score = floor
    results = []
    for case in questions:
        before = llm.calls
        answer, sources = rag.answer(case["question"])
        abstained = not sources
        llm_called = llm.calls > before
        assert abstained == (answer == INSUFFICIENT_EVIDENCE)
        assert llm_called != abstained
        results.append(
            {
                **case,
                "retrieved": [source.doc_id for source in sources],
                "top_score": round(sources[0].score, 6) if sources else None,
                "abstained": abstained,
                "model_called": llm_called,
            }
        )
    positive = [r for r in results if r["source"] is not None]
    negative = [r for r in results if r["source"] is None]
    return {
        "supported_source_retained": sum(r["source"] in r["retrieved"] for r in positive),
        "supported_abstained": sum(r["abstained"] for r in positive),
        "supported_total": len(positive),
        "unsupported_abstained": sum(r["abstained"] for r in negative),
        "unsupported_total": len(negative),
        "near_match_abstained": sum(r["abstained"] for r in negative if r["kind"] == "near-match"),
        "near_match_total": sum(r["kind"] == "near-match" for r in negative),
        "stub_calls": sum(r["model_called"] for r in results),
        "cases": results,
    }


def run(model):
    spec = json.loads(Path(__file__).with_name("evidence_cases.json").read_text(encoding="utf-8"))
    calibration = spec["calibration"]
    holdout = spec["holdout"]
    for key in ("id", "question"):
        if {c[key] for c in calibration} & {c[key] for c in holdout}:
            raise ValueError(f"Calibration and holdout must not share any {key} values.")
    with TemporaryDirectory(prefix="rag-evidence-") as tmp:
        workdir = Path(tmp)
        llm = CountingLLM()
        rag = RAGSystem(
            embedder=create_embedder(model),
            vector_store=LocalCosineVectorStore(storage_dir=str(workdir / "index")),
            llm=llm,
            default_top_k=3,
        )
        for slug, content in spec["documents"].items():
            file = workdir / f"{slug}.txt"
            file.write_text(content, encoding="utf-8")
            assert rag.ingest_file(file, doc_id=slug).chunks_indexed == 1

        floor = calibrate(rag, calibration)
        return {
            "embedding_model": model,
            "documents": len(spec["documents"]),
            "calibration_cases": len(calibration),
            "holdout_cases": len(holdout),
            "calibrated_floor": floor,
            "baseline": measure(rag, llm, holdout, None),
            "gated": measure(rag, llm, holdout, floor),
        }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(run(args.model), indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
