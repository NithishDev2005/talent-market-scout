from __future__ import annotations

import unittest
from types import SimpleNamespace

from src.analysis import (
    BatchSkillExtraction,
    PostingSkills,
    canonicalize_skill,
    compute_compensation_stats,
    compute_demand_stats,
    extract_skills_in_batches,
)
from src.nodes import MAX_RETRIES, _deduplicate_postings, route_after_fetch


class FakeStructuredLLM:
    """Mock LLM to test >200 posting batching without live API calls."""

    def __init__(self):
        self.batch_calls = 0

    def with_structured_output(self, schema, method="json_schema"):
        return self

    def invoke(self, prompt):
        self.batch_calls += 1
        lines = prompt[1].content.splitlines()
        items = []
        for line in lines:
            jid = line.split("]")[0].lstrip("[")
            # Intentionally include spelling variants to test canonicalization & per-posting dedupe
            items.append(PostingSkills(job_id=jid, skills=["Postgres", "PostgreSQL", "Python"]))
        return BatchSkillExtraction(items=items)


class TestEdgeCases(unittest.TestCase):
    def test_large_volume_over_200_postings_batches_cleanly(self):
        postings = [
            {
                "job_id": f"job_{i}",
                "title": "Backend Engineer",
                "company": f"Company {i % 5}",
                "location": "Austin, TX",
                "description": "Experience with Postgres and Python.",
            }
            for i in range(220)
        ]
        fake_llm = FakeStructuredLLM()
        ranked, num_batches = extract_skills_in_batches(postings, llm=fake_llm, batch_size=40)

        self.assertEqual(num_batches, 6)  # ceil(220 / 40) = 6 batches
        self.assertEqual(fake_llm.batch_calls, 6)
        counts = {item["skill"]: item["count"] for item in ranked}
        # Postgres + PostgreSQL merged and counted at most once per posting
        self.assertEqual(counts["PostgreSQL"], 220)
        self.assertEqual(counts["Python"], 220)

    def test_zero_postings_graceful_handling(self):
        demand = compute_demand_stats([], total_available=0)
        comp = compute_compensation_stats([])
        self.assertEqual(demand["analyzed_count"], 0)
        self.assertEqual(comp["disclosed_count"], 0)
        self.assertIsNone(comp["median"])

    def test_inconsistent_and_missing_salaries(self):
        postings = [
            {"currency": "USD", "salary_min": 50, "salary_max": 60, "salary_is_predicted": False},       # hourly -> 55 * 2080 = 114,400
            {"currency": "USD", "salary_min": 8000, "salary_max": 10000, "salary_is_predicted": False},  # monthly -> 9000 * 12 = 108,000
            {"currency": "USD", "salary_min": 120000, "salary_max": 140000, "salary_is_predicted": False},  # annual -> 130,000
            {"currency": "USD", "salary_min": 110000, "salary_max": 120000, "salary_is_predicted": True},   # predicted -> excluded
            {"currency": "USD", "salary_min": None, "salary_max": None, "salary_is_predicted": False},      # missing -> excluded
        ]
        comp = compute_compensation_stats(postings)
        self.assertEqual(comp["disclosed_count"], 3)
        self.assertEqual(comp["predicted_excluded"], 1)
        self.assertEqual(comp["disclosure_rate_pct"], 60.0)
        self.assertEqual(comp["median"], 114400)

    def test_deduplication_and_retry_cap(self):
        p1 = [{"job_id": "1", "title": "Data Analyst", "company": "Acme", "location": "Bangalore"}]
        p2 = [
            {"job_id": "1", "title": "Data Analyst", "company": "Acme", "location": "Bangalore"},
            {"job_id": "2", "title": "data analyst", "company": "ACME", "location": "bangalore"},
            {"job_id": "3", "title": "BI Analyst", "company": "Beta", "location": "Bangalore"},
        ]
        merged = _deduplicate_postings(p1, p2)
        self.assertEqual(len(merged), 2)

        # Too few postings with retries left -> broaden
        self.assertEqual(route_after_fetch({"postings": merged, "retry_count": 1}), "plan_search")
        # Too few postings after max retries -> proceed to analysis
        self.assertEqual(
            route_after_fetch({"postings": merged, "retry_count": MAX_RETRIES + 1}),
            "analyze_market",
        )

    def test_skill_canonicalization(self):
        self.assertEqual(canonicalize_skill("postgres"), "PostgreSQL")
        self.assertEqual(canonicalize_skill("PowerBI"), "Power BI")
        self.assertEqual(canonicalize_skill("MS Excel"), "Excel")


if __name__ == "__main__":
    unittest.main()