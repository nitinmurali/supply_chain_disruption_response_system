"""CLI entry point — run the disruption pipeline from the command line."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import load_and_merge, build_order_documents
from src.rag.vector_store import VectorStore
from src.agents.orchestrator import run as run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Supply Chain Disruption Response System — CLI",
    )
    parser.add_argument(
        "disruption",
        nargs="?",
        default=None,
        help="Natural-language disruption description (or use --interactive).",
    )
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Prompt for the disruption description interactively.",
    )
    parser.add_argument(
        "--max-emails",
        type=int,
        default=3,
        help="Number of sample customer emails to generate (default: 3).",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Write JSON report to this file.",
    )
    args = parser.parse_args()

    disruption = args.disruption
    if args.interactive or disruption is None:
        disruption = input("Describe the disruption:\n> ").strip()
        if not disruption:
            print("No disruption provided. Exiting.")
            return

    # Initialise vector store and ingest data if needed
    print("Initialising vector store …")
    vs = VectorStore()
    if vs.count == 0:
        print("First run — loading and ingesting dataset …")
        df = load_and_merge()
        docs = build_order_documents(df)
        vs.ingest(docs, force=True)
    else:
        print(f"Vector store already has {vs.count:,} documents.")

    # Run pipeline
    report = run_pipeline(
        disruption=disruption,
        vector_store=vs,
        max_sample_emails=args.max_emails,
    )

    # Print summary
    la = report.logistics_analysis
    mp = report.mitigation_plan
    cc = report.customer_communications

    print("\n" + "=" * 70)
    print("DISRUPTION IMPACT SUMMARY")
    print("=" * 70)
    print(f"Input:           {report.disruption_input}")
    print(f"Affected Region: {la.affected_region}")
    print(f"Delay:           {la.estimated_delay_days} days")
    print(f"Total Orders:    {la.total_affected_orders}")
    print(f"Heavy/Bulky:     {la.heavy_bulky_order_count}")
    print(f"Avg Weight:      {la.avg_freight_weight_kg:.1f} kg")
    print(f"Severity:        {la.severity_breakdown}")
    print(f"\nMitigation Actions: {mp.action_summary}")

    print("\n" + "-" * 70)
    print("SAMPLE CUSTOMER EMAILS")
    print("-" * 70)
    for email in cc.sample_emails:
        print(f"\n--- Email for Order {email.order_id} ---")
        print(f"Subject: {email.subject}")
        print(email.body)
        print()

    # Optionally write full JSON report
    if args.output:
        out_path = Path(args.output)
        out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        print(f"\nFull JSON report written to {out_path}")


if __name__ == "__main__":
    main()
