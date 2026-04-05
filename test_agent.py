"""
test_agent.py — Test script for JobMatch AI
Run all required scenarios from the assignment.
Usage: python test_agent.py
"""

import os
from dotenv import load_dotenv
from agent import run_agent

load_dotenv()


def section(title: str):
    print("\n" + "█" * 60)
    print(f"  TEST: {title}")
    print("█" * 60)


def main():
    print("\n" + "="*60)
    print("  JobMatch AI — Full Test Suite")
    print("="*60)

    # ── 6.1 Basic Evaluation ──────────────────────────────────────
    section("Basic Candidate Evaluation")
    run_agent(
        "Score Rahul Sharma for our Python backend role and save results.",
        verbose=True
    )

    # ── 6.1 Candidate with no online presence ─────────────────────
    section("Candidate with No Online Presence")
    run_agent(
        "Evaluate Priya Mehta for our Python backend role and save.",
        verbose=True
    )

    # ── 6.1 Skills mentioned in command ───────────────────────────
    section("Candidate with Skills Mentioned in Command")
    run_agent(
        "Evaluate Priya Mehta for our Python backend role — she knows FastAPI and PostgreSQL. Save results.",
        verbose=True
    )

    # ── 6.2 Database Queries ──────────────────────────────────────
    section("LIST — Show All Candidates")
    run_agent("Show all evaluated candidates.", verbose=True)

    section("TOP — Top 3 Candidates")
    run_agent("Who are the top 3 candidates?", verbose=True)

    section("SELECT — Single Candidate Record")
    run_agent("Show me Rahul Sharma's record.", verbose=True)

    section("DELETE — Remove a Candidate")
    run_agent("Remove Rahul Sharma from the database.", verbose=True)

    # ── 6.3 Edge Cases ────────────────────────────────────────────
    section("EDGE CASE — LIST on Empty Database (after deletion)")
    # Add a delete to test empty state
    run_agent("Remove Priya Mehta from the database.", verbose=True)
    run_agent("Show all evaluated candidates.", verbose=True)

    section("EDGE CASE — DELETE Non-Existent Candidate")
    run_agent("Remove John Doe from the database.", verbose=True)

    print("\n" + "="*60)
    print("  ✅ All tests completed.")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
