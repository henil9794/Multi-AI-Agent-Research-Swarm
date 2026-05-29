"""CLI entrypoint for the Multi-Agent Research Swarm.

Usage::

    python main.py "transformer architectures in NLP"
    python main.py --preload                      # seed ChromaDB with arXiv papers
    python main.py --preload-limit 200 "my query" # seed then run

Output is rendered with ``rich`` for a readable terminal report.
"""

from __future__ import annotations

import argparse
import sys

# Force UTF-8 stdout/stderr so rich can render Unicode (emoji, accents, etc.)
# pulled in from live web content. Without this, legacy Windows consoles use
# cp1252 and crash with UnicodeEncodeError on characters they can't encode.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):  # non-reconfigurable stream
        pass

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from graph.workflow import run_research

console = Console()


def display_report(state: dict) -> None:
    """Pretty-print the final research report to the terminal."""
    report = state.get("final_report")
    audit = state.get("audit_result")

    if not report:
        console.print("[red]No report generated.[/red]")
        if state.get("error"):
            console.print(f"[red]Error: {state['error']}[/red]")
        return

    console.print(Panel(f"[bold]{report.query}[/bold]", title="Research Query"))
    console.print(Panel(report.summary or "(empty)", title="Summary"))

    findings_table = Table(title="Key Findings")
    findings_table.add_column("#", style="dim", width=4)
    findings_table.add_column("Finding")
    for i, f in enumerate(report.key_findings, 1):
        findings_table.add_row(str(i), f)
    if report.key_findings:
        console.print(findings_table)

    if audit:
        console.print(
            Panel(
                f"Trust score: [bold green]{audit.overall_trust_score:.0%}[/bold green]  |  "
                f"Verified: {audit.verified_claims}  |  "
                f"Hallucinated: [red]{audit.hallucinated_claims}[/red]  |  "
                f"Tiers used: {report.retrieval_tiers_used}",
                title="Audit Results",
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Agent Research Swarm")
    parser.add_argument("query", nargs="*", help="research query")
    parser.add_argument(
        "--preload",
        action="store_true",
        help="seed ChromaDB with arXiv papers before running",
    )
    parser.add_argument(
        "--preload-limit",
        type=int,
        default=500,
        help="number of papers to preload (default: 500)",
    )
    args = parser.parse_args()

    if args.preload:
        from utils.preload import preload_arxiv

        console.print(f"[cyan]Preloading up to {args.preload_limit} arXiv papers...[/cyan]")
        count = preload_arxiv(limit=args.preload_limit)
        console.print(f"[green]Preloaded {count} papers into ChromaDB.[/green]\n")

    query = " ".join(args.query) if args.query else "transformer architectures in NLP"

    if not args.preload or args.query:
        console.print(f"[cyan]Running research swarm for:[/cyan] {query}\n")
        result = run_research(query)
        display_report(result)


if __name__ == "__main__":
    main()
