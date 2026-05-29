# Multi-Agent Research Swarm 🐝

Welcome! This chat is a thin client over the swarm's API. Ask a research
question and four specialized agents go to work:

- **🔍 Scout** — retrieves documents (ChromaDB → live web → LLM fallback)
- **🗄 Archivist** — embeds & stores new documents for next time
- **🧠 Synthesizer** — writes a grounded summary + key findings
- **✅ Auditor** — fact-checks every claim and assigns trust scores

You'll see each agent's progress as a step, followed by the answer with an
**audit scorecard** and **citations** (flagged if unsupported).

> Tip: follow-up questions like *"make it shorter"* or *"what were the sources?"*
> are answered from the last report — no re-running the swarm.
