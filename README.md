# Talent Market Scout Agent

A human-in-the-loop AI agent built with **LangGraph** and **LangChain** that turns a hiring request into an evidence-backed talent market brief (JSON + Markdown) using live job postings from the Adzuna API.

## Architecture

The agent runs as a 6-node LangGraph `StateGraph` backed by `MemorySaver`:

```text
START -> intake -> [needs clarification?]
                      ├── yes -> clarify (interrupt / Command(resume=...)) -> plan_search
                      └── no  ----------------------------------------------> plan_search
                                                                                  |
                                                                           fetch_postings
                                                                                  |
                                                           [postings < 10 & retries <= 2?]
                                                              ├── yes -> plan_search (broaden)
                                                              └── no  -> analyze_market -> generate_brief -> END