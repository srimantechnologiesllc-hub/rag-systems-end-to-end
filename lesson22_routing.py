"""Routing across sources: counting questions go to SQL, not to vector search.

Lesson: https://www.qlearnai.com/c/venky/rag-systems-end-to-end/22/
The lesson's GraphRAG comparison is a sketch over a ticket index, so it isn't repeated here.
"""
import sqlite3
from rag import llm

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE tickets (office TEXT, category TEXT, opened TEXT)")
db.executemany("INSERT INTO tickets VALUES (?, ?, ?)", [
    ("Denver", "vpn", "2026-10-03"), ("Denver", "vpn", "2026-10-11"),
    ("Denver", "printer", "2026-10-12"), ("Boston", "vpn", "2026-10-05"),
    ("Denver", "wifi", "2026-10-20"), ("Denver", "vpn", "2026-09-28"),
])


def ticket_counts(office, since):
    rows = db.execute(
        "SELECT category, COUNT(*) FROM tickets WHERE office = ? AND opened >= ? "
        "GROUP BY category ORDER BY COUNT(*) DESC, category", (office, since))
    return rows.fetchall()


ROUTES = {
    "policies": "rules, limits and how-to steps from policy documents",
    "tickets": "counts, totals and trends from the IT ticket database",
    "themes": "broad themes or summaries across many documents",
}


def route(question):
    options = "\n".join(f"- {name}: {use}" for name, use in ROUTES.items())
    choice = llm(f"Pick the one best source.\n{options}\n\nQuestion: {question}\n"
                 "Reply with the source name only.").strip()
    return choice if choice in ROUTES else "policies"   # safe default


if __name__ == "__main__":
    print(ticket_counts("Denver", "2026-10-01"))   # [('vpn', 2), ('printer', 1), ('wifi', 1)]
    print(route("How many VPN tickets did Denver open in October?"))   # tickets
