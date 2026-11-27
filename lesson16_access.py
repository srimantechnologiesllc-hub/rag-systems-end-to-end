"""Access control: only retrieve what the user may see.

Lesson: https://www.qlearnai.com/c/venky/rag-systems-end-to-end/16/
In production the filter runs inside the search service, before ranking.
"""
CHUNKS = [
    {"id": "hr-pto", "groups": {"all-staff"}},
    {"id": "hr-salary-bands", "groups": {"hr", "people-managers"}},
    {"id": "sec-incident-2026", "groups": {"security"}},
]


def allowed(chunk, user_groups):
    return bool(chunk["groups"] & user_groups)   # any shared group grants access


if __name__ == "__main__":
    intern = {"all-staff"}                        # from the verified sign-in token
    print([c["id"] for c in CHUNKS if allowed(c, intern)])   # ['hr-pto']
