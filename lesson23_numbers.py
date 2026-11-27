"""Lab: numbers, tables and financial documents. Parse, compute in code, check every number.

Lesson: https://www.qlearnai.com/c/venky/rag-systems-end-to-end/23/
"""
import ast, operator, re, sqlite3
from rag import llm


def parse_amount(s):
    s = s.replace("$", "").replace(",", "").strip()
    negative = s.startswith("(") and s.endswith(")")     # accounting style: (412.0) means -412.0
    value = float(s.strip("()"))
    return -value if negative else value


ROWS = [  # (quarter, line item, amount in $ thousands), as extracted from the reports
    ("2026-Q1", "Revenue", "$1,284.6"), ("2026-Q2", "Revenue", "$1,342.0"),
    ("2026-Q1", "Operating income", "(412.0)"), ("2026-Q2", "Operating income", "57.4"),
]
db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE financials (quarter TEXT, item TEXT, amount REAL)")
db.executemany("INSERT INTO financials VALUES (?, ?, ?)", [(q, i, parse_amount(a)) for q, i, a in ROWS])


def amount(item, quarter):
    return db.execute("SELECT amount FROM financials WHERE item = ? AND quarter = ?",
                      (item, quarter)).fetchone()[0]


OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.USub: operator.neg}


def calc(expr):                                   # numbers and + - * / only
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS: return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in OPS: return OPS[type(n.op)](ev(n.operand))
        raise ValueError("only numbers and + - * / are allowed")
    return ev(ast.parse(expr, mode="eval").body)


def unsupported_numbers(answer, allowed):
    found = {float(x.replace(",", "")) for x in re.findall(r"(?<![A-Za-z])-?\d[\d,]*\.?\d*", answer)}
    ok = {round(v, 2) for v in allowed}
    return sorted(v for v in found if round(v, 2) not in ok)


if __name__ == "__main__":
    print([parse_amount(x) for x in ["$1,284.6", "(412.0)", "57.4"]])   # [1284.6, -412.0, 57.4]
    q1, q2 = amount("Revenue", "2026-Q1"), amount("Revenue", "2026-Q2")
    print(q1, q2, round((q2 - q1) / q1 * 100, 2))                     # 1284.6 1342.0 4.47
    expr = llm(f"Q1 revenue {q1}, Q2 revenue {q2}. Write one arithmetic expression for percent growth. "
               "Reply with the expression only.")
    print(expr, "=", round(calc(expr), 2))
    answer = "Revenue grew 4.47% from $1,284.6K in Q1 to $1,342.0K in Q2, and margin rose 9.1 points."
    print(unsupported_numbers(answer, [q1, q2, 4.47]))               # [9.1]
