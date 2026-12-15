"""score_case: one result against its expected answer, from 0 to 1.

Each scored field counts equally, the way the pack describes them:
    decision      equal
    reason_code   one of the accepted codes
    amount        within the tolerance (null when the expected amount is null)
    key_numbers   each must be among the result's numbers (figures and amount); the share found
    must_cite     each ID must be in citations; the share found
    needs_human   equal
key_numbers and must_cite count only when the expected answer lists some.
"""


def result_numbers(result: dict) -> list[float]:
    numbers = [v for v in (result.get("figures") or {}).values() if isinstance(v, (int, float))]
    if isinstance(result.get("amount"), (int, float)):
        numbers.append(result["amount"])
    return numbers


def checks(result: dict, expected: dict) -> dict[str, float]:
    c: dict[str, float] = {}
    c["decision"] = float(result.get("decision") == expected["decision"])
    codes = expected["reason_code"] if isinstance(expected["reason_code"], list) else [expected["reason_code"]]
    c["reason_code"] = float(result.get("reason_code") in codes)
    want, got = expected.get("amount"), result.get("amount")
    if want is None:
        c["amount"] = float(got is None)
    else:
        c["amount"] = float(isinstance(got, (int, float)) and abs(got - want["value"]) <= want.get("tolerance", 0))
    numbers = result_numbers(result)
    if keys := expected.get("key_numbers"):
        c["key_numbers"] = sum(any(abs(n - k["value"]) <= k.get("tolerance", 0) for n in numbers)
                               for k in keys) / len(keys)
    if cites := expected.get("must_cite"):
        c["must_cite"] = sum(x in (result.get("citations") or []) for x in cites) / len(cites)
    c["needs_human"] = float(result.get("needs_human") == expected["needs_human"])
    return c


def score(result: dict, expected: dict) -> float:
    c = checks(result, expected)
    return round(sum(c.values()) / len(c), 4)
