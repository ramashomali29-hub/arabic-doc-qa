"""Jordan personal income tax for a resident individual, calculated in code.

LLMs make arithmetic mistakes, so the agent calls this function instead of calculating.
Rates and exemptions: Income Tax Law No. 34 of 2014 as amended, Articles 9 and 11
(2020 onward), cross-checked with PwC Worldwide Tax Summaries (Jordan).
"""
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal

BRACKETS = [  # (size of the bracket in JOD, rate)
    (Decimal(5000), Decimal("0.05")),
    (Decimal(5000), Decimal("0.10")),
    (Decimal(5000), Decimal("0.15")),
    (Decimal(5000), Decimal("0.20")),
    (Decimal(980000), Decimal("0.25")),  # up to 1,000,000
    (None, Decimal("0.30")),
]
PERSONAL_EXEMPTION = Decimal(9000)
DEPENDENTS_EXEMPTION = Decimal(9000)  # the same whatever the number of dependents
EXPENSE_CAP = Decimal(1000)           # taxpayer, spouse, and each child
CHILDREN_EXPENSE_CAP = Decimal(3000)
CONTRIBUTION_OVER = Decimal(200000)   # 1% national contribution above this
CONTRIBUTION_RATE = Decimal("0.01")


def _money(x):
    return str(x.quantize(Decimal("0.01"), ROUND_HALF_UP))


def _whole_dinars(x):
    """Article 11(e): taxable income and tax are rounded down to the dinar."""
    return x.to_integral_value(ROUND_DOWN)


def income_tax(annual_income, has_dependents=False, taxpayer_expenses=0,
               spouse_expenses=0, children=0, children_expenses=0):
    """Return the exemptions, the tax in each bracket, and the total (all amounts in JOD)."""
    values = [Decimal(str(v)) for v in (annual_income, taxpayer_expenses, spouse_expenses,
                                        children, children_expenses)]
    if any(not v.is_finite() or v < 0 for v in values):
        raise ValueError("Amounts must be zero or more")
    income, own, spouse, kids, kids_exp = values

    expenses = (min(own, EXPENSE_CAP) + min(spouse, EXPENSE_CAP)
                + min(kids_exp, kids * EXPENSE_CAP, CHILDREN_EXPENSE_CAP))
    dependents = DEPENDENTS_EXEMPTION if has_dependents else Decimal(0)
    exemptions = PERSONAL_EXEMPTION + dependents + expenses
    taxable = _whole_dinars(max(income - exemptions, Decimal(0)))

    left, tax, rows = taxable, Decimal(0), []
    for size, rate in BRACKETS:
        part = left if size is None else min(left, size)
        if part <= 0:
            break
        rows.append({"amount": _money(part), "rate_percent": str(int(rate * 100)), "tax": _money(part * rate)})
        tax += part * rate
        left -= part
    tax = _whole_dinars(tax)
    contribution = max(taxable - CONTRIBUTION_OVER, Decimal(0)) * CONTRIBUTION_RATE
    total = tax + contribution
    return {
        "annual_income": _money(income),
        "personal_exemption": _money(PERSONAL_EXEMPTION),
        "dependents_exemption": _money(dependents),
        "expenses_exemption": _money(expenses),
        "total_exemptions": _money(exemptions),
        "taxable_income": _money(taxable),
        "brackets": rows,
        "income_tax": _money(tax),
        "national_contribution": _money(contribution),
        "total_tax": _money(total),
        "average_per_month": _money(total / 12),
        "note": "Estimate for a resident individual, 2020 onward. Social security and other deductions are not included.",
    }
