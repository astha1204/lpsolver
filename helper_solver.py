import pulp
from typing import List, Dict, Optional

def solve_lp_ranges(
    objective: List[float],
    sense: str,
    constraints: List[Dict],
    bounds: Optional[List[List[Optional[float]]]] = None
) -> Dict:
    """Helper: Solve LP and return sensitivity ranges (shadow prices, reduced costs, slacks)."""

    num_vars = len(objective)
    prob = pulp.LpProblem("General_LP", pulp.LpMaximize if sense.lower() == "max" else pulp.LpMinimize)

    # Variables
    vars = []
    for i in range(num_vars):
        low, up = None, None
        if bounds and i < len(bounds):
            low, up = bounds[i]
        vars.append(pulp.LpVariable(f"x{i+1}", lowBound=low, upBound=up))

    # Objective
    prob += pulp.lpSum(objective[i] * vars[i] for i in range(num_vars))

    # Constraints
    for idx, cons in enumerate(constraints):
        expr = pulp.lpSum(cons["coefficients"][i] * vars[i] for i in range(num_vars))
        if cons["sign"] == "<=":
            prob += expr <= cons["rhs"], f"cons_{idx}"
        elif cons["sign"] == ">=":
            prob += expr >= cons["rhs"], f"cons_{idx}"
        elif cons["sign"] == "=":
            prob += expr == cons["rhs"], f"cons_{idx}"

    # Solve
    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    return {
        "status": pulp.LpStatus[prob.status],
        "sensitivity": {
            "reduced_costs": {v.name: v.dj for v in prob.variables()},
            "shadow_prices": {name: c.pi for name, c in prob.constraints.items()},
            "slacks": {name: c.slack for name, c in prob.constraints.items()}
        }
    }
