import pulp
from typing import List, Dict, Optional

def solve_lp_with_ranges(
    objective: List[float],
    sense: str,
    constraints: List[Dict],
    bounds: Optional[List[List[Optional[float]]]] = None
) -> Dict:
    """Solve LP and return both solution and sensitivity analysis."""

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
        "objective_value": pulp.value(prob.objective),
        "variables": {f"x{i+1}": v.value() for i, v in enumerate(vars)},
        "sensitivity": {
            "reduced_costs": {v.name: v.dj for v in prob.variables()},
            "shadow_prices": {name: c.pi for name, c in prob.constraints.items()},
            "slacks": {name: c.slack for name, c in prob.constraints.items()}
        }
    }
def clean_floats(data, tol=1e-6):
    """
    Recursively clean floating point numbers in dict/list:
    If |value| < tol, replace with 0.
    """
    if isinstance(data, dict):
        return {k: clean_floats(v, tol) for k, v in data.items()}
    elif isinstance(data, list):
        return [clean_floats(v, tol) for v in data]
    elif isinstance(data, float):
        return 0 if abs(data) < tol else round(data, 6)  # round for nicer display
    else:
        return data
