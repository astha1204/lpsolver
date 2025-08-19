# solver.py
import pulp
from typing import List, Dict, Optional

def solve_lp_general(
    objective: List[float],
    sense: str,
    constraints: List[Dict],
    bounds: Optional[List[List[Optional[float]]]] = None
) -> Dict:
    """
    Solve a general LP problem using PuLP.

    Parameters:
    - objective: List of coefficients for objective function [c1, c2, ..., cn]
    - sense: "max" or "min"
    - constraints: List of dicts, each with keys:
        - coefficients: List of floats [a1, a2, ..., an]
        - sign: "<=", ">=", or "="
        - rhs: float
    - bounds: Optional list of [low, up] bounds for each variable

    Returns:
    - Dict with status, optimal objective value, and variable assignments
    """

    num_vars = len(objective)

    # Define problem
    if sense.lower() == "max":
        prob = pulp.LpProblem("General_LP", pulp.LpMaximize)
    else:
        prob = pulp.LpProblem("General_LP", pulp.LpMinimize)

    # Create variables
    vars = []
    for i in range(num_vars):
        low = None
        up = None
        if bounds and i < len(bounds):
            low, up = bounds[i]
        vars.append(pulp.LpVariable(f"x{i+1}", lowBound=low, upBound=up))

    # Objective function
    prob += pulp.lpSum(objective[i] * vars[i] for i in range(num_vars))

    # Constraints
    for cons in constraints:
        expr = pulp.lpSum(cons["coefficients"][i] * vars[i] for i in range(num_vars))
        if cons["sign"] == "<=":
            prob += expr <= cons["rhs"]
        elif cons["sign"] == ">=":
            prob += expr >= cons["rhs"]
        elif cons["sign"] == "=":
            prob += expr == cons["rhs"]
        else:
            raise ValueError(f"Invalid sign {cons['sign']}")

    # Solve
    prob.solve()

    return {
        "status": pulp.LpStatus[prob.status],
        "objective_value": pulp.value(prob.objective),
        "variables": {f"x{i+1}": v.value() for i, v in enumerate(vars)}
    }
