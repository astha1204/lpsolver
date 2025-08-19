from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from solver import solve_lp_general
from helper_solver import solve_lp_ranges
from combined_solver import solve_lp_with_ranges   # ✅ new import

app = FastAPI(title="General LP Solver with PuLP")

# Request models
class Constraint(BaseModel):
    coefficients: List[float]
    sign: str
    rhs: float

class LPRequest(BaseModel):
    objective: List[float]
    sense: str
    constraints: List[Constraint]
    bounds: Optional[List[List[Optional[float]]]] = None


@app.post("/solve")
def solve_lp(req: LPRequest):
    return solve_lp_general(
        objective=req.objective,
        sense=req.sense,
        constraints=[c.dict() for c in req.constraints],
        bounds=req.bounds
    )


@app.post("/update_ranges")
def update_ranges(request: LPRequest):
    """Helper API: Update ranges/sensitivity based on new constraints"""
    try:
        return solve_lp_ranges(
            request.objective,
            request.sense,
            [c.dict() for c in request.constraints],
            request.bounds
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/solve_with_ranges")
def solve_with_ranges(request: LPRequest):
    """Combined API: Return both solution + sensitivity in one response"""
    try:
        return solve_lp_with_ranges(
            request.objective,
            request.sense,
            [c.dict() for c in request.constraints],
            request.bounds
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
