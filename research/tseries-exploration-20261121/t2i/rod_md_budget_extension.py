"""Extend the short-MD budget sweep with nine new configurations."""
from . import rod_md_budget as run


if __name__ == "__main__":
    run.OUT = run.pilot.R / "rod-md-budget-extension"
    run.CASES = ((2, 2, (0,)), (5, 2, (0,)), (10, 2, (0,)), (15, 2, (0,)),
                 (2, 1, (0, 1)), (5, 1, (0, 1)), (5, 2, (0, 1)), (15, 2, (0, 1)),
                 (20, 2, (0, 1)), (25, 2, (0, 1)))
    run.main()
