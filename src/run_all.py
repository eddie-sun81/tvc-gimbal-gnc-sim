"""Full pipeline: tolerance stack -> analyses -> Monte Carlo -> figures -> docs."""
from . import analysis, make_docs, monte_carlo, plots, tolerance_stack
from .results_io import SUMMARY


def main():
    if SUMMARY.exists():
        SUMMARY.unlink()
    tolerance_stack.main()
    analysis.main()
    monte_carlo.main()
    plots.main()
    make_docs.main()


if __name__ == "__main__":
    main()
