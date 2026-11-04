"""Generate a LINGO exponential-smoothing goal-programming model.

Python 3.10+, no external packages. Run: python generate_lingo_model.py
The generated model is saved beside this script as exponential_smoothing.lng.
This script generates the model; it does not run the LINGO optimizer.
"""

import math
from numbers import Real
from pathlib import Path


# Edit this list. All observations, including the last one, enter the errors.
DEMAND = [
28.9500,
28.2000,
27.5000,
26.7500,
26.6300,
26.4100,
26.3900,
26.1900,
25.9000,
25.8500,
25.6500,
26.0000,
26.6500,
26.8000,
27.1000
]

# Default initial-forecast candidates preserve the supplied model.
# First three candidates: 100, 110, 111.
# Final candidate: geometric mean of the first two demands.
INITIAL_CANDIDATES=[]
INITIAL_CANDIDATES.append((DEMAND[0]+DEMAND[1])/2)
INITIAL_CANDIDATES.append((DEMAND[0]+DEMAND[1]+DEMAND[2])/3)
INITIAL_CANDIDATES.append((DEMAND[0]*DEMAND[1])**0.5)


INCLUDE_GEOMETRIC_MEAN = True

# The supplied model has no upper bound on a. True adds a <= 1.
BOUND_ALPHA_TO_ONE = False


def number(value):
    """Convert finite real numbers to LINGO numeric literals."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f'Expected a real number, received {value!r}.')
    value = float(value)
    if not math.isfinite(value):
        raise ValueError('Values must be finite.')
    if value == 0:
        return '0'
    return format(value, '.15g')


def generate_lingo_model(
    demand,
    initial_candidates=(100, 110, 111),
    include_geometric_mean=True,
    bound_alpha_to_one=False,
):
    """Build the model for an arbitrary-length nonnegative demand list.

    Candidate forecasts are discrete choices, not fitted continuous weights.
    The geometric candidate uses the first two entries in demand.
    MSE and MAD retain the original variable names, but contain sums, not means.
    Continuous variables retain LINGO's default nonnegative domains.
    """
    values = list(demand)
    if not values:
        raise ValueError('The demand list cannot be empty.')
    actuals = [number(value) for value in values]
    if any(float(value) < 0 for value in values):
        raise ValueError('Demand values must be nonnegative.')
    candidates = list(initial_candidates)
    terms = [number(value) for value in candidates]
    if any(float(value) < 0 for value in candidates):
        raise ValueError('Initial forecast candidates must be nonnegative.')
    if include_geometric_mean:
        if len(values) < 2:
            raise ValueError('The geometric-mean candidate requires two demands.')
        terms.append(f'({actuals[0]}*{actuals[1]})^0.5')
    if not terms:
        raise ValueError('Provide at least one initial-forecast candidate.')

    n, k = len(values), len(terms)
    lines = ['MODEL:', '', 'min = d1p + d2p;', '']
    if bound_alpha_to_one:
        lines.extend(['a <= 1;', ''])

    initial = ' + '.join(f'{term}*y{j}' for j, term in enumerate(terms, 1))
    lines.extend([f'f1 = {initial};', ''])

    # Forecast for period t uses demand from period t-1.
    for t in range(2, n + 1):
        previous_actual = actuals[t - 2]
        lines.append(f'f{t} = {previous_actual}*a + (1-a)*f{t-1};')
    lines.append('')

    # Every observed demand, including the last, has its own residual.
    for t, actual in enumerate(actuals, 1):
        lines.append(f'e{t}p-e{t}m = {actual}-f{t};')
    lines.extend(['', 'mse = ('])
    for t in range(1, n + 1):
        prefix = '    ' if t == 1 else '  + '
        lines.append(f'{prefix}(e{t}p+e{t}m)^2')
    lines.extend([');', '', '+'.join(f'y{j}' for j in range(1,k+1))+' = 1;',
                  '', 'mse = 0 + d1p-d1m;', '', 'mad ='])
    for t in range(1, n + 1):
        prefix = '    ' if t == 1 else '  + '
        suffix = ';' if t == n else ''
        lines.append(f'{prefix}@ABS(e{t}p-e{t}m){suffix}')
    lines.extend(['', 'mad = 0 + d2p-d2m;', ''])
    lines.extend(f'@BIN(y{j});' for j in range(1, k + 1))
    lines.extend(['', 'END', ''])
    return '\n'.join(lines)


def main():
    model = generate_lingo_model(
        DEMAND,
        initial_candidates=INITIAL_CANDIDATES,
        include_geometric_mean=INCLUDE_GEOMETRIC_MEAN,
        bound_alpha_to_one=BOUND_ALPHA_TO_ONE,
    )
    print(model)
    # Notebook users can call generate_lingo_model(DATA) directly.
    directory = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
    destination = directory / 'exponential_smoothing.lng'
    destination.write_text(model, encoding='ascii')
    print(f'Saved LINGO model: {destination}')
    return model


if __name__ == '__main__':
    main()