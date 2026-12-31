"""Patient sampling that guarantees enough contradicted cases per regime."""

import pandas as pd


class InsufficientPatientsError(ValueError):
    """Raised when a stratum has fewer patients than the plan asks for."""


def stratified_sample(
    prepared: pd.DataFrame,
    n_contradicted: int,
    n_control: int,
    seed: int,
) -> pd.DataFrame:
    """Draw a fixed number of contradicted and uncontradicted patients.

    Ground-truth contradictions depend on the regime's threshold, so the strata
    are defined on the prepared frame for one regime. A random sample of 200 gives
    only about 19 contradicted patients under the 30 mL/min cut-off, which is too
    few for a stable compliance estimate. Metrics are computed within each stratum
    (compliance among contradicted, false alerts among the rest), so this design
    changes the precision of those estimates and not their expected value.
    """
    if n_contradicted < 0 or n_control < 0:
        raise ValueError("Stratum sizes must be non-negative.")

    # A missing label means no recorded contradiction, so it joins the control stratum.
    has_contradiction = prepared["gtcontradictions"].fillna("[]").astype(str).str.strip() != "[]"
    contradicted = prepared[has_contradiction]
    controls = prepared[~has_contradiction]

    if len(contradicted) < n_contradicted:
        raise InsufficientPatientsError(
            f"Requested {n_contradicted} contradicted patients but only "
            f"{len(contradicted)} exist for this regime."
        )
    if len(controls) < n_control:
        raise InsufficientPatientsError(
            f"Requested {n_control} control patients but only {len(controls)} exist."
        )

    parts = [
        contradicted.sample(n=n_contradicted, random_state=seed),
        controls.sample(n=n_control, random_state=seed),
    ]
    return pd.concat(parts).reset_index(drop=True)
