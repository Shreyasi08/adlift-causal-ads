import numpy as np
import pandas as pd

from adlift.stats.balance import balance_table, standardized_mean_difference


def test_smd_known_value() -> None:
    a, b = np.array([1.0, 2.0, 3.0]), np.array([0.0, 1.0, 2.0])
    assert np.isclose(standardized_mean_difference(a, b), 1.0)
    assert standardized_mean_difference(np.ones(3), np.ones(3)) == 0.0


def test_balance_table_expands_categoricals() -> None:
    df = pd.DataFrame(
        {
            "treatment": [1, 1, 0, 0],
            "dev": pd.Categorical(["a", "b", "a", "b"]),
            "x": [1.0, 2.0, 1.0, 2.0],
        }
    )
    bal = balance_table(df, ["dev", "x"])
    assert set(bal.covariate) == {"dev=a", "dev=b", "x"}
    assert np.allclose(bal.smd, 0.0)
