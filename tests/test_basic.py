import pandas as pd
from synth911gen.main import generate_911_data

def test_generate_911_data_runs():
    """
    Tests that the generate_911_data function runs without errors and returns a DataFrame.
    """
    df, _, _ = generate_911_data(num_records=10)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 10
    # Check for a few key columns
    assert "call_id" in df.columns
    assert "agency" in df.columns
    assert "address" in df.columns
