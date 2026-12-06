import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import model  # noqa: E402


def test_data_loads_cleanly():
    df = model.load()
    assert len(df) == 1470
    assert df["Left"].sum() == 237
    for col in model.DROP_CONSTANT:
        assert col not in df


def test_protected_characteristics_are_not_model_features():
    features = set(model.NUMERIC + model.CATEGORICAL)
    assert not features & set(model.PROTECTED)


def test_saved_results_are_sensible():
    out = json.loads((ROOT / "reports/model.json").read_text())
    best = out["chosen_model"]
    assert out["cv_results"][best]["roc_auc"] > 0.75
    assert out["top_decile_lift"] > 2
    assert out["odds_ratios"]["OverTime_Yes"] > 1
