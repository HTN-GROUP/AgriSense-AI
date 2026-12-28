from src.predict import predict_crop, FEATURE_COLS


class FakeModel:
    classes_ = ["rice", "maize"]

    def predict(self, X):
        return ["rice"]

    def predict_proba(self, X):
        return [[0.8, 0.2]]


def test_predict_crop():
    inputs = dict.fromkeys(FEATURE_COLS, 50.0)
    inputs["ph"] = 12.0
    result = predict_crop(FakeModel(), inputs)
    assert result["primary_crop"] == "rice"
    assert result["alternatives"] == [("maize", 0.2)]
    assert any(w.startswith("ph ") for w in result["range_warnings"])
