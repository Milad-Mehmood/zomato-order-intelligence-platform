"""Check relationships between generated files without training another model."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error

from src.features import RAW_FEATURES, build_features


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    train, test = [pd.read_csv(f'data/{name}.csv') for name in ('train', 'test')]
    assert set(train.order_id).isdisjoint(test.order_id)
    assert pd.concat([train, test]).order_id.is_unique
    assert len(train) == 9568 and len(test) == 2392
    for name, frame in [('train', train), ('test', test)]:
        clean = pd.read_csv(f'data/{name}_imputed.csv')
        assert frame.order_id.equals(clean.order_id)
        assert not clean.isna().any().any()
        for column in ('distance_km', 'prep_time_min', 'rider_load', 'weather'):
            value = train[column].mode().iat[0] if column == 'weather' else train[column].median()
            assert clean[column].equals(frame[column].fillna(value))
    print('Distinct orders and training-only imputation verified')

    log = pd.read_csv('experiments/experiment_log.csv')
    assert log.data_version.eq(digest('data/train.csv')).all()
    final = log.run_id.eq('FINAL')
    assert final.sum() == 1 and len(log) >= 12
    for field in ('test_rmse', 'test_mae', 'test_r2'):
        assert log[field].notna().equals(final)
    assert not {'delivery_time_min', 'refund_issued', 'cancelled', 'order_id'} & set(RAW_FEATURES)
    for name in ('eta', 'cancel'):
        path = Path(f'models/{name}_pipeline.joblib')
        assert path.stat().st_size < 25_000_000
        model = joblib.load(path)
        step = model.steps[0][1]
        assert step.func is build_features
        assert step.kw_args['freq_counts'] == train.restaurant_id.value_counts().to_dict()
        if name == 'eta':
            rmse = root_mean_squared_error(test.delivery_time_min, model.predict(test[RAW_FEATURES]))
            assert abs(rmse - log.loc[final, 'test_rmse'].item()) < 1e-9
            assert digest(path) in Path('reports/partB_eta_model.md').read_text()
            print('ETA matches FINAL and report digest', rmse)
        else:
            scores = model.predict_proba(test[RAW_FEATURES])[:, 1]
    sweep = pd.read_csv('experiments/cancel_cost_sweep.csv')
    np.testing.assert_allclose(sweep.threshold, np.arange(5, 96) / 100)
    np.testing.assert_allclose(sweep.cost_per_1000, (120*sweep.FN + 15*sweep.FP)*1000/len(train))
    config = json.loads(Path('models/cancel_threshold.json').read_text())
    assert abs(sweep.loc[sweep.cost_per_1000.idxmin(), 'threshold'] - config['threshold']) < 1e-9
    y = test.cancelled.to_numpy()
    flags = scores >= config['threshold']
    cost = ((flags & (y == 0)).sum()*15 + (~flags & (y == 1)).sum()*120)*1000/len(test)
    report = Path('reports/partB_cancel_risk.md').read_text()
    assert f'{cost:.6f}' in report
    print('91 threshold costs verified. Test PR-AUC and cost', average_precision_score(y, scores), cost)
    assert Path('models/cancel_mlp.pt').stat().st_size < 25_000_000
    for script in ('partA', 'partB_eta', 'partB_cancel', 'partB_neural', 'partC', 'partD', 'partE'):
        assert list(Path('scripts').glob(script + '*.py'))
    print('Model sizes and script inventory passed')


if __name__ == '__main__':
    main()
