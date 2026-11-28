import pandas as pd
import pytest

from src.results import align_predictions


def test_align_predictions():
    index = pd.date_range('2026-01-01', periods=3, freq='8h', tz='UTC')
    a = pd.DataFrame({'actual': [0, 1, 0], 'a': [.1, .2, .3]}, index=index)
    b = pd.DataFrame({'actual': [1, 0], 'b': [.4, .5]}, index=index[1:])
    result = align_predictions(a, b)
    assert result.index.equals(index[1:])
    assert list(result.columns) == ['actual', 'a', 'b']
    b.loc[index[1], 'actual'] = 0
    with pytest.raises(ValueError, match='labels'):
        align_predictions(a, b)


def test_duplicate_timestamps():
    a = pd.DataFrame({'actual': [0, 1]}, index=[0, 0])
    with pytest.raises(ValueError, match='Duplicate'):
        align_predictions(a)


def test_scores_single_class():
    from src.crash.downside_statistical import scores

    result = scores(pd.DataFrame({'actual': [0, 0], 'model': [.2, .3]})).iloc[0]
    assert pd.isna(result.roc_auc)
    assert pd.isna(result.average_precision)
    assert result.brier == pytest.approx(.065)
    assert result.log_loss > 0
