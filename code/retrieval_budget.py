"""Select confidence thresholds under empirical SciFact calibration budgets.

Uses the saved Module 5 sweep. No inference or development labels are needed.
"""

import argparse
import json
from pathlib import Path


def compare_budgets(sweep, calibration_size, budgets):
    unrestricted = max(sweep, key=selection_key)
    results = []
    for budget in budgets:
        maximum = calibration_size * budget // 100
        candidates = [row for row in sweep if row['retrieval_count'] <= maximum]
        selected = max(candidates, key=selection_key)
        results.append({
            'budget_percent': budget,
            'maximum_retrievals': maximum,
            **selected,
            'observed_percent': 100 * selected['retrieval_count'] / calibration_size,
            'macro_f1_gap_to_unrestricted': unrestricted['macro_f1'] - selected['macro_f1'],
        })
    return results


def selection_key(row):
    return row['macro_f1'], -row['retrieval_count'], -row['threshold']


def main():
    default_source = Path(__file__).resolve().parents[1] / 'project_module5' / 'observed_results.json'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=default_source)
    args = parser.parse_args()
    source = json.loads(args.source.read_text(encoding='utf-8'))
    sweep = source['calibration'] if 'calibration' in source else source['calibration_sweep']
    # Scores lie in [0, 1], so a threshold above 1 retrieves every case.
    size = next(row['retrieval_count'] for row in sweep if row['threshold'] > 1)
    if not size or not all(0 <= row['retrieval_count'] <= size for row in sweep):
        raise ValueError('Invalid calibration retrieval counts')
    rows = compare_budgets(sweep, size, [0, 25, 50, 75, 100])
    print(f'Calibration subset: {size} claims. Offline threshold selection only.')
    print('Limit   Cap   Threshold   Retrieved     Macro-F1   Gap to unrestricted')
    for row in rows:
        print(f"{row['budget_percent']:>3}% {row['maximum_retrievals']:>5} "
              f"{row['threshold']:>11.7g} {row['retrieval_count']:>6}/{size:<5} "
              f"{row['macro_f1']:>9.4f} {row['macro_f1_gap_to_unrestricted']:>14.4f}")


if __name__ == '__main__':
    main()
