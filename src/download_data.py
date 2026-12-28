from pathlib import Path
import argparse
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / 'data/donors.csv'
URL = 'https://archive.ics.uci.edu/static/public/176/data.csv'

def load():
    if not FILE.exists():
        try:
            from ucimlrepo import fetch_ucirepo
            data = fetch_ucirepo(id=176).data
            frame = pd.concat([data.features, data.targets], axis=1)
        except Exception as exc:
            print('Доступ через ucimlrepo не удался, читаем CSV с UCI.', exc)
            frame = pd.read_csv(URL)
        assert frame.shape == (748, 5)
        FILE.parent.mkdir(exist_ok=True)
        frame.to_csv(FILE, index=False)
    return pd.read_csv(FILE)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', default='V5', choices=['V5'])
    parser.parse_args()
    print(load().head())

