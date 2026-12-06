"""CS5487 课程项目入口：python main.py --stage eda"""

import argparse
import time

from src import data


def run_eda(_args):
    X, y = data.load_digits()
    splits = data.load_splits()
    print(f"数据文件: {data.DATA_PATH}")
    print(f"划分缓存: {data.SPLITS_PATH}")
    data.describe(X, y, splits)


STAGES = {"eda": run_eda}


def main():
    parser = argparse.ArgumentParser(description="Handwritten digit classification")
    parser.add_argument("--stage", required=True, choices=sorted(STAGES))
    parser.add_argument("--rebuild-splits", action="store_true",
                        help="忽略缓存，从 .mat 重新生成 data/splits.npz")
    args = parser.parse_args()

    if args.rebuild_splits:
        data.load_splits(rebuild=True)

    start = time.perf_counter()
    print(f"[stage] {args.stage}")
    STAGES[args.stage](args)
    print(f"[done] {args.stage} 用时 {time.perf_counter() - start:.2f}s")


if __name__ == "__main__":
    main()
