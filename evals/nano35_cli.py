"""Command-line presentation shared by exercise and historical comparisons."""
import argparse
from model.nano11.sources import digest


def cli(description, pin, read, assess, candidate):
    parser = argparse.ArgumentParser(description=description)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--collect", action="store_true")
    action.add_argument("--grade", action="store_true")
    args = parser.parse_args()
    if args.collect:
        read(True)
        print("Sealed", candidate, digest(pin))
        return
    result = assess(args.grade)
    if candidate != result["candidate"] or candidate == result["baseline"]:
        raise ValueError("Unexpected comparison labels")
    print("Set total", result["baseline"], candidate, "gains losses")
    for name, row in result["scores"].items():
        if "counts" in row:
            print(name, row["total"], row["counts"][result["baseline"]], row["counts"][candidate],
                  row["raw"]["gains"], row["raw"]["losses"])
