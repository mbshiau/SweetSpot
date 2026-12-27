import argparse

from app import pro_library


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.pro_library")
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add", help="Add a finished analysis to the built-in pros.")
    add.add_argument("analysis_id")
    add.add_argument("--name", required=True)
    add.add_argument("--source", help="Where the clip came from, shown in the app.")
    add.add_argument("--angles", nargs="+", metavar="ANALYSIS_ID",
                     help="Other analyses of the same player serving, filmed from other sides, to build the 3D from.")
    add.add_argument("--default-serve", type=int, help="The serve to compare with first (numbered from 1).")
    sub.add_parser("list", help="List the built-in pros.")
    args = parser.parse_args()

    if args.command == "add":
        folder = pro_library.add(args.analysis_id, args.name, args.source, args.angles, args.default_serve)
        print(f"Added {args.name} -> {folder}")
    else:
        for p in pro_library.all_pros():
            print(f"{p['id']}: {p['name']} ({len(p['result']['serves'])} serves, {p['camera_view']} view)")


if __name__ == "__main__":
    main()
