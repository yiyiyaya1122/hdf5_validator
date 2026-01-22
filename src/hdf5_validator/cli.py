import argparse
import json
import sys
from .validator import validate_hdf5, load_schema


def _cmd_validate(args):
    schema = args.schema
    is_valid, errors = validate_hdf5(args.h5file, schema)
    out = {"valid": is_valid, "errors": errors}

    if args.json:
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        if is_valid:
            print("VALID ✅")
        else:
            print("INVALID ❌")
            for e in errors:
                print(" -", e)
    sys.exit(0 if is_valid else 2)


def main(argv=None):
    p = argparse.ArgumentParser(prog="hdf5-validate", description="Validate HDF5 files against a schema")
    sub = p.add_subparsers(dest="cmd")

    v = sub.add_parser("validate", help="validate hdf5 file")
    v.add_argument("h5file", type=str)
    v.add_argument("schema", type=str)
    v.add_argument("--json", action="store_true", help="output JSON report")
    v.set_defaults(func=_cmd_validate)

    args = p.parse_args(argv)
    if not hasattr(args, "func"):
        p.print_help()
        return 1
    return args.func(args)


if __name__ == "__main__":
    main()
