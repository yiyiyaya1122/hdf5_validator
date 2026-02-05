import argparse
import json
import sys
import os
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


# ---- data tool commands -------------------------------------------------
from .data_tools import (
    find_all_hdf5,
    check_image_decoding,
    check_cam_name,
    compress_dataset,
    hdf5_to_dict,
    filter_data_by_std,
    print_hdf5_structure,
    convert_annotation,
)


def _cmd_find(args):
    files = find_all_hdf5(args.dir, skip_mirrored_data=not args.no_skip)
    for f in files:
        print(f)


def _cmd_check_images(args):
    if os.path.isdir(args.path):
        files = find_all_hdf5(args.path)
        for f in files:
            ok = check_image_decoding(f, camera_names=args.cams)
            print(f, 'OK' if ok else 'BAD')
    else:
        ok = check_image_decoding(args.path, camera_names=args.cams)
        print(args.path, 'OK' if ok else 'BAD')


def _cmd_compress(args):
    compress_dataset(args.input, args.output, jpeg_quality=args.quality)
    print('Written', args.output)


def _cmd_filter(args):
    # path is directory containing dataset folders
    dlist = [args.path]
    filelist_dicts = hdf5_to_dict(dlist)
    filtered, stats = filter_data_by_std(filelist_dicts, threshold=args.std)
    print('Stats:', stats)
    for it in filtered:
        print('Outlier:', it['file_path'], it['frame_length'])


def _cmd_print_structure(args):
    print_hdf5_structure(args.h5file)


def _cmd_embed(args):
    convert_annotation(args.input_json, args.output_pkl, model_name_or_path=args.model)
    print('Saved embeddings to', args.output_pkl)


def main(argv=None):
    p = argparse.ArgumentParser(prog="hdf5-validate", description="Validate HDF5 files against a schema")
    sub = p.add_subparsers(dest="cmd")

    v = sub.add_parser("validate", help="validate hdf5 file")
    v.add_argument("h5file", type=str)
    v.add_argument("schema", type=str)
    v.add_argument("--json", action="store_true", help="output JSON report")
    v.set_defaults(func=_cmd_validate)

    # data tool parsers
    f = sub.add_parser("find", help="find hdf5 files under a directory")
    f.add_argument("dir", type=str)
    f.add_argument("--no-skip", action='store_true', help='do not skip mirrored/mirror files')
    f.set_defaults(func=_cmd_find)

    ci = sub.add_parser("check-images", help="check if images decode correctly")
    ci.add_argument("path", type=str, help='hdf5 file or folder')
    ci.add_argument("--cams", nargs='+', default=None)
    ci.set_defaults(func=_cmd_check_images)

    comp = sub.add_parser("compress", help="compress hdf5 images using JPEG")
    comp.add_argument("input", type=str)
    comp.add_argument("output", type=str)
    comp.add_argument("--quality", type=int, default=70)
    comp.set_defaults(func=_cmd_compress)

    filt = sub.add_parser("filter-frame-length", help="filter datasets by frame length statistics")
    filt.add_argument("path", type=str, help='directory containing dataset folders')
    filt.add_argument("--std", type=float, default=2.0)
    filt.set_defaults(func=_cmd_filter)

    ps = sub.add_parser("print-structure", help="print HDF5 structure (JSON)")
    ps.add_argument("h5file", type=str)
    ps.set_defaults(func=_cmd_print_structure)

    emb = sub.add_parser("embed-annotation", help="convert annotation JSON to embeddings (requires transformers/torch)")
    emb.add_argument("input_json", type=str)
    emb.add_argument("output_pkl", type=str)
    emb.add_argument("--model", type=str, default=None)
    emb.set_defaults(func=_cmd_embed)

    args = p.parse_args(argv)
    if not hasattr(args, "func"):
        p.print_help()
        return 1
    return args.func(args)


if __name__ == "__main__":
    main()
