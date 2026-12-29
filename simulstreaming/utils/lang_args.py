"""Language options shared by all entry points, so that they have the same names everywhere."""
import argparse


def _names(sides):
    return [f"--{side}-{word}" for side in sides for word in ("lang", "lan", "language")]


SRC_NAMES = _names(["src", "source"])
TGT_NAMES = _names(["tgt", "target"])


def _add(parser, names, dest, **kwargs):
    kwargs["help"] += f" Aliases: {', '.join(names[1:])}."
    parser.add_argument(names[0], dest=dest, type=str, **kwargs)
    # The aliases are a separate, hidden option. Otherwise -h would repeat the choices for each of them.
    kwargs.update(help=argparse.SUPPRESS, default=argparse.SUPPRESS)
    parser.add_argument(*names[1:], dest=dest, type=str, **kwargs)


def add_src_lang(parser, dest, extra_names=(), **kwargs):
    """--src-lang and its aliases, plus extra_names. kwargs are for add_argument, help is required."""
    _add(parser, SRC_NAMES + list(extra_names), dest, **kwargs)


def add_tgt_lang(parser, dest, **kwargs):
    """--tgt-lang and its aliases. kwargs are for add_argument, help is required."""
    _add(parser, TGT_NAMES, dest, **kwargs)
