#!/usr/bin/env python3
"""Build the fragment vocabulary from molecular SMILES."""

import _bootstrap  # noqa: F401
from fragcond_vae.data.build_vocab import main


if __name__ == "__main__":
    main()
