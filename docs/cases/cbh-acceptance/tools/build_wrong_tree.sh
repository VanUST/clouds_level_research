#!/bin/sh
# Build the named wrong-product tree for the acceptance red.
# Usage: sh docs/cases/cbh-acceptance/tools/build_wrong_tree.sh [/tmp/target]
# Then:  cd /tmp/target && python docs/cases/cbh-acceptance/test_cbh_acceptance.py
# The driver must FAIL there (exit 1); the green is measured on the real product.
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
TARGET=${1:-/tmp/cbh-wrong-product}
rm -rf "$TARGET"
mkdir -p "$TARGET/src/cbh" "$TARGET/docs/cases"
cp -a "$HERE/wrong_product/src/cbh/__init__.py" "$TARGET/src/cbh/__init__.py"
cp -a "$HERE/wrong_product/src/cbh/archive_benchmark" "$TARGET/src/cbh/archive_benchmark"
cp -a "$HERE/test_cbh_acceptance.py" "$HERE/fixtures" "$HERE/expected" \
      "$TARGET/docs/cases/"
mkdir -p "$TARGET/docs/cases/cbh-acceptance"
mv "$TARGET/docs/cases/test_cbh_acceptance.py" "$TARGET/docs/cases/cbh-acceptance/"
mv "$TARGET/docs/cases/fixtures" "$TARGET/docs/cases/cbh-acceptance/"
mv "$TARGET/docs/cases/expected" "$TARGET/docs/cases/cbh-acceptance/"
echo "$TARGET"
