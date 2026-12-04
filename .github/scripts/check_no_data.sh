#!/usr/bin/env bash
# Fails if anything that could hold case data or locality identities is tracked in git. The data, results, page data
# (app/data/) and secrets live outside the repository (see README); this keeps it that way.
set -euo pipefail
fail=0
bad=$(git ls-files | grep -E '\.(csv|tsv|gz|zip|tgz|npz|npy|parquet|feather|xlsx?|shp|dbf|shx|prj|pt)$|^app/data/|^data/|^results/|secrets|locality_codes|mask_key|jitter_seed' \
      | grep -vE '^shapefile/legal_amazon_(states|municipalities)\.rds$' || true)
if [ -n "$bad" ]; then echo "Data-like files are tracked:"; echo "$bad"; fail=1; fi
rds=$(git ls-files '*.rds' | grep -vE '^shapefile/legal_amazon_(states|municipalities)\.rds$' || true)
if [ -n "$rds" ]; then echo "Unexpected .rds files are tracked:"; echo "$rds"; fail=1; fi
# SIVEP locality ids (6-digit municipality + "_" + number), e.g. 130260_12
ids=$(git ls-files -z | xargs -0 grep -IlE '"?[0-9]{6}_[0-9]{1,5}"?' -- 2>/dev/null | grep -v '^.github/scripts/check_no_data.sh$' || true)
if [ -n "$ids" ]; then echo "Files contain what look like SIVEP locality ids:"; echo "$ids"; fail=1; fi
big=$(git ls-files -z | xargs -0 -I{} sh -c 'f="{}"; s=$(wc -c < "$f"); [ "$s" -gt 6000000 ] && echo "$f ($s bytes)"' || true)
if [ -n "$big" ]; then echo "Files over 6 MB are tracked:"; echo "$big"; fail=1; fi
[ "$fail" -eq 0 ] && echo "No data files, locality ids or large files tracked."
exit "$fail"
