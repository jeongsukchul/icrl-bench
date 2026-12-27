# Source the same archived software environment used for the E20 controller.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
repo=$PWD
base=$repo/runs/track_a_1215
res=$base/action_match
p=$repo/studies/action_match
tra=$base/transfer_interventions_1217
source "$tra/env.sh"
export PYTHONPATH="$repo/studies/latent_value:$tra/estimator:$tra/estimator/code/src:$tra/estimator/code/tools:$PYTHONPATH"
export TMPDIR="$res/tmp" JAX_COMPILATION_CACHE_DIR="$base/latent_value_1218/cache"
cd "$repo"
