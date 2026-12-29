#!/usr/bin/env bash
# The engine's own tests without a card (Rust), then, with --cards, the kernel tests that need the four cards and no model.
source "$(dirname "$0")/env.sh"
export ONECAT_SM70_LIB_DIR="$BUILD_DIR/cpp" CARGO_TARGET_DIR="$BUILD_DIR/cargo-test" LD_LIBRARY_PATH="$BUILD_DIR/lib:$CUDA_HOME/lib64"
if [[ "${1:-}" == --cards ]]; then
    export CUDACXX="$CUDA_HOME/bin/nvcc" PATH="$CUDA_HOME/bin:$PATH"
    tests=(test_all_to_all_turns test_rows_direct test_rows_exchange test_rows_to_cols)
    cmake --build "$BUILD_DIR/cpp" --target "${tests[@]}" -j "$JOBS"
    for t in "${tests[@]}"; do echo "== $t"; "$BUILD_DIR/cpp/$t"; done
else
    python3 -I -B tools/test_model.py
    CUDA_VISIBLE_DEVICES= ONECAT_BACKEND_LIB_DIR="$BUILD_DIR/cpp" cargo test --manifest-path engine/crates/Cargo.toml --locked -p onecat-sys -p onecat-ops -p onecat-models -p onecat-plan -p onecat-engine -j "$JOBS"
fi
