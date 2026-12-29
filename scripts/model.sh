#!/usr/bin/env bash
# Gets Mistral's files at the pinned revision into $MODEL_DIR and checks each against config/model.sha256. Goes on where it stopped.
source "$(dirname "$0")/env.sh"
repo=mistralai/NemoChonk-Nano-95B-A7B-Preview
revision=001e8a39c5a0559a4da5683056bcc5547f0a2a18
mkdir -p "$MODEL_DIR"
if [[ "${1:-}" != --verify ]]; then
    need=$(( 64000000 - $(du -sk "$MODEL_DIR" | cut -f1) )) free=$(df -Pk "$MODEL_DIR" | awk 'NR == 2 {print $4}')  # in KiB
    (( free >= need )) || { echo "$MODEL_DIR needs $((need / 976563)) GB more and has $((free / 976563))." >&2; exit 1; }
    while read -r _ file; do
        [[ -e "$MODEL_DIR/$file" ]] && continue
        echo "$file"
        curl -fL -C - --retry 5 -o "$MODEL_DIR/$file.part" "https://huggingface.co/$repo/resolve/$revision/$file"
        mv "$MODEL_DIR/$file.part" "$MODEL_DIR/$file"
    done < config/model.sha256
fi
echo 'Checking the files (a minute or two).'
(cd "$MODEL_DIR" && sha256sum --quiet -c "$ROOT/config/model.sha256") ||
    { echo "A file in $MODEL_DIR is not the published one (named above). Delete that file and run scripts/model.sh again." >&2; exit 1; }
echo "The model is complete in $MODEL_DIR."
