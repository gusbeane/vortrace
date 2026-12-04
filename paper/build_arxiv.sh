#!/usr/bin/env bash
# Build an arXiv-ready LaTeX tarball from paper.md.
#
# Usage (from anywhere):  paper/build_arxiv.sh [output_dir]
#
# Produces, in output_dir (default: paper/arxiv_build/):
#   vortrace_arxiv.tar.gz  -- upload this to arXiv (vortrace.tex + figures)
#   vortrace.pdf           -- the PDF compiled from that tarball, for checking
#
# Only Docker is required: both the Markdown -> LaTeX conversion (inara) and
# the LaTeX compile run inside the same pinned openjournals/inara image.
set -euo pipefail

# Pinned inara image (built 2026-06-10, pandoc 3.6.4). Update deliberately.
INARA_IMAGE="openjournals/inara@sha256:a0414b8b72fd8923917ede614d340d98dc7aa3102aabc2e955e9c02a6100fd62"

PAPER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="$(mkdir -p "${1:-$PAPER_DIR/arxiv_build}" && cd "${1:-$PAPER_DIR/arxiv_build}" && pwd)"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

docker_run() {
    docker run --rm --platform linux/amd64 -v "$1":/data -w /data \
        -u "$(id -u):$(id -g)" "${@:2}"
}

# 1. Markdown -> LaTeX (inara's "preprint" format: plain article class,
#    no JOSS branding or draft watermark, references inlined by citeproc).
mkdir -p "$WORK/src/yt_comparison"
cp "$PAPER_DIR/paper.md" "$PAPER_DIR/paper.bib" "$WORK/src/"
cp "$PAPER_DIR"/yt_comparison/*.pdf "$WORK/src/yt_comparison/"
docker_run "$WORK/src" "$INARA_IMAGE" -o preprint paper.md

# inara's preprint template predates pandoc 3.2.1, which wraps figures in
# \pandocbounded without the template defining it. The template already
# scales graphics to the text width, so a pass-through definition suffices.
TEX="$WORK/src/paper.preprint.tex"
grep -q '\\pandocbounded' "$TEX"
if ! grep -q 'commands*{\\pandocbounded}' "$TEX"; then
    sed -i.bak 's/^\\begin{document}$/\\providecommand{\\pandocbounded}[1]{#1}\
&/' "$TEX"
fi

# Fail on unresolved citations (citeproc renders them as "key?" in bold).
if grep -q 'textbf{[A-Za-z0-9_:-]*?}' "$TEX"; then
    echo "ERROR: unresolved citation(s):" >&2
    grep -o 'textbf{[A-Za-z0-9_:-]*?}' "$TEX" >&2
    exit 1
fi

# 2. Stage the upload directory and tar it.
mkdir -p "$WORK/upload/yt_comparison"
cp "$TEX" "$WORK/upload/vortrace.tex"
cp "$WORK"/src/yt_comparison/*.pdf "$WORK/upload/yt_comparison/"
tar -czf "$OUT_DIR/vortrace_arxiv.tar.gz" -C "$WORK/upload" vortrace.tex yt_comparison

# 3. Verify: compile from a clean extract of the tarball with pdflatex
#    (arXiv's default engine); fail on errors or undefined references.
mkdir -p "$WORK/check"
tar -xzf "$OUT_DIR/vortrace_arxiv.tar.gz" -C "$WORK/check"
docker_run "$WORK/check" --entrypoint latexmk "$INARA_IMAGE" \
    -pdf -halt-on-error -interaction=nonstopmode vortrace.tex > "$WORK/latex.out" 2>&1 \
    || { tail -40 "$WORK/latex.out" >&2; exit 1; }
if grep -E 'undefined (references|citations)|Reference .* undefined|Citation .* undefined' \
        "$WORK/check/vortrace.log"; then
    echo "ERROR: undefined references in final LaTeX pass" >&2
    exit 1
fi
cp "$WORK/check/vortrace.pdf" "$OUT_DIR/vortrace.pdf"

echo "Wrote $OUT_DIR/vortrace_arxiv.tar.gz and $OUT_DIR/vortrace.pdf"
