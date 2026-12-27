#!/usr/bin/env bash
# Build the IEEE version (IEEEtran) with TinyTeX:
#   r2-ieee.pdf             the 8-page paper, references included (IEEE IoTJ bills every page after 8)
#   r2-ieee-supplement.pdf  the appendices, submitted as supplementary material
# Both come from r2-ieee.tex, so their cross-references and numbering agree.
# Setup as in build.sh, plus: tlmgr update --self && tlmgr install ieeetran courier times psnfss
#
# references-ieee.bib is generated from references.bib with the project's "Peer-reviewed"
# notes removed (IEEE style shows venues instead), and without links for papers that have a venue. Edit references.bib, not the copy.
# Builds in a temporary directory so no intermediate files land in the repo.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
TT="${TINYTEX_BIN:-$HOME/Library/TinyTeX/bin/universal-darwin}"
if [[ ! -x "$TT/pdflatex" ]]; then
  echo "pdflatex not found in $TT (set TINYTEX_BIN or see the setup notes in build.sh)" >&2
  exit 1
fi
export PATH="$TT:$PATH"
python3 - "$HERE" <<'EOF'
import re, sys, pathlib
here = pathlib.Path(sys.argv[1])
bib = (here / "references.bib").read_text()
bib = re.sub(r"\n\s*note\s*=\s*\{Peer-reviewed[^}]*\},?", "", bib)
entries = re.split(r"\n(?=@)", bib)
bib = "\n".join(
    re.sub(r"\n\s*url\s*=\s*\{[^}]*\},?", "", e)
    if re.match(r"@(inproceedings|article)", e) and not re.search(r"journal\s*=\s*\{arXiv", e) else e
    for e in entries)
(here / "references-ieee.bib").write_text(
    "% Generated from references.bib for r2-ieee.tex (peer-review notes removed). Edit references.bib.\n"
    # IEEE style: more than six authors are shortened to "et al."
    "@IEEEtranBSTCTL{IEEEexample:BSTcontrol, CTLuse_forced_etal = {yes},\n"
    "  CTLmax_names_forced_etal = {6}, CTLnames_show_etal = {1}}\n" + bib)
EOF
OUT="$(mktemp -d -t r2-ieee)"
trap 'rm -rf "$OUT"' EXIT
cp -R "$HERE/r2-ieee.tex" "$HERE/references-ieee.bib" "$HERE/figures" "$OUT/"
cd "$OUT"
pdflatex -interaction=nonstopmode -halt-on-error r2-ieee.tex >/dev/null || {
  grep -E "^!" -A3 r2-ieee.log >&2; exit 1; }
bibtex r2-ieee >/dev/null
pdflatex -interaction=nonstopmode r2-ieee.tex >/dev/null
pdflatex -interaction=nonstopmode r2-ieee.tex >/dev/null
if grep -qE "undefined references|Reference .* undefined|^!" r2-ieee.log; then
  grep -E "undefined|^!" r2-ieee.log | sort -u >&2
  echo "✗ unresolved references or errors (PDF not copied)" >&2
  exit 1
fi
# The appendices start on a new page, whose number the .aux file records.
first="$(sed -n 's/.*newlabel{supplement:start}{{[^}]*}{\([0-9]*\)}.*/\1/p' r2-ieee.aux | head -1)"
last="$(pdfinfo r2-ieee.pdf | awk '/Pages/{print $2}')"
[[ -n "$first" ]] || { echo "✗ label supplement:start not found" >&2; exit 1; }
# Typeset again with the finished .aux files, and ship out only the pages of each part.
part() {
  cp r2-ieee.aux "$1.aux"; cp r2-ieee.bbl "$1.bbl"; cp r2-ieee.out "$1.out" 2>/dev/null || true
  pdflatex -interaction=nonstopmode -jobname="$1" \
    "\\nofiles\\AddToHook{shipout/before}{\\ifnum\\value{page}$2$first\\relax\\DiscardShipoutBox\\fi}\\input{r2-ieee.tex}" >/dev/null || true
  [[ -s "$1.pdf" ]] && ! grep -qE "undefined references|^!" "$1.log" || {
    grep -E "undefined|^!" -A3 "$1.log" >&2; exit 1; }
}
part main '>\numexpr-1+'
part supplement '<'
cp main.pdf "$HERE/r2-ieee.pdf"
cp supplement.pdf "$HERE/r2-ieee-supplement.pdf"
echo "✓ $HERE/r2-ieee.pdf ($((first - 1)) pages) and r2-ieee-supplement.pdf ($((last - first + 1)) pages)"
((first <= 9)) || echo "! over 8 pages: IEEE IoTJ charges for each page after the eighth" >&2
