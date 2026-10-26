#!/usr/bin/env bash
# Fetch and build the native clone detectors from their upstream sources.
#
#   scripts/setup_detectors.sh [sourcerercc|msccd|stonedetector|tacc|oreo ...]   (default: all)
#
# Tools land in ${LB_TOOLS_DIR:-data/tools}/<tool>, pinned to the commits below.
# The small patches in scripts/patches/ make native outputs name files by
# absolute path (StoneDetector, Oreo), set the recorded StoneDetector settings
# (LCS 0.3, minimum function size 10) and let old build files compile on JDK 8+.
#
# Requirements: git, ant, maven; JDK homes in LB_JDK8 / LB_JDK11 (MSCCD's
# prebuilt Java tokenizer additionally needs LB_JDK25 or any JDK >= 18 at run
# time); TXL 10.8b on PATH for TACC (https://www.txl.ca); for Oreo's
# classifier a Python 3.6 interpreter in LB_OREO_BOOTSTRAP_PYTHON.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLS=${LB_TOOLS_DIR:-$ROOT/data/tools}
PATCHES=$ROOT/scripts/patches

SOURCERERCC_URL=https://github.com/Mondego/SourcererCC
SOURCERERCC_REV=88314f51fdf3cd89103eb2c19fb56464308846c8
MSCCD_URL=https://github.com/zhuwq585/MSCCD
MSCCD_REV=6158751459a871709c70ca2777ca83ac8c40ce9d
STONEDETECTOR_URL=https://github.com/StoneDetector/StoneDetector
STONEDETECTOR_REV=de8a5ebb0fd84fc21d99a517d86971f2935b1008
TACC_URL=https://github.com/TACC-Code/TACC
TACC_REV=09e3076ec4c87cb64fc390414f8965354c4fde35
OREO_URL=https://github.com/Mondego/oreo-artifact
OREO_REV=474e3a7d06b3ff75b8778ba75d99f0e551bd6ecc

log() { printf '[setup] %s\n' "$*"; }

# fetch <tool> <url> <rev> [sparse-checkout patterns...]
fetch() {
    local dir=$TOOLS/$1 url=$2 rev=$3
    shift 3
    if [ ! -d "$dir/.git" ]; then
        git clone -q --filter=blob:none --no-checkout "$url" "$dir"
    fi
    git -C "$dir" fetch -q origin "$rev"
    if [ $# -gt 0 ]; then
        git -C "$dir" sparse-checkout set --no-cone "$@"
    fi
    git -C "$dir" checkout -q --force "$rev"
}

# with_jdk <version> <command...>: run with JAVA_HOME=$LB_JDK<version> when set.
with_jdk() {
    local var="LB_JDK$1"
    shift
    if [ -n "${!var:-}" ]; then
        JAVA_HOME=${!var} PATH="${!var}/bin:$PATH" "$@"
    else
        "$@"
    fi
}

setup_sourcerercc() {
    fetch sourcerercc "$SOURCERERCC_URL" "$SOURCERERCC_REV"
    local dir=$TOOLS/sourcerercc
    git -C "$dir" apply "$PATCHES/sourcerercc.patch"
    (cd "$dir/clone-detector" && with_jdk 11 ant -q clean cdi)
}

setup_msccd() {
    fetch msccd "$MSCCD_URL" "$MSCCD_REV"
    local dir=$TOOLS/msccd
    # The jar embeds ANTLR's own pom (unresolvable snapshot parent); install it under a minimal pom.
    cat > "$dir/antlr-modified.pom" <<'POM'
<project xmlns="http://maven.apache.org/POM/4.0.0"><modelVersion>4.0.0</modelVersion>
<groupId>org.nagoya_u.ertl.sa</groupId><artifactId>antlr-v4.8-modified</artifactId>
<version>4.8</version><packaging>jar</packaging></project>
POM
    with_jdk 11 mvn -q install:install-file -Dfile="$dir/lib/antlr-4.8-modified.jar" -DpomFile="$dir/antlr-modified.pom"
    local parser=$dir/modules/msccd_tokenizer/src/main/java/org/nagoya_u/ertl/sa/parser
    # Upstream ships Java/C/C++ tokenizers; Python3 and JavaScript are generated from its grammars.
    local spec name grammar start
    for spec in python3:Python3:file_input javascript:JavaScript:program; do
        IFS=: read -r name grammar start <<< "$spec"
        rm -rf "$parser" "$dir/tokenizers/$grammar/${grammar}_tokenizer.jar"
        mkdir -p "$parser"
        printf '{"parser": "grammarDefinations/%s", "grammarName": "%s", "startSymbol": "%s"}\n' \
            "$name" "$grammar" "$start" > "$dir/parserConfig.json"
        (cd "$dir" && with_jdk 11 python3 tokenizerGeneration.py > "$dir/tokenizer-$grammar.log" 2>&1)
        [ -f "$dir/tokenizers/$grammar/${grammar}_tokenizer.jar" ] \
            || { log "MSCCD $grammar tokenizer build failed; see $dir/tokenizer-$grammar.log"; exit 1; }
    done
    git -C "$dir" checkout -q -- parserConfig.json
}

setup_stonedetector() {
    fetch stonedetector "$STONEDETECTOR_URL" "$STONEDETECTOR_REV"
    local dir=$TOOLS/stonedetector
    git -C "$dir" apply "$PATCHES/stonedetector.patch"
    (cd "$dir" && with_jdk 11 ./gradlew -q jar)
}

setup_tacc() {
    fetch tacc "$TACC_URL" "$TACC_REV" /TACC.jar /readme.md /txl/
    command -v txl > /dev/null || log "WARNING: txl not on PATH; TACC needs TXL 10.8b (https://www.txl.ca)"
}

setup_oreo() {
    fetch oreo "$OREO_URL" "$OREO_REV" /oreo/ /LICENSE.md /README.md
    local dir=$TOOLS/oreo
    git -C "$dir" apply "$PATCHES/oreo.patch"
    (cd "$dir/oreo/java-parser" && with_jdk 8 ant -q metric)
    (cd "$dir/oreo/clone-detector" && with_jdk 8 ant -q clean cdi)
    if [ -n "${LB_OREO_BOOTSTRAP_PYTHON:-}" ]; then
        "$LB_OREO_BOOTSTRAP_PYTHON" -m venv "$dir/venv"
        "$dir/venv/bin/pip" install -q -r "$dir/oreo/python_scripts/dependencies/dependencies.txt"
    elif [ ! -x "$dir/venv/bin/python" ]; then
        log "WARNING: set LB_OREO_BOOTSTRAP_PYTHON (Python 3.6) to create Oreo's classifier env," \
            "or point LB_OREO_PYTHON at an existing one"
    fi
}

mkdir -p "$TOOLS"
tools=("$@")
[ ${#tools[@]} -gt 0 ] || tools=(sourcerercc msccd stonedetector tacc oreo)
for tool in "${tools[@]}"; do
    case $tool in
        sourcerercc|msccd|stonedetector|tacc|oreo) log "$tool"; "setup_$tool" ;;
        *) log "unknown tool: $tool"; exit 2 ;;
    esac
done
log "done: $TOOLS"
