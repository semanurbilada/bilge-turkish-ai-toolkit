#!/usr/bin/env bash
# macOS üzerinde kullanıcıya ait, izole bir Python ortamı kurar.
set -euo pipefail

if [[ "$(uname -s)" != Darwin ]]; then
  echo "Bu kurucu macOS içindir." >&2
  exit 1
fi
mac_version="$(sw_vers -productVersion)"
if [[ "${mac_version%%.*}" -lt 14 ]]; then
  echo "macOS 14 (Sonoma) veya üstü gerekli." >&2
  exit 1
fi
case "$(uname -m)" in
  arm64|x86_64) ;;
  *) echo "Bu işlemci mimarisi desteklenmiyor." >&2; exit 1 ;;
esac
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

extra="${BILGE_EXTRA:-}"
case "$extra" in
  ''|embedding|research) ;;
  *) echo "BILGE_EXTRA değeri embedding veya research olmalı." >&2; exit 1 ;;
esac
bootstrap=0
dry_run=0
args=()
for arg in "$@"; do
  case "$arg" in
    --bootstrap-only) bootstrap=1 ;;
    --dry-run) dry_run=1; args+=("$arg") ;;
    *) args+=("$arg") ;;
  esac
done
venv=".venv${extra:+-$extra}"
toolkit_ready() {
  "$venv/bin/python" -X utf8 -c 'import bilge_toolkit.cli' 2>/dev/null
}
if [[ $dry_run == 1 ]]; then
  if toolkit_ready; then
    exec "$venv/bin/python" -X utf8 -m bilge_toolkit.cli setup "${args[@]}"
  fi
  echo "Kurulum planı için önce bash install.sh --bootstrap-only komutunu çalıştırın."
  exit 0
fi
if [[ ! -x "$venv/bin/python" ]]; then
  python_bin=""
  for candidate in python3.12 python3.13 python3.11 python3.10 python3.14 python3 /opt/homebrew/bin/python3 /usr/local/bin/python3; do
    if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; sys.exit(not ((3, 10) <= sys.version_info[:2] < (3, 15)))' 2>/dev/null; then
      python_bin="$(command -v "$candidate")"
      break
    fi
  done
  brew_bin="$(command -v brew || true)"
  for candidate in /opt/homebrew/bin/brew /usr/local/bin/brew; do
    if [[ -z "$brew_bin" && -x "$candidate" ]]; then brew_bin="$candidate"; fi
  done
  if [[ -z "$python_bin" && -t 0 && -n "$brew_bin" ]]; then
    read -r -p "Homebrew ile Python 3.12 kurulsun mu? [e/h] " answer
    if [[ "$answer" == e || "$answer" == E ]]; then
      "$brew_bin" install python@3.12
      python_bin="$("$brew_bin" --prefix python@3.12)/bin/python3.12"
    fi
  fi
  if [[ -z "$python_bin" ]]; then
    echo "Python 3.10–3.14 gerekli. https://www.python.org/downloads/macos/" >&2
    exit 1
  fi
  "$python_bin" -m venv "$venv"
fi
fingerprint="$(shasum -a 256 pyproject.toml)"
installed_fingerprint=""
if [[ -f "$venv/.bilge-paket" ]]; then
  installed_fingerprint="$(cat "$venv/.bilge-paket")"
fi
if [[ "$installed_fingerprint" != "$fingerprint" ]] || ! toolkit_ready; then
  package_args=(--disable-pip-version-check)
  if [[ -n "${BILGE_WHEELHOUSE:-}" ]]; then
    package_args+=(--no-index --find-links "$BILGE_WHEELHOUSE")
  fi
  echo "Araç takımı izole Python ortamına kuruluyor."
  if ! "$venv/bin/python" -X utf8 -m pip install "${package_args[@]}" -e ".${extra:+[$extra]}" || ! toolkit_ready; then
    echo "Araç takımı başlatılamadı. Python sürümünü ve paket erişimini denetleyip bash install.sh --bootstrap-only komutunu tekrar çalıştırın." >&2
    exit 1
  fi
  echo "$fingerprint" > "$venv/.bilge-paket"
fi
echo "Hazır. Proje klasöründe ortamı etkinleştirmeden $venv/bin/bilge doctor çalıştırabilirsiniz."
if [[ $bootstrap == 1 ]]; then exit 0; fi
if [[ ${#args[@]} -gt 0 ]]; then
  exec "$venv/bin/python" -X utf8 -m bilge_toolkit.cli setup "${args[@]}"
fi
exec "$venv/bin/python" -X utf8 -m bilge_toolkit.cli setup
