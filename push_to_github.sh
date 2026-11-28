#!/usr/bin/env bash
# Crée le repo GitHub "maintidoc" et pousse tout. Nécessite GitHub CLI (gh auth login une fois).
set -e
cd "$(dirname "$0")"
if command -v gh >/dev/null; then
  gh repo create maintidoc --public --source=. --remote=origin --push
else
  echo "gh absent : crée un repo vide 'maintidoc' sur github.com puis lance :"
  echo "  git remote add origin https://github.com/yassineabouhassan77-crypto/maintidoc.git && git push -u origin main"
fi
