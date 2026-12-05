#!/usr/bin/env bash
# Formats repository Markdown documents using mdformat (CommonMark + GFM), excluding skill frontmatter files.
set -euo pipefail

CHECK_ONLY=false
if [[ "${1:-}" == "--check" ]]; then
    CHECK_ONLY=true
fi

FILES=$(find . -name "*.md" -not -path "*/.git/*" -not -path "*/skills/*" -not -path "*/target/*" | sort)

if [ "$CHECK_ONLY" = true ]; then
    echo "Checking Markdown formatting with mdformat..."
    mdformat --check --wrap keep $FILES
    echo "All Markdown specification documents are cleanly formatted."
else
    echo "Formatting Markdown specification documents with mdformat..."
    mdformat --wrap keep $FILES
    echo "Formatting complete."
fi
