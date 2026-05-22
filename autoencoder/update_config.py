#!/usr/bin/env python3
"""CLI tool to update YAML config files from the command line.

Reads config files (e.g. seed0/config_used.yaml), updates specified keys,
writes back preserving structure. Supports dot-notation for nested keys
and lists like recall_k.

Usage:
    # Update single key
    python3 update_config.py <path> <key> <value>

    # Nested key via dot notation
    python3 update_config.py <path> early_stopping.patience 30

    # Multiple key-value pairs at once
    python3 update_config.py <path> learning_rate 0.001 weight_decay 0.0005

    # Update a list
    python3 update_config.py <path> recall_k '5,10,20'

    # Dry-run (preview only)
    python3 update_config.py <path> <key> <value> --dry-run

    # Write to a different file
    python3 update_config.py <path> <key> <value> -o <output_path>

Examples:
    python3 update_config.py seed0/config_used.yaml hidden_dim 512
    python3 update_config.py seed0/config_used.yaml dropout 0.05 epochs 200
    python3 update_config.py seed0/config_used.yaml wandb.tags 'supcon,rinalmo,HepG2,baseline'
"""

import argparse
import copy
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Minimal YAML parser/writer (stdlib only — handles our config shape)
# ---------------------------------------------------------------------------

def parse_yaml(path):
    """Parse a simple YAML file into a nested dict.

    Handles: scalars, lists (`- item`), nested dicts (indented blocks).
    Preserves insertion order via dict ordering (Python 3.7+).
    """
    with open(path) as f:
        lines = f.readlines()

    root = {}
    stack = [(root, -1)]  # (current_dict, indent_level)

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.rstrip('\n')

        # skip blank / comment lines
        if not stripped.strip() or stripped.strip().startswith('#'):
            i += 1
            continue

        indent = len(stripped) - len(stripped.lstrip())
        content = stripped.strip()

        # Pop stack back to correct level
        while len(stack) > 1 and indent <= stack[-1][1]:
            stack.pop()

        current = stack[-1][0]

        # --- list item: "- value" ---
        if content.startswith('- '):
            val = _parse_value(content[2:].strip())
            # The parent must be the last key in current dict
            last_key = list(current.keys())[-1] if current else None
            if last_key and isinstance(current[last_key], list):
                current[last_key].append(val)
            else:
                # Create list for last key
                if last_key:
                    current[last_key] = [val]
            i += 1
            continue

        # --- key: value pair ---
        if ':' in content:
            colon_idx = content.index(':')
            key = content[:colon_idx].strip()
            rest = content[colon_idx + 1:].strip()

            if rest == '':
                # This key starts a nested dict block
                child = {}
                current[key] = child
                stack.append((child, indent))
            elif rest.startswith('[') and rest.endswith(']'):
                # Inline list
                items = rest[1:-1].strip()
                if items:
                    current[key] = [_parse_value(x.strip()) for x in items.split(',')]
                else:
                    current[key] = []
            elif ',' in rest:
                # Could be a list on one line without brackets
                parts = [_parse_value(x.strip()) for x in rest.split(',')]
                current[key] = parts
            else:
                current[key] = _parse_value(rest)

        i += 1

    return root


def _parse_value(s):
    """Coerce a string to its best Python type."""
    if s is None or s == '' or s.lower() in ('null', '~'):
        return None
    if s.lower() in ('true', 'yes'):
        return True
    if s.lower() in ('false', 'no'):
        return False
    # Strip quotes
    if (s.startswith('"') and s.endswith('"')) or \
       (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    # Integer
    try:
        return int(s)
    except ValueError:
        pass
    # Float
    try:
        return float(s)
    except ValueError:
        pass
    return s


def yaml_to_str(data, indent=0):
    """Serialize a nested dict back to YAML text."""
    lines = []
    _dump(data, lines, indent)
    return '\n'.join(lines) + '\n'


def _dump(data, lines, indent):
    if not isinstance(data, dict):
        return
    for key, val in data.items():
        prefix = '  ' * indent
        if isinstance(val, dict):
            lines.append(f"{prefix}{key}:")
            _dump(val, lines, indent + 1)
        elif isinstance(val, list):
            lines.append(f"{prefix}{key}:")
            for item in val:
                if isinstance(item, str):
                    lines.append(f"{prefix}- {item}")
                elif isinstance(item, bool):
                    lines.append(f"{prefix}- {'true' if item else 'false'}")
                else:
                    lines.append(f"{prefix}- {item}")
        else:
            if val is None:
                display = 'null'
            elif isinstance(val, bool):
                display = 'true' if val else 'false'
            elif isinstance(val, str) and (val.lower() in ('true', 'false', 'null') or ' ' in val):
                display = repr(val)
            else:
                display = str(val)
            lines.append(f"{prefix}{key}: {display}")


# ---------------------------------------------------------------------------
# Value helpers
# ---------------------------------------------------------------------------

def set_nested(d, dotted_key, value):
    """Set a value in a nested dict using dot-notation key.

    Returns (set_key, old_value, new_value) or None if key not found.
    """
    parts = dotted_key.split('.')
    cursor = d
    for part in parts[:-1]:
        if part not in cursor or not isinstance(cursor[part], dict):
            return None
        cursor = cursor[part]

    leaf = parts[-1]
    if leaf not in cursor:
        return None

    old = cursor[leaf]
    cursor[leaf] = value
    return (leaf, old, value)


def infer_value(raw_str):
    """Convert a CLI argument string to the appropriate Python type.

    Handles: integers, floats, booleans, comma-separated lists.
    """
    if raw_str is None or raw_str == '':
        return None

    # Comma-separated → list
    if ',' in raw_str:
        items = []
        for item in raw_str.split(','):
            items.append(infer_value(item.strip()))
        return items

    # Boolean
    if raw_str.lower() in ('true', 'yes'):
        return True
    if raw_str.lower() in ('false', 'no'):
        return False

    # Integer
    try:
        return int(raw_str)
    except ValueError:
        pass

    # Float
    try:
        return float(raw_str)
    except ValueError:
        pass

    # String (strip surrounding quotes if present)
    s = raw_str
    for q in ('"', "'"):
        if s.startswith(q) and s.endswith(q):
            return s[1:-1]
    return s


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Update YAML config files from the command line.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.strip(),
    )
    parser.add_argument("config", help="Path to the YAML config file")
    parser.add_argument("pairs", nargs="*", metavar="KEY VALUE",
                        help="Key-value pairs to update (e.g. learning_rate 0.001)")
    # Note: use --dry-run / -o after config, before or after key-value pairs
    parser.add_argument("-o", "--output", help="Write to a different path (default: overwrite)")
    parser.add_argument("-d", "--dry-run", action="store_true",
                        help="Preview changes without writing")
    args = parser.parse_args()

    if len(args.pairs) % 2 != 0:
        parser.error("KEY VALUE pairs must come in twos. Use --help for usage.")

    if not args.pairs:
        parser.error("Provide at least one KEY VALUE pair. Use --help for usage.")

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: '{config_path}' not found.", file=sys.stderr)
        sys.exit(1)

    # Load
    data = parse_yaml(config_path)

    # Show all available keys first
    print(f"\nConfig: {config_path.resolve()}")
    print("=" * 60)
    print(f"{'Key':<40} {'Value':<20} {'Type':<10}")
    print("-" * 60)

    def show_keys(d, prefix="", depth=0):
        for k, v in d.items():
            full = f"{prefix}{k}" if not prefix else f"{prefix}.{k}"
            if isinstance(v, dict):
                show_keys(v, full, depth + 1)
            elif isinstance(v, list):
                print(f"  {full:<40} [{len(v)} items]   list")
            else:
                vt = type(v).__name__
                print(f"  {full:<40} {str(v):<20} {vt}")

    show_keys(data)
    print("=" * 60 + "\n")

    # Process updates
    applied = []
    errors = []

    for i in range(0, len(args.pairs), 2):
        key = args.pairs[i]
        raw_val = args.pairs[i + 1]
        value = infer_value(raw_val)

        result = set_nested(data, key, value)
        if result:
            _, old, new = result
            status = "updated" if str(old) != str(new) else "no change"
            applied.append((key, old, new, status))
        else:
            errors.append(key)

    # Report
    sep = "=" * 60
    print(sep)
    if applied:
        print("APPLIED:")
        for key, old, new, status in applied:
            flag = "✓" if status == "updated" else "~"
            print(f"  {flag}  {key:<35} {str(old):<20} → {str(new)}  ({status})")
    if errors:
        print("\nNOT FOUND:")
        for e in errors:
            print(f"  ✗  {e}")
    print(sep)

    if dry_run := args.dry_run:
        print("\nDRY RUN — no file written.\n")
        return

    dest = Path(args.output) if args.output else config_path
    with open(dest, "w") as f:
        f.write(yaml_to_str(data))

    print(f"\n✓ Written to {dest.resolve()}")


if __name__ == "__main__":
    main()
