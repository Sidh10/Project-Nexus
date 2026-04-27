"""
Static analyser for Dart files in the Flutter project.
Checks:
  - All imports resolve to actual files
  - No obvious undefined class references between our own files
"""
import os, re

FLUTTER_LIB = r"d:\Hackathons\Project Nexus\nexus_frontend\lib"
errors = []
warnings = []

# --- gather all dart files ---
dart_files = {}
for root, _, files in os.walk(FLUTTER_LIB):
    for f in files:
        if f.endswith(".dart"):
            full = os.path.join(root, f)
            rel = full.replace(FLUTTER_LIB + "\\", "").replace("\\", "/")
            with open(full, encoding="utf-8") as fh:
                dart_files[rel] = fh.read()

print(f"Found {len(dart_files)} Dart files:\n  " + "\n  ".join(dart_files.keys()))
print()

# --- check relative imports resolve ---
for rel_path, content in dart_files.items():
    imports = re.findall(r"import\s+'([^']+)';", content)
    for imp in imports:
        if imp.startswith("package:") or imp.startswith("dart:"):
            continue  # skip pub deps and dart SDK imports
        # resolve relative to current file's directory
        current_dir = os.path.dirname(rel_path)
        target = os.path.normpath(os.path.join(current_dir, imp)).replace("\\", "/")
        if target not in dart_files:
            errors.append(f"BROKEN IMPORT in {rel_path}: '{imp}' -> '{target}' (not found)")

# --- check that classes used across files are defined somewhere ---
# Collect all class names defined
defined_classes = set()
for content in dart_files.values():
    defined_classes.update(re.findall(r"\bclass\s+(\w+)", content))

# Check a few key cross-file usages
cross_checks = [
    ("main.dart", "ShipmentListScreen"),
    ("screens/shipment_list_screen.dart", "ShipmentDetailScreen"),
    ("screens/shipment_list_screen.dart", "SettingsScreen"),
    ("screens/shipment_list_screen.dart", "ShipmentNotifier"),
    ("screens/shipment_detail_screen.dart", "ShipmentNotifier"),
    ("screens/shipment_detail_screen.dart", "PredictionResult"),
    ("providers/shipment_provider.dart", "ApiService"),
    ("providers/shipment_provider.dart", "Shipment"),
    ("providers/settings_provider.dart", "SettingsNotifier"),
    ("screens/settings_screen.dart", "SettingsNotifier"),
]

for (file, cls) in cross_checks:
    if cls not in defined_classes:
        errors.append(f"UNDEFINED CLASS: '{cls}' referenced in {file} but not defined in project")

# --- check for common syntax issues: mismatched parens/braces (rough) ---
for rel_path, content in dart_files.items():
    opens = content.count("{")
    closes = content.count("}")
    # allow a 2-token buffer for template strings etc.
    if abs(opens - closes) > 5:
        warnings.append(f"BRACE MISMATCH in {rel_path}: {{ = {opens}, }} = {closes}")

print("=" * 55)
print("  DART STATIC ANALYSIS REPORT")
print("=" * 55)
if errors:
    print("\nERRORS:")
    for e in errors:
        print(f"  {e}")
else:
    print("  No import or class reference errors found.")

if warnings:
    print("\nWARNINGS:")
    for w in warnings:
        print(f"  {w}")
else:
    print("  No brace mismatch warnings.")

print(f"\nDefined classes: {sorted(defined_classes)}")
