"""
Standardize text columns in cardio_data_processed.csv:
  - Strip leading/trailing whitespace from all text fields
  - Normalize casing to Title Case for bp_category
  - Replace bp_category_encoded with actual numeric ordinal values:
      Normal               -> 0
      Elevated             -> 1
      Hypertension Stage 1 -> 2
      Hypertension Stage 2 -> 3
Saves result to cardio_data_standardized.csv
"""

import csv

INPUT_FILE  = "cardio_data_processed.csv"
OUTPUT_FILE = "cardio_data_standardized.csv"

# Ordinal mapping: reflects clinical severity order
BP_ENCODING = {
    "Normal":               0,
    "Elevated":             1,
    "Hypertension Stage 1": 2,
    "Hypertension Stage 2": 3,
}

rows_fixed = 0
unknown_values = set()

with open(INPUT_FILE, newline="", encoding="utf-8") as infile, \
     open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as outfile:

    reader = csv.DictReader(infile)
    fieldnames = reader.fieldnames

    writer = csv.DictWriter(outfile, fieldnames=fieldnames)
    writer.writeheader()

    for row in reader:
        # 1. Strip whitespace from every cell
        row = {k: v.strip() for k, v in row.items()}

        # 2. Normalize bp_category to Title Case
        raw_bp = row["bp_category"]
        normalized_bp = raw_bp.title()  # e.g. "hypertension stage 1" -> "Hypertension Stage 1"
        row["bp_category"] = normalized_bp

        # 3. Encode bp_category_encoded to integer
        if normalized_bp in BP_ENCODING:
            row["bp_category_encoded"] = BP_ENCODING[normalized_bp]
            rows_fixed += 1
        else:
            # Keep original but flag it
            unknown_values.add(normalized_bp)

        writer.writerow(row)

print(f"Done. {rows_fixed} rows processed.")
print(f"Saved to: {OUTPUT_FILE}")

if unknown_values:
    print(f"WARNING — unrecognized bp_category values (not encoded): {unknown_values}")
else:
    print("All bp_category values mapped successfully.")

print("\nEncoding used:")
for label, code in BP_ENCODING.items():
    print(f"  {code}  ->  {label}")
