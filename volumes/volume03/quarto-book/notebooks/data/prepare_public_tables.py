"""Create the teaching CSVs from three original public downloads."""
import csv
import io
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import xlrd
from openpyxl import load_workbook

output = Path(sys.argv[4])
output.mkdir(parents=True, exist_ok=True)
ingredients = ("cement", "slag", "fly_ash", "water", "superplasticizer", "coarse_aggregate", "fine_aggregate")


def write_csv(name, header, rows):
    with (output / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


with ZipFile(sys.argv[1]) as archive:
    book = xlrd.open_workbook(file_contents=archive.read("Concrete_Data.xls"))
sheet = book.sheet_by_index(0)
strength = defaultdict(list)
for i in range(1, sheet.nrows):
    *x, age, y = sheet.row_values(i)
    if age == 28:
        strength[tuple(x)].append(y)
write_csv("concrete_strength_28d.csv", ("id", *ingredients, "strength_mpa", "source_replicates"),
          [(i, *x, mean(ys), len(ys)) for i, (x, ys) in enumerate(strength.items(), start=1)])

with ZipFile(sys.argv[2]) as archive:
    with archive.open("slump_test.data") as source:
        rows = list(csv.reader(io.TextIOWrapper(source, encoding="utf-8")))
data_rows = [row for row in rows[1:] if any(row)]
assert all(len(row) == 11 for row in data_rows)
write_csv("concrete_slump.csv", ("id", *ingredients, "slump_cm", "flow_cm", "strength_mpa"), data_rows)

book = load_workbook(sys.argv[3], read_only=True, data_only=True)
sheet = book["PSP linkage"]
table = []
for row in sheet.iter_rows(min_row=7, max_row=48, values_only=True):
    sample, power, speed, uts, roughness = (row[i] for i in [1, 2, 3, 33, 23])
    if all(isinstance(x, (int, float)) for x in [sample, power, speed, uts, roughness]):
        table.append((sample, power, speed, uts, roughness))
assert len({(r[1], r[2]) for r in table}) == len(table)
write_csv("titanium_lpbf.csv", ("id", "power_w", "speed_mm_s", "uts_mpa", "roughness_um"), table)
print("Concrete 28d rows and grouped conditions:", sum(map(len, strength.values())), len(strength))
print("Slump records:", len(data_rows))
print("Titanium records:", len(table))
