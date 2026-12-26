# 01 · Table-aware PDF extraction

Real PDFs break naive text splitters: repeating headers and footers get mixed
into sentences, and financial tables get shredded across chunk boundaries so
column headers separate from numbers.

In this tutorial you will run `extract_elements()` and `chunk_document()` on
`northwind_energy_annual_report_2024.pdf` and inspect the resulting chunks.

## Extract and chunk one PDF

```python
from pathlib import Path
from agentic_rag.extraction import extract_elements
from agentic_rag.chunking import chunk_document

pdf = Path("data/raw_pdfs/northwind_energy_annual_report_2024.pdf")
elements = extract_elements(pdf)
print(
    f"Elements extracted: {len(elements)} "
    f"({sum(e.kind == 'table' for e in elements)} tables, "
    f"{sum(e.kind == 'text' for e in elements)} text blocks)"
)

chunks = chunk_document(pdf)
for c in chunks:
    print(f"  {c.chunk_id:<44} {c.kind:<5} sec={c.section!r}")

table_chunk = next(c for c in chunks if c.kind == "table")
print("\nFirst table chunk:")
print(table_chunk.text)
```

Output:

```text
Elements extracted: 13 (2 tables, 11 text blocks)
  northwind_energy_annual_report_2024#p1.c0    text  sec='Northwind Energy Cooperative · 2024 Annual Report'
  northwind_energy_annual_report_2024#p1.c1    text  sec='Financial performance'
  northwind_energy_annual_report_2024#p1.t0    table sec='Financial performance'
  northwind_energy_annual_report_2024#p1.c2    text  sec='Generation mix'
  northwind_energy_annual_report_2024#p1.t1    table sec='Generation mix'
  northwind_energy_annual_report_2024#p1.c3    text  sec='Operations and maintenance'
  northwind_energy_annual_report_2024#p2.c0    text  sec='Outlook'

First table chunk:
[Table from northwind_energy_annual_report_2024, page 1, section: Financial performance]
| Segment ($M) | FY2022 | FY2023 | FY2024 |
|---|---|---|---|
| Generation | 412.5 | 448.1 | 502.3 |
| Transmission | 128.0 | 131.7 | 140.9 |
| Retail | 210.4 | 198.6 | 224.8 |
| Total revenue | 750.9 | 778.4 | 868.0 |
```

## What to notice

1. **No repeating headers or footers**: `"NORTHWIND ENERGY COOPERATIVE"`,
   `"CONFIDENTIAL — INTERNAL"`, and `"2024 Annual Report | Page 1"` sit inside
   `HEADER_BAND = 58` / `FOOTER_BAND = 58` and are stripped automatically.
2. **No duplicate cell text**: `extract_elements()` checks
   `_rect_mostly_inside(rect, table_rect)` so the numbers inside the ruled grid
   appear only in `#p1.t0`, not again in `#p1.c1`.
3. **Context-prefixed atomic tables**: every table chunk starts with
   `[Table from <doc_id>, page <n>, section: <section>]`, giving both BM25 and
   the dense embedder document and section keywords alongside the markdown rows.
4. **Citable IDs**: `.t0`, `.t1` identify tables and `.c0`, `.c1`, ... identify
   prose chunks on each page.
