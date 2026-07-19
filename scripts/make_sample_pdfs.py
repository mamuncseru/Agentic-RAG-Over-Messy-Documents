"""Generate a small corpus of deliberately messy PDFs for the pipeline.

The documents are synthetic but shaped like real-world reports: ruled tables
(detectable by PyMuPDF's find_tables), repeating headers/footers that the
extractor must strip, a two-column section, and footnotes. All facts are fixed
so the Phase 6 eval set can grade against them. Run with no arguments to write
into data/raw_pdfs/, or pass an output directory.
"""

import sys
from pathlib import Path

import fitz

PAGE_W, PAGE_H = 595, 842  # A4
MARGIN_X = 54
CONTENT_TOP = 72
CONTENT_BOTTOM = PAGE_H - 60
BODY_FONT = "helv"
BOLD_FONT = "hebo"


class DocBuilder:
    """Sequential layout: paragraphs, headings and ruled tables with page flow."""

    def __init__(self, header_left: str, header_right: str, footer: str):
        self.doc = fitz.open()
        self.header_left = header_left
        self.header_right = header_right
        self.footer = footer
        self.page = None
        self.y = CONTENT_TOP
        self._new_page()

    def _new_page(self):
        self.page = self.doc.new_page(width=PAGE_W, height=PAGE_H)
        n = self.doc.page_count
        # repeating header + footer — the "mess" the extractor must strip
        self.page.insert_text((MARGIN_X, 40), self.header_left, fontsize=8, fontname=BOLD_FONT)
        self.page.insert_text((PAGE_W - MARGIN_X - 150, 40), self.header_right, fontsize=8)
        self.page.draw_line((MARGIN_X, 48), (PAGE_W - MARGIN_X, 48), width=0.5)
        self.page.draw_line((MARGIN_X, PAGE_H - 48), (PAGE_W - MARGIN_X, PAGE_H - 48), width=0.5)
        self.page.insert_text((MARGIN_X, PAGE_H - 34), f"{self.footer}  |  Page {n}", fontsize=8)
        self.y = CONTENT_TOP

    def _ensure(self, needed: float):
        if self.y + needed > CONTENT_BOTTOM:
            self._new_page()

    def heading(self, text: str, size: float = 13):
        self._ensure(size + 14)
        self.y += 8
        self.page.insert_text((MARGIN_X, self.y + size), text, fontsize=size, fontname=BOLD_FONT)
        self.y += size + 8

    def para(self, text: str, size: float = 9.5):
        rect = fitz.Rect(MARGIN_X, self.y, PAGE_W - MARGIN_X, CONTENT_BOTTOM)
        spare = self.page.insert_textbox(rect, text, fontsize=size, fontname=BODY_FONT, align=fitz.TEXT_ALIGN_LEFT)
        if spare < 0:  # did not fit — move to a fresh page and retry
            self._new_page()
            rect = fitz.Rect(MARGIN_X, self.y, PAGE_W - MARGIN_X, CONTENT_BOTTOM)
            spare = self.page.insert_textbox(rect, text, fontsize=size, fontname=BODY_FONT)
        self.y += (rect.height - spare) + 6

    def two_columns(self, left: str, right: str, height: float = 150):
        self._ensure(height + 10)
        mid = PAGE_W / 2
        gap = 12
        self.page.insert_textbox(fitz.Rect(MARGIN_X, self.y, mid - gap / 2, self.y + height),
                                 left, fontsize=9, fontname=BODY_FONT)
        self.page.insert_textbox(fitz.Rect(mid + gap / 2, self.y, PAGE_W - MARGIN_X, self.y + height),
                                 right, fontsize=9, fontname=BODY_FONT)
        self.y += height + 8

    def table(self, headers: list[str], rows: list[list[str]], col_widths: list[float] | None = None):
        n_cols = len(headers)
        total_w = PAGE_W - 2 * MARGIN_X
        widths = col_widths or [total_w / n_cols] * n_cols
        widths = [w * total_w / sum(widths) for w in widths]
        row_h = 20
        n_rows = len(rows) + 1
        self._ensure(n_rows * row_h + 12)
        x0, y0 = MARGIN_X, self.y
        # shaded header band
        self.page.draw_rect(fitz.Rect(x0, y0, x0 + total_w, y0 + row_h), fill=(0.9, 0.9, 0.9), width=0)
        # grid lines so find_tables() sees a ruled table
        for r in range(n_rows + 1):
            self.page.draw_line((x0, y0 + r * row_h), (x0 + total_w, y0 + r * row_h), width=0.6)
        x = x0
        for w in widths + [0]:
            self.page.draw_line((x, y0), (x, y0 + n_rows * row_h), width=0.6)
            x += w
        # cell text
        for r, row in enumerate([headers] + rows):
            x = x0
            font = BOLD_FONT if r == 0 else BODY_FONT
            for c, cell in enumerate(row):
                self.page.insert_textbox(fitz.Rect(x + 3, y0 + r * row_h + 3, x + widths[c] - 3, y0 + (r + 1) * row_h),
                                         str(cell), fontsize=8.5, fontname=font)
                x += widths[c]
        self.y += n_rows * row_h + 12

    def save(self, path: Path):
        self.doc.save(path)
        self.doc.close()


def build_northwind(out: Path):
    b = DocBuilder("NORTHWIND ENERGY COOPERATIVE", "CONFIDENTIAL — INTERNAL", "2024 Annual Report")
    b.heading("Northwind Energy Cooperative — 2024 Annual Report", 16)
    b.para("Northwind Energy Cooperative, founded in 1947 and headquartered in Fort Collins, "
           "Colorado, delivers generation, transmission, and retail electricity services across "
           "the mountain west. At year-end 2024 the cooperative employed 1,284 people. Chief "
           "Executive Officer Dana Whitfield describes 2024 as a pivotal year: the Larkspur Wind "
           "Expansion added 84 MW of nameplate capacity in March 2024, and net income for the "
           "year reached $61.2 million.")
    b.heading("Financial performance")
    b.para("Revenue grew across all three segments in 2024, led by Generation. All figures in "
           "the table below are in millions of US dollars.")
    b.table(["Segment ($M)", "FY2022", "FY2023", "FY2024"],
            [["Generation", "412.5", "448.1", "502.3"],
             ["Transmission", "128.0", "131.7", "140.9"],
             ["Retail", "210.4", "198.6", "224.8"],
             ["Total revenue", "750.9", "778.4", "868.0"]],
            col_widths=[2, 1, 1, 1])
    b.heading("Generation mix")
    b.para("The 2024 generation mix reflects continued decarbonization. The Cascade Diesel Plant "
           "remains on standby and is scheduled for retirement in 2026.")
    b.table(["Source", "Share of 2024 generation"],
            [["Wind", "38%"], ["Natural gas", "27%"], ["Hydroelectric", "22%"],
             ["Solar", "11%"], ["Diesel (backup)", "2%"]],
            col_widths=[2, 1])
    b.heading("Operations and maintenance")
    b.two_columns(
        "Substation maintenance was performed under contract by Meridian Grid Services, whose "
        "crews completed 214 scheduled inspections during 2024 with zero lost-time incidents. "
        "The cooperative renewed its emphasis on vegetation management along 1,900 miles of "
        "distribution corridor.",
        "Storm response performance improved year over year: average restoration time after "
        "major weather events fell from 9.1 hours in 2023 to 6.7 hours in 2024. The cooperative "
        "credits mobile switching centers commissioned in June 2024 for much of the gain.")
    b.heading("Outlook")
    b.para("For 2025 the board has approved a capital plan of $145 million, weighted toward "
           "storage pilots and the second phase of the Larkspur expansion. Management expects "
           "mid-single-digit revenue growth and continued pressure on wholesale prices.")
    b.save(out / "northwind_energy_annual_report_2024.pdf")


def build_aurora(out: Path):
    b = DocBuilder("AURORA ANALYTICS LTD", "Q3 2024 OPS REVIEW", "Aurora Analytics — Quarterly Operations Review")
    b.heading("Aurora Analytics Ltd — Q3 2024 Operations Review", 15)
    b.para("Aurora Analytics provides streaming anomaly-detection software to financial and "
           "industrial customers. This review covers July through September 2024. Platform "
           "uptime for the quarter was 99.94%, and quarterly logo churn was 2.1%. Chief "
           "Financial Officer Priya Raman notes that gross margin held at 78% despite the "
           "Frankfurt data-center migration, which completed in August 2024.")
    b.heading("Headcount by department")
    b.table(["Department", "Headcount (30 Sep 2024)"],
            [["Engineering", "214"], ["Data Science", "87"], ["Sales", "56"],
             ["Customer Support", "49"], ["General & Administrative", "31"],
             ["Total", "437"]],
            col_widths=[2, 1])
    b.heading("Production incidents")
    b.para("Incident volume fell 18% quarter over quarter. Mean time to resolve (MTTR) is "
           "measured from first alert to confirmed mitigation.")
    b.table(["Severity", "Count (Q3 2024)", "MTTR (hours)"],
            [["Sev-1 (critical)", "2", "1.8"],
             ["Sev-2 (major)", "9", "6.4"],
             ["Sev-3 (minor)", "41", "22.5"]],
            col_widths=[2, 1, 1])
    b.heading("Commercial highlights")
    b.para("The quarter's headline win was Helvetica Insurance Group, Aurora's first Tier-1 "
           "insurance customer, signed on a three-year term. Project Bluefin — the next-"
           "generation real-time anomaly engine — remains on track for general availability in "
           "Q1 2025. Facilities engaged Meridian Grid Services to perform a power-redundancy "
           "audit of the London office ahead of the winter peak season.")
    b.heading("Infrastructure and cost")
    b.para("Total cloud spend for the quarter was $4.6 million, up 9% sequentially; egress "
           "charges rose 22% following the migration and are the subject of a committed-use "
           "negotiation with the provider. Storage tiering moved 1.9 PB of cold telemetry to "
           "archival class, saving an estimated $340,000 annually.")
    b.heading("Support metrics")
    b.para("Customer satisfaction (CSAT) averaged 4.6 out of 5 across 1,880 surveyed tickets. "
           "Median first-response time was 42 minutes, against a 60-minute target. The support "
           "organization piloted a follow-the-sun rotation between London and the new Singapore "
           "desk during September.")
    b.heading("Risks")
    b.para("Management tracks two principal risks into Q4: elevated cloud egress costs "
           "following the Frankfurt migration, and hiring competition for senior streaming-"
           "infrastructure engineers, where offer-acceptance rates fell to 61%.")
    b.save(out / "aurora_analytics_q3_2024_ops_review.pdf")


def build_water(out: Path):
    b = DocBuilder("CITY OF ALDER CREEK", "PUBLIC WORKS DEPT.", "2024 Drinking Water Quality Report")
    b.heading("City of Alder Creek — 2024 Drinking Water Quality Report", 14)
    b.para("The City of Alder Creek supplies drinking water to a population of 41,300 from the "
           "Alder Creek Reservoir and two groundwater wells. Water Superintendent Miguel Ortega "
           "certifies that in 2024 the system met every federal and state drinking-water "
           "standard. The treatment plant's ozone disinfection upgrade entered service in June "
           "2024.")
    b.heading("Detected contaminants, 2024")
    b.para("MCL = Maximum Contaminant Level permitted by regulation. Detected values are the "
           "highest results observed across all 2024 sampling events.*")
    b.table(["Contaminant", "MCL / limit", "Highest detected (2024)", "Violation?"],
            [["Lead", "0.015 ppm", "0.003 ppm", "No"],
             ["Nitrate", "10 ppm", "1.7 ppm", "No"],
             ["Arsenic", "0.010 ppm", "0.002 ppm", "No"],
             ["Turbidity", "0.3 NTU", "0.18 NTU", "No"],
             ["Total coliform", "0 positive", "0 of 960 samples", "No"]],
            col_widths=[1.5, 1, 1.4, 0.8])
    b.para("* Lead and copper are sampled at customer taps under the Lead and Copper Rule; all "
           "other contaminants are sampled at plant effluent. NTU = nephelometric turbidity "
           "units.")
    b.heading("Lead service line inventory")
    b.para("The 2024 inventory identified 112 remaining lead service lines in the distribution "
           "system. The city's replacement program, funded by a state revolving loan, commits "
           "to replacing all 112 lines by the end of 2027. Property owners are notified by mail "
           "before replacement work begins on their street.")
    b.heading("Conservation")
    b.para("Average residential consumption fell to 118 gallons per person per day in 2024, "
           "down from 126 in 2023, aided by the smart-meter rollout that reached 78% of "
           "connections by December. The city's tiered summer rates remain in effect from June "
           "through September.")
    b.heading("Capital projects")
    b.para("The council approved an $8.4 million rehabilitation of the reservoir intake tower "
           "for construction in 2025, and design work began on a 2.0 million-gallon elevated "
           "storage tank serving the northeast pressure zone. Both projects are financed "
           "without a rate increase beyond the adopted 3% annual adjustment.")
    b.heading("How to reach us")
    b.para("Questions about this report may be directed to the Public Works Department at City "
           "Hall. The water utility board meets on the second Tuesday of each month, and "
           "meetings are open to the public.")
    b.save(out / "alder_creek_water_quality_2024.pdf")


def build_contract(out: Path):
    b = DocBuilder("MASTER SERVICES AGREEMENT", "SUMMARY OF TERMS", "MSA Summary — Meridian Grid Services")
    b.heading("Master Services Agreement Summary — Meridian Grid Services LLC", 13)
    b.para("This summary condenses the Master Services Agreement between the customer and "
           "Meridian Grid Services LLC for electrical maintenance and inspection services. The "
           "initial term runs from January 1, 2024 through December 31, 2026, renewing "
           "automatically for successive 12-month periods unless either party gives notice. "
           "The named account manager is Sofia Delgado.")
    b.heading("Fee schedule")
    b.table(["Service", "Fee"],
            [["Substation inspection", "$4,200 per visit"],
             ["Emergency callout", "$650 per hour (4-hour minimum)"],
             ["Thermal imaging survey", "$2,800 per site"],
             ["Annual retainer", "$180,000 per year"]],
            col_widths=[1.5, 1.5])
    b.heading("Key terms")
    b.para("Termination for convenience requires 90 days' written notice. Aggregate liability "
           "is capped at two times (2x) the fees paid in the preceding twelve months. The "
           "agreement is governed by the laws of the State of Colorado. Service-level response "
           "for emergency callouts is four business hours from ticket creation. Invoices are "
           "due net-45; late amounts accrue interest at 1.0% per month.")
    b.heading("Scope of services")
    b.para("Covered services include scheduled substation inspection and testing, protective-"
           "relay calibration, infrared thermography, and emergency response. Work outside the "
           "schedule is quoted separately and requires a signed change order before mobilization. "
           "Meridian's crews hold NFPA 70E certification, refreshed annually.")
    b.heading("Reporting and dispute resolution")
    b.para("Meridian delivers a consolidated service report within ten business days of each "
           "month's end, covering completed visits, findings, and open corrective actions. "
           "Disputes not resolved by escalation to executive sponsors within 30 days proceed to "
           "binding arbitration in Denver, Colorado under AAA Commercial Rules.")
    b.heading("Insurance")
    b.para("Meridian maintains commercial general liability coverage of $5 million per "
           "occurrence and names the customer as an additional insured. Certificates of "
           "insurance are furnished annually and upon written request.")
    b.save(out / "meridian_msa_summary.pdf")


def generate(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    build_northwind(out_dir)
    build_aurora(out_dir)
    build_water(out_dir)
    build_contract(out_dir)
    return sorted(out_dir.glob("*.pdf"))


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw_pdfs")
    files = generate(target)
    for f in files:
        with fitz.open(f) as d:
            print(f"{f.name}: {d.page_count} pages")
