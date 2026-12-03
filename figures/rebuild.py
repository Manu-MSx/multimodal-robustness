"""Rebuild two Fashion encoder-pair figures from aggregate tables, on CPU."""
import argparse
import csv
from pathlib import Path

from reportlab.lib.colors import HexColor, white
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "encoder_pair"


def rows(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def retention_figure(output):
    estimates = {(r["pair"], r["contrast"]): r for r in rows("retention_intervals.csv")}
    canvas = Canvas(str(output), pagesize=(480, 260), invariant=1)
    canvas.setTitle("Fashion retention contrasts across five training seeds")
    canvas.setFont("Helvetica-Bold", 15)
    canvas.drawString(15, 234, "Fashion retention contrasts across five training seeds")
    canvas.setFont("Helvetica", 10)
    canvas.drawString(15, 215, "Paired means and two-sided 95% t intervals; the same products enter every fit.")

    def x(value):
        return 242 + 3300 * value

    for value in [-.02, -.01, 0, .01, .02, .03, .04, .05]:
        canvas.setStrokeColor(HexColor("#85949d" if value == 0 else "#d5dce0"))
        if value == .02:
            # Preserve the accepted vector overlay, including its line sample and key.
            canvas.addLiteral(
                "q .55 .28 .08 RG [4 3] 0 d 1 w\n"
                "n 308 40 m 308 184 l S\nn 8 38 m 25 38 l S\nQ\n"
                "q .35 .18 .07 rg BT /F1 10 Tf 1 0 0 1 30 35 Tm (Practical margin +0.02) Tj ET Q"
            )
        else:
            canvas.line(x(value), 40, x(value), 184)
        canvas.setFillColor(HexColor("#203039"))
        canvas.drawCentredString(x(value), 26, f"{value:.2f}")

    comparisons = [("Early robust – clean", "early_robust"), ("Late robust – clean", "late_robust"),
                   ("Adaptive – matched Late", "adaptive_dropout")]
    for index, (label, arm) in enumerate(comparisons):
        center = 172 - index * 53
        canvas.setFillColor(HexColor("#152732"))
        canvas.drawString(8, center, label)
        for pair, offset, color in [("original", 5, "#53616d"), ("D8", -7, "#006899")]:
            estimate = estimates[pair, arm]
            y = center + offset
            canvas.setFillColor(HexColor(color))
            canvas.setStrokeColor(HexColor(color))
            canvas.setLineWidth(1.6)
            canvas.line(x(float(estimate["lower"])), y, x(float(estimate["upper"])), y)
            canvas.circle(x(float(estimate["mean"])), y, 3, fill=1)
    canvas.setFillColor(HexColor("#53616d"))
    canvas.drawString(16, 195, "Upper: ResNet-50 / DistilBERT")
    canvas.setFillColor(HexColor("#006899"))
    canvas.drawString(210, 195, "Lower: ResNeXt-50 / BERT-base")
    canvas.setFillColor(HexColor("#203039"))
    canvas.drawCentredString(235, 8, "Difference in mean own-clean retention across 20 stressed conditions")
    canvas.showPage()
    canvas.save()


def validation_figure(output):
    histories = rows("validation_curves.csv")
    selections = {(r["arm"], r["schedule"]): r for r in rows("selected_epochs.csv")}
    canvas = Canvas(str(output), pagesize=(462, 222), invariant=1)
    canvas.setTitle("Fashion replacement encoders: clean validation at seed 101")
    ink, blue, gray, grid = "#25343e", "#006892", "#575f65", "#d9dfe3"

    def label(x, y, text, size=10, bold=False, align="left"):
        canvas.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        canvas.setFillColor(HexColor(ink))
        draw = {"left": canvas.drawString, "center": canvas.drawCentredString, "right": canvas.drawRightString}
        draw[align](x, y, text)

    def pen(shade, width=1, dash=()):
        canvas.setLineWidth(width)
        canvas.setDash(dash)
        canvas.setStrokeColor(HexColor(shade))

    def ring(x, y, shade):
        pen(shade, 1.25)
        canvas.setFillColor(white)
        canvas.circle(x, y, 2.65, fill=1, stroke=1)

    def y(score):
        return 62 + 108 * score / .66

    label(231, 205, "Replacement encoders on clean Fashion validation at seed 101", 13, True, "center")
    panels = [("early_clean", "Early, clean"), ("early_robust", "Early, robust mixed"),
              ("adaptive_dropout", "Adaptive, dropout")]
    for index, (arm, title) in enumerate(panels):
        x0 = 37 + index * 144

        def x(epoch):
            return x0 + 118 * epoch / 40

        label(x0 + 59, 183, title, 10.8, True, "center")
        for tick in [0, .2, .4, .6]:
            pen(grid, .55)
            canvas.line(x0, y(tick), x(40), y(tick))
            if index == 0:
                label(x0 - 4, y(tick) - 3, f"{tick:.1f}", 9, align="right")
        pen("#8a959c", .8, (2, 2))
        canvas.line(x(20), y(0), x(20), y(.66))
        pen(ink, .65)
        canvas.line(x0, y(0), x(40), y(0))
        canvas.line(x0, y(0), x0, y(.66))
        for tick in (0, 10, 20, 30, 40):
            canvas.line(x(tick), y(0), x(tick), y(0) - 2.5)
            label(x(tick), 49, str(tick), 9, align="center")

        markers = []
        for schedule, shade, dash in [("Original", gray, (3.8, 2.5)), ("Stretched", blue, ())]:
            matching = [r for r in histories if (r["arm"], r["schedule"]) == (arm, schedule)]
            marker = selections[arm, schedule]
            if [int(r["epoch"]) for r in matching] != list(range(int(marker["last_epoch"]) + 1)):
                raise ValueError(f"Incomplete observed history: {arm}, {schedule}")
            path = canvas.beginPath()
            for row in matching:
                epoch = int(row["epoch"])
                point = x(epoch), y(float(row["validation_macro_f1"]))
                (path.moveTo if epoch == 0 else path.lineTo)(*point)
            pen(shade, 1.6, dash)
            canvas.drawPath(path)
            markers.append((x(int(marker["epoch"])), y(float(marker["validation_macro_f1"])), shade))
        for marker in markers:
            ring(*marker)

    canvas.saveState()
    canvas.translate(11, 116)
    canvas.rotate(90)
    label(0, 0, "Validation Macro-F1", 9.5, align="center")
    canvas.restoreState()
    label(231, 33, "Completed epoch", 10, align="center")
    for x0, shade, dash, text in [(17, gray, (3.8, 2.5), "Original 20-epoch cosine"),
                                  (158, blue, (), "Stretched 40-epoch cosine")]:
        pen(shade, 1.6, dash)
        canvas.line(x0, 13, x0 + 17, 13)
        label(x0 + 22, 10, text, 9.5)
    ring(314, 13, ink)
    label(322, 10, "Selected epoch", 9.5)
    pen("#8a959c", .95, (2, 2))
    canvas.line(398, 13, 410, 13)
    label(415, 10, "Epoch 20", 9.5)
    canvas.showPage()
    canvas.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New directory outside the release")
    output = parser.parse_args().output.resolve()
    if output.is_relative_to(ROOT) or output.exists():
        parser.error("Choose a new directory outside the release")
    output.mkdir()
    retention_figure(output / "retention_contrasts.pdf")
    validation_figure(output / "encoder_validation_schedules.pdf")
    print(f"Wrote two figures to {output}")


if __name__ == "__main__":
    main()

