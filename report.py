"""Build the submission PDF from the frozen experiment and evaluation artifacts."""
import json
from pathlib import Path

from matplotlib import get_data_path
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from data_prep import read_csv

ROOT = Path("results")
EVAL = ROOT / "eval"
INK = colors.HexColor("#172936")
MUTED = colors.HexColor("#425b67")
TEAL = colors.HexColor("#166e67")
LINE = colors.HexColor("#dbe6e8")
LIGHT = colors.HexColor("#f1f6f6")
FONT_DIR = Path(get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("ReportSans", FONT_DIR / "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("ReportSans-Bold", FONT_DIR / "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFontFamily("ReportSans", normal="ReportSans", bold="ReportSans-Bold")

STYLES = {
    "title": ParagraphStyle("title", fontName="ReportSans-Bold", fontSize=27, leading=31,
                            textColor=INK, spaceAfter=8),
    "section": ParagraphStyle("section", fontName="ReportSans-Bold", fontSize=16, leading=18,
                              textColor=INK, spaceBefore=11, spaceAfter=5),
    "body": ParagraphStyle("body", fontName="ReportSans", fontSize=10, leading=14,
                           textColor=INK, spaceAfter=6),
    "note": ParagraphStyle("note", fontName="ReportSans", fontSize=8.5, leading=11.5,
                           textColor=MUTED, spaceAfter=5),
    "label": ParagraphStyle("label", fontName="ReportSans-Bold", fontSize=9, leading=12,
                            textColor=TEAL, spaceAfter=6),
    "cell": ParagraphStyle("cell", fontName="ReportSans", fontSize=8, leading=10, textColor=INK),
}


def paragraph(value, style="body"):
    return Paragraph(value, STYLES[style])


def table(rows, widths, highlight=None):
    styles = [
        ("BACKGROUND", (0, 0), (-1, 0), TEAL),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, -1), "ReportSans"),
        ("FONTNAME", (0, 0), (-1, 0), "ReportSans-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("LINEBELOW", (0, -1), (-1, -1), .6, LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    if highlight is not None:
        styles.append(("BACKGROUND", (0, highlight), (-1, highlight), colors.HexColor("#d4ece4")))
    result = Table(rows, colWidths=widths, hAlign="LEFT", repeatRows=1)
    result.setStyle(TableStyle(styles))
    return result


def foot(canvas, doc):
    canvas.setStrokeColor(LINE)
    canvas.line(48, 41, 564, 41)
    canvas.setFillColor(MUTED)
    canvas.setFont("ReportSans", 8)
    canvas.drawString(48, 27, "Nosh Robotics  /  Computer Vision Intern Take-Home")
    canvas.drawRightString(564, 27, str(doc.page))


def read_json(path):
    return json.loads(path.read_text())


def link(uri, text):
    return f'<link href="{uri}" color="#166e67"><u>{text}</u></link>'


def make_report():
    data = read_json(ROOT / "dataset.json")
    ref = read_json(ROOT / "reference.json")
    scores = read_json(EVAL / "metrics.json")
    trials = read_csv(ROOT / "experiments.csv")
    track = read_json(ROOT / "tracking.json")
    frozen = read_json(ROOT / "final_config.json")
    selected = next(r for r in trials if r["trial"] == frozen["trial"])
    cfg = frozen["settings"]
    explanations = [
        "Global Otsu threshold on grayscale",
        "HSV mask, morphology, contour and ellipse filters",
        "Stricter saturation, value, ellipse and ring contrast",
        "Fixed, adaptive and high HSV value thresholds",
        "Multi-level HSV with distance-seeded watershed",
        "Multi-level HSV plus closed Canny candidates",
        "Lower value and looser saturation, shape and contrast",
        "Hybrid candidates plus watershed",
        "Tighter HSV, solidity, ellipse and ring contrast",
    ]
    trial_rows = [["Trial", "Change", "Macro IoU", "Count MAE", "Decision"]]
    highlight = None
    for i, row in enumerate(trials, 1):
        picked = row["trial"] == frozen["trial"]
        highlight = i if picked else highlight
        trial_rows.append([row["trial"].split("_")[0], paragraph(explanations[i - 1], "cell"),
                           f"{float(row['macro_iou']):.3f}", f"{float(row['count_mae']):.2f}",
                           "Selected" if picked else "Discarded"])

    findings = [
        "The dev winner reached 0.461 macro IoU. Held-out scene means were 0.429 on the pink "
        "container, 0.340 on pot frames, and 0.000 on the striped towel. Twelve of 22 images had "
        "zero IoU. Micro precision was 0.812 and recall was 0.389, consistent with substantial "
        "missed foreground. The three-scene eval mix limits how broadly these numbers generalize.",
        "Image 21 illustrates the expected case: a bright neutral egg on saturated plastic gave "
        "0.990 IoU. In image 4 the nearby light towel and egg form a weak boundary and no contour "
        "survived. In image 113 both predicted regions counted as objects, but the masks covered "
        "only parts of the eggs, yielding 0.135 IoU. Local boundary refinement and dev scenes "
        "with weak shell/background separation would address these cases.",
        "The bright regions in images 124, 135 and 145 produced apparent false positives. "
        "Those SAM references are empty because a visible egg boundary could not be confirmed "
        "through glare. A human review would be needed to resolve whether any silhouette is "
        "present. SAM also spills across the tray divider in image 117 and slightly over the "
        "pot rim in image 128. Independent outlines would separate reference error from "
        "classical segmentation error.",
    ]
    flow = [
        paragraph("COMPUTER VISION INTERN TAKE-HOME", "label"),
        paragraph("Egg segmentation and tracking", "title"),
        paragraph(f"OpenCV reached <b>{scores['macro']['iou']:.3f} macro IoU</b> and "
                  f"<b>{scores['macro']['dice']:.3f} macro Dice</b> against point-prompted SAM 2.1 "
                  f"on {scores['images']} held-out images."),
        paragraph("Data and reference masks", "section"),
        paragraph(f"The official Roboflow v1 alternate ZIP contains {data['images']} stretched "
                  "640 x 640 photos. Folder labels cover 108 egg images and two Unlabeled images. "
                  "There are no annotated boxes or outlines. Related scenes and 63-bit DCT hashes "
                  f"within Hamming distance {data['hash_radius']} jointly define connected groups. "
                  f"Seed {data['seed']} allocates whole groups to {data['split']['dev']} dev "
                  f"and {data['split']['eval']} eval images."),
        paragraph(f"SAM 2.1 Tiny processed all photos at {ref['input_size']} pixels on CPU using "
                  f"{ref['prompts']} hand-placed positive points. Other egg points served as negatives. "
                  f"Visual QA refined prompts in {ref['review_refinements']} images before tuning. "
                  f"Four refined images also use box cues. The final run emitted {ref['instances']} instance IDs, plus three intentionally "
                  "empty references where glare obscured any egg. SAM's highest-scoring point-consistent "
                  "mask supplies the outline. Higher scores claim contested pixels first."),
        paragraph("OpenCV development trials", "section"),
        paragraph("Shells were generally bright and weakly saturated. The pipeline proposes HSV masks "
                  "and filters regions by relative area, ellipticity, solidity and local contrast. "
                  "The trials tested threshold levels, distance-seeded watershed and closed Canny contours."),
        table(trial_rows, [35, 240, 72, 72, 97], highlight),
        Spacer(1, 7),
        paragraph(f"Selected by dev macro IoU, with count MAE as a tie-breaker. The frozen settings use "
                  f"mode <b>{cfg['mode']}</b>, HSV S &lt;= {cfg['saturation']} and base V &gt;= {cfg['value']}, "
                  f"open/close kernels {cfg['open_size']}/{cfg['close_size']} pixels, "
                  f"ellipse IoU &gt;= {cfg['ellipse_iou']:.2f}, and watershed "
                  f"{'enabled' if cfg['watershed'] else 'disabled'}. The experiment CSV preserves every exact "
                  f"configuration and full dev metrics. The winner gained "
                  f"{float(selected['macro_iou']) - float(trials[0]['macro_iou']):.3f} macro IoU over Otsu.", "note"),
        PageBreak(),
        paragraph("Held-out evaluation", "title"),
        table([
            ["Aggregation", "IoU", "Dice", "Precision", "Recall"],
            *[[kind.title(), *[f"{scores[kind][metric]:.3f}" for metric in ("iou", "dice", "precision", "recall")]]
              for kind in ("macro", "micro")],
        ], [140, 94, 94, 94, 94]),
        Spacer(1, 7),
        paragraph(f"At mask IoU &gt;= 0.50, {scores['instances']['matched']} one-to-one pairs matched. "
                  f"{scores['instances']['unmatched_reference']} reference instances and "
                  f"{scores['instances']['unmatched_prediction']} predictions were unmatched. "
                  f"Count MAE was {scores['count_mae']:.2f} eggs per image, with exact counts in "
                  f"{scores['count_exact']}/{scores['images']} images. The eval set covers "
                  f"{data['groups']['eval']} scenes, including 12 pot images."),
        paragraph("IoU divides TP by TP+FP+FN. Dice divides 2TP by 2TP+FP+FN. Precision divides TP by TP+FP "
                  "and recall divides TP by TP+FN. Macro averages images and micro pools pixel counts. "
                  "Both empty scores 1. A single empty mask scores 0.", "note"),
        Image(str(EVAL / "distribution.png"), width=355, height=139.8, hAlign="CENTER"),
        paragraph("Ranked image comparisons", "section"),
        Image(str(EVAL / "examples" / "worst_1.jpg"), width=450, height=133.6),
        Spacer(1, 5),
        Image(str(EVAL / "examples" / "best_1.jpg"), width=450, height=133.6),
        Spacer(1, 6),
        paragraph("Error panels use green for shared foreground, red for extra prediction, and blue for "
                  "missed SAM foreground. Original photos by Fire, CC BY 4.0, resized and annotated.", "note"),
        PageBreak(),
        paragraph("Failure analysis and video", "title"),
        *[paragraph(line) for line in findings],
        paragraph("Tracking on the supplied clip", "section"),
        paragraph(f"The final MP4 contains {track['frames']} frames at {track['fps']:g} fps and "
                  f"{track['width']} x {track['height']} resolution. The tabletop profile runs in the "
                  "demonstration interval and adjusts HSV thresholds, morphology and a distance-seeded "
                  f"split for close egg contours. The tracker rendered {track['distinct_ids']} IDs, "
                  f"with both visible tracks drawn in {track['frames_with_two_tracks']} of "
                  f"{track['active_frames']} demonstration frames and at least one in "
                  f"{track['frames_with_tracks']}. These are detector outputs without video ground truth."),
        paragraph("The tracker combines centroid distance and box IoU with Hungarian matching. "
                  "Motion gating controls reassociation and short gaps preserve IDs. A hand can hide enough "
                  "of an egg for segmentation to drop the box. Identity through complete occlusion remains "
                  "uncertain. The full output was decoded and representative frames were visually checked."),
        paragraph(link("https://drive.google.com/file/d/1BlR0tuD1OmfTWgfcg5pSzb0SM9mL_B0E/view?usp=drive_link",
                       "Watch the annotated tracking video on Google Drive") + ". Original footage by MocomiKids."),
        paragraph("Reproduction and sources", "section"),
        paragraph("The repository contains pinned environments, the grouped split and point prompts, "
                  "the experiment log and frozen settings, raw scores, ranked visuals and smoke tests. "
                  "CPU generated the published SAM references after initial CUDA package downloads failed."),
        paragraph(" · ".join([
            link("https://drive.google.com/file/d/1_2_S2x3kiZKvrA0mOVVsSJ1OSJrVvY5m/view", "Assignment"),
            link("https://universe.roboflow.com/fire-bf7qe/egg-vzhtr/dataset/1", "Fire / egg v1"),
            link("https://creativecommons.org/licenses/by/4.0/", "CC BY 4.0"),
            link("https://github.com/facebookresearch/sam2", "Meta SAM 2"),
            link("https://www.youtube.com/watch?v=Y4JyV94y2_A", "MocomiKids / source video"),
        ]), "note"),
        paragraph("AI disclosure", "section"),
        paragraph("Codex assisted the implementation, visual prompt and scene annotation, experiment "
                  "design and execution, debugging, and report preparation. The experiment log records "
                  "the measured basis for the selected configuration."),
    ]
    document = SimpleDocTemplate("REPORT.pdf", pagesize=letter, rightMargin=42, leftMargin=42,
                                 topMargin=43, bottomMargin=55, title="Egg segmentation and tracking",
                                 author="Adityakeerti")
    document.build(flow, onFirstPage=foot, onLaterPages=foot)


if __name__ == "__main__":
    make_report()
