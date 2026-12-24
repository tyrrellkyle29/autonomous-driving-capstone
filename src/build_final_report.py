"""Generate the complete academic submission PDF from the verified stage evidence."""

import io
import json
from pathlib import Path

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports'
OUTPUT = ROOT / 'output' / 'pdf' / 'Autonomous-Driving-Capstone-Final-Submission.pdf'
W, H = letter
MARGIN = 44
CONTENT = W - 2*MARGIN
NAVY = colors.HexColor('#142d48')
TEAL = colors.HexColor('#168877')
BLUE = colors.HexColor('#2e659b')
GRAY = colors.HexColor('#526475')
PALE = colors.HexColor('#ecf3f6')
LINE = colors.HexColor('#dce5eb')
INK = colors.HexColor('#1c3042')


def load(name):
    return json.loads((REPORTS / name).read_text())


def pct(value):
    return f'{100*value:.2f}%'


class Report:
    def __init__(self):
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        self.c = canvas.Canvas(str(OUTPUT), pagesize=letter, pageCompression=1)
        self.c.setTitle('Autonomous Driving - AIML Capstone 1')
        self.c.setAuthor('Tyrrell Kyle')
        self.page = 0
        self.y = 0

    def start(self, section, title, subtitle):
        self.page += 1
        self.c.setFillColor(NAVY)
        self.c.rect(0, H-13, W, 13, fill=1, stroke=0)
        self.c.setFillColor(TEAL)
        self.c.setFont('Helvetica-Bold', 9)
        self.c.drawString(MARGIN, H-39, section.upper())
        self.c.setFillColor(NAVY)
        self.c.setFont('Helvetica-Bold', 25)
        self.c.drawString(MARGIN, H-72, title)
        self.y = H-87
        self.paragraph(subtitle, size=10.1, color=GRAY, after=15)

    def paragraph(self, text, size=10.4, color=INK, after=8, leading=None):
        style = ParagraphStyle('body', fontName='Helvetica', fontSize=size, leading=leading or size*1.36,
                               textColor=color, spaceAfter=0)
        box = Paragraph(text, style)
        _, height = box.wrap(CONTENT, 1000)
        box.drawOn(self.c, MARGIN, self.y-height)
        self.y -= height+after

    def heading(self, text):
        self.c.setFillColor(NAVY)
        self.c.setFont('Helvetica-Bold', 13)
        self.c.drawString(MARGIN, self.y-5, text)
        self.y -= 21

    def table(self, headers, rows, widths, size=9.1):
        values = [headers]+rows
        cell = ParagraphStyle('cell', fontName='Helvetica', fontSize=size, leading=size*1.2, textColor=INK)
        head = ParagraphStyle('head', parent=cell, fontName='Helvetica-Bold', textColor=colors.white)
        table = Table([[Paragraph(str(value), head if i == 0 else cell) for value in row] for i,row in enumerate(values)], colWidths=widths)
        table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),NAVY), ('ROWBACKGROUNDS',(0,1),(-1,-1),[PALE,colors.white]),
                                   ('VALIGN',(0,0),(-1,-1),'TOP'), ('TOPPADDING',(0,0),(-1,-1),6), ('BOTTOMPADDING',(0,0),(-1,-1),6),
                                   ('LEFTPADDING',(0,0),(-1,-1),8), ('RIGHTPADDING',(0,0),(-1,-1),8),
                                   ('LINEBELOW',(0,-1),(-1,-1),0.6,LINE)]))
        _, height = table.wrap(CONTENT, 1000)
        table.drawOn(self.c, MARGIN, self.y-height)
        self.y -= height+12

    def image(self, path, max_height, caption=None):
        reader = ImageReader(str(path)) if isinstance(path, Path) else ImageReader(path)
        width, height = reader.getSize()
        factor = min(CONTENT/width, max_height/height)
        iw, ih = width*factor, height*factor
        self.c.drawImage(reader, (W-iw)/2, self.y-ih, width=iw, height=ih, preserveAspectRatio=True, mask='auto')
        self.y -= ih+7
        if caption:
            self.paragraph(caption, size=8.8, color=GRAY, after=10)

    def finish(self):
        if self.y < 56:
            raise RuntimeError(f'Page {self.page} exceeds layout boundary ({self.y:.1f})')
        self.c.setStrokeColor(LINE)
        self.c.line(MARGIN, 42, W-MARGIN, 42)
        self.c.setFillColor(GRAY)
        self.c.setFont('Helvetica', 8)
        self.c.drawString(MARGIN, 27, 'AIML CAPSTONE 1  /  Tyrrell Kyle  /  Final submission')
        self.c.drawRightString(W-MARGIN, 27, str(self.page))
        self.c.showPage()


def main():
    audit = load('stage-01-audit.json')
    clean = load('stage-02-cleaning.json')
    split = load('stage-03-split.json')
    pilot = load('stage-04-full-validation.json')
    frozen = load('stage-05-final-selection.json')
    test = load('stage-06-test-results.json')
    tesla = load('stage-07-tesla-analysis.json')
    checks = load('stage-08-verification.json')
    assert checks['status'] == 'passed'
    report = Report()
    t = test['full_test_operating_point']
    v = frozen['validation_operating_point']

    report.start('Final capstone submission | Simplilearn AIML', 'Autonomous Driving',
                 '<b>Prepared by Tyrrell Kyle</b><br/>Vehicle object detection and historical Tesla fatal-accident analysis  |  December 2026')
    report.heading('Project objective')
    report.paragraph('Develop a CNN-based system for recognizing and localizing road objects, and separately examine the historical Tesla fatal-accident dataset for casualty, geographic, temporal, vehicle-model and Autopilot-related patterns.')
    report.table(['Part 1  |  Vehicle detection', 'Part 2  |  Accident analysis'], [
        ['5,590 reconciled images<br/>17,862 annotations<br/>11 object classes', '294 identified fatal-accident cases<br/>353 reported deaths<br/>2013 to January 2023'],
        ['841 held-out test images<br/>57.71% precision / 31.62% recall<br/>40.86% F1', '16 cases with positive verified Autopilot-death fields<br/>19 dataset-coded verified deaths']
    ], [262,262], size=10.4)
    report.heading('Sequential methodology')
    report.table(['Stage', 'Deliverable'], [[a,b] for a,b in [
        ('01','Source inventory and raw-data integrity'),('02','Image-label matching, duplicate quarantine and accident cleaning'),
        ('03','Leakage-controlled train / validation / test partition'),('04','Four CNN architecture pilots and comparative validation'),
        ('05','Seven training epochs, targeted crops, resolution experiment and freeze'),('06','One-time held-out test and inference review'),
        ('07','Tesla accident and Autopilot descriptive analysis'),('08','Final reconciliation and portfolio handoff')]], [54,470], size=9.2)
    report.paragraph(f'<b>Verification:</b> {checks["check_count"]} final integrity checks passed. The project is an educational capstone with demonstrated learning and limitations, including weak small-object and rare-class recall; it is unsuitable for safety-critical deployment.',size=9.5,color=GRAY)
    report.finish()

    report.start('Part 1 | Stages 1-3', 'Data preparation and split', 'Preserve original inputs, reconcile every annotation, and isolate related images before training.')
    report.heading('Source accountability')
    report.table(['Measure','Count','Disposition'],[
        ['Original annotation rows','351,549','All source rows accounted for'],['Labeled image IDs','110,000','Unique IDs in source labels'],
        ['Available image files','5,626','All decoded and matched to labels'],['Missing image IDs','104,374','333,582 annotations excluded from training'],
        ['Matched annotations','17,967','No geometry violations detected'],['Conflicting duplicate pairs','18','36 image IDs and 105 annotations quarantined'],
        ['Clean image IDs','5,590','Unique retained image file hashes'],['Clean annotations','17,862','All boxes linked to retained images']
    ],[200,84,240],size=9.0)
    report.heading('Duplicate safeguards')
    report.paragraph('The script matched exact filename stems, verified bounding-box limits, and compared SHA-256 hashes. Side-by-side review found nine duplicate pairs differing only in box placement, six with different object counts, and four with class disagreements (one overlaps both categories). Conflicting copies were quarantined rather than arbitrarily relabeled. Original files remain unchanged.')
    report.heading('Group-controlled partition (seed 42)')
    report.table(['Split','Images','Annotations','Groups'],[[k.title(),f'{r["image_ids"]:,}',f'{r["annotations"]:,}',f'{r["groups"]:,}'] for k,r in split['splits'].items()],[184,112,126,102],size=9.3)
    report.paragraph('Related image groups were formed using exact file and pixel hashes, perceptual hashes, and scene similarity. No recorded similarity link, file hash, pixel hash or group crosses the partitions. Explicit camera or recording-session identifiers are unavailable, so undetected related scenes remain possible.',size=9.7)
    report.finish()

    report.start('Part 1 | Stages 4-5', 'Architecture and training', 'Compare four CNN-based detectors on common training and validation data, then optimize without inspecting test outcomes.')
    report.table(['CNN candidate','Full validation pilot mAP50-95','CPU inference ms/image'],[[r['architecture'].replace('_',' '),pct(r['map_50_95']),f'{r["inference_seconds"]/840*1000:.2f}'] for r in pilot['results']],[194,184,146],size=9.2)
    report.paragraph('SSDLite MobileNetV3 ranked first in the common pilot (two epochs, 96 training images), as a lightweight starting architecture. Faster R-CNN, RetinaNet and FCOS were trained and evaluated; YOLO, EfficientDet and DETR were reviewed as alternatives. Pilot scores are intentionally distinguished from final model results.')
    report.image(REPORTS/'figures'/'stage-08-model-performance.png',195,'Left: full-frame validation AP across seven training epochs. Right: the frozen checkpoint evaluated at the same operating confidence and IoU on validation and test.')
    report.heading('Training and validation decisions')
    report.paragraph('Epochs 1-3 processed all 3,909 training images. Epochs 4-7 added 1,200 targeted crops per epoch for rare classes and small objects. The 512 x 512 input experiment in epochs 6-7 did not outperform the 320 x 320 checkpoint. Across seven epochs, 32,163 exposures were accounted for. All checkpoint hashes were verified.')
    report.heading('Frozen inference configuration')
    report.paragraph('Epoch 5, 320 x 320; full frame plus four overlapping tiles; class-aware NMS IoU 0.35; cross-class NMS IoU 0.80; confidence 0.35; maximum 100 detections per image. This setting achieved the highest validation F1 among the two resolutions, seven suppression configurations and eight confidence thresholds tested.')
    report.finish()

    report.start('Part 1 | Stage 6', 'Independent test results', '841 held-out images / 2,688 ground-truth objects / fixed confidence 0.35 and class-aware IoU 0.50.')
    report.table(['Metric','Validation','Held-out test'],[
        ['Precision',pct(v['precision']),pct(t['precision'])],['Recall',pct(v['recall']),pct(t['recall'])],['F1',pct(v['f1']),pct(t['f1'])],
        ['mAP50-95',pct(frozen['validation_map_50_95']),pct(test['coco_metrics']['map_50_95'])],
        ['mAP50',pct(frozen['validation_map_50']),pct(test['coco_metrics']['map_50'])],
        ['Small-object AP',pct(frozen['validation_small_ap']),pct(test['coco_metrics']['small_ap'])]
    ],[204,160,160],size=9.1)
    report.paragraph('The test evaluator recorded <b>850 true positives, 623 false positives and 1,838 false negatives.</b> Precision measures correct predictions among predictions. Recall measures detected reference objects among reference objects. F1 balances the two. COCO AP measures ranked detection accuracy across confidence scores and IoU thresholds.')
    report.heading('Class-level operating performance')
    report.table(['Class','Support','Precision','Recall','F1','AP50-95'],[[label.replace('_',' '),str(r['ground_truth_support']),pct(r['precision']),pct(r['recall']),pct(r['f1']),pct(r['ap_50_95'])] for label,r in test['per_class'].items()],[158,62,76,76,76,76],size=8.0)
    report.paragraph('No correct operating-point matches were recorded for motorcyclists, non-motorized vehicles or pedestrians. Small and rare object detection remain material limitations. The held-out result is an independent educational evaluation, not a deployment readiness claim.',size=9.1,color=GRAY)
    report.finish()

    report.start('Part 1 | Stage 6 qualitative evidence', 'Sample image inference', 'Ground-truth boxes are green; predicted classes and bounding boxes are amber. Fixed sample seed 42, from distinct test-image groups.')
    # The first three rows are predetermined by the original review seed, not selected by success.
    with Image.open(ROOT/'data'/'stage-06'/'test-inference-review.jpg') as sheet:
        sample = sheet.crop((0, 0, sheet.width, sheet.height//2))
        buffer = io.BytesIO()
        sample.save(buffer, format='JPEG', quality=92)
        buffer.seek(0)
        report.image(buffer, 515, 'First three of the six fixed review examples. All six are retained in the local qualitative review sheet.')
    report.paragraph('The sample shows a vehicle with overlapping class predictions and missed distant vehicles, a pickup classified as a car with an unrelated false detection, and a blurred car receiving conflicting labels. The full six-image review also includes successful bus and single-unit truck detections. No test outcome was used to alter model weights or thresholds.',size=9.5)
    report.finish()

    report.start('Part 2 | Stage 7', 'Tesla accident distribution', 'Descriptive analysis of the supplied historical fatal-accident file, independently reconciled to 294 unique cases and 353 deaths.')
    report.paragraph('The source has 307 rows: 294 identified cases and 13 non-case rows. Five source year/date inconsistencies were flagged, and calendar year was derived from the recorded date. Holland was normalized to Netherlands; ambiguous state and model codes remain unverified. Missing and dash values remain unknown.')
    report.image(REPORTS/'figures'/'stage-07-tesla-analysis.png',390,'Four source-backed views of recorded cases, reported fatalities, geographic distribution and overlapping Autopilot indicators.')
    report.heading('Time and geography')
    report.paragraph('The 2022 calendar-year grouping contains 93 cases and 116 reported deaths, the highest recorded annual count. The 2023 period ends January 17 and all three cases are date/year flagged. Excluding all five flagged cases gives 289 cases and 348 deaths, with 2022 still the highest year. The United States accounts for 215 cases and 261 deaths; California has 91 cases and Florida 32. Detailed daily, annual, state, country and weekday aggregates are generated by the analysis code.')
    report.finish()

    report.start('Part 2 | Stage 7 casualty and automation', 'Fatalities and Autopilot', 'Recorded positive indicators are distinguished from missing values and overlapping fields.')
    report.table(['Fatalities per case','Cases'],[[k,str(n)] for k,n in tesla['dataset']['deaths_per_accident_distribution'].items()],[262,262],size=9)
    report.table(['Source role field','Positive cases','Numeric total'],[[key,str(r['positive_cases']),str(r['numeric_sum'])] for key,r in tesla['casualty_roles'].items()],[254,135,135],size=9)
    report.paragraph('117 cases have a driver indicator; 43 have an occupant indicator (14.63% of the 294 cases); 44 have a cyclist/pedestrian indicator, and 110 have a positive other-vehicle field. One case has both a driver/occupant and cyclist/pedestrian indicator. Role totals account for 341 of 353 fatalities; 12 are unallocated across eight cases. Field-positive case counts do not establish all collisions.',size=9.3)
    report.table(['Autopilot-related source field','Positive cases','Numeric sum'],[
        ['Autopilot claimed','35','38'],['Verified Autopilot deaths','16','19'],['Verified deaths + NHTSA SGO','24','27']
    ],[254,135,135],size=9)
    report.paragraph('The three fields overlap. The 16 verified-positive cases are included among the 24 broader-positive cases. The verified field is blank or dash in 278 of 294 cases. Model S has 45 cases, Model 3 has 39, X has 17 and Y has 10; 183 cases have unknown or unverified model codes. Counts alone cannot rank safety by car model or driving mode.',size=9.3)
    report.finish()

    report.start('Stage 8 | Submission traceability', 'Conclusion and verification', 'Each course task has corresponding inspectable code, data-quality evidence and result files.')
    report.table(['Simplilearn task','Repository evidence'],[
        ['Create training structure and prepare data','Stage 1-3 reports; audit_datasets.py, reconcile_datasets.py, split_datasets.py'],
        ['Select CNN architecture and train detector','Stage 4-5 reports; benchmark_detectors.py, train_selected_detector.py, optimize_detector.py'],
        ['Evaluate test results and run sample inference','Stage 6 evaluation; evaluate_final_test.py, fixed six-image local review'],
        ['Inspect and clean Tesla records','Stage 2 cleaning decisions; resolve_conflicts.py'],
        ['Explore dates, geography, victims and other vehicles','Stage 7 analysis; annual, daily, geographic and per-case summaries'],
        ['Study models and verified Autopilot deaths','Stage 7 report; descriptive counts, field overlap and missingness checks']
    ],[214,310],size=9)
    report.heading('What the results support')
    report.paragraph('The object detector demonstrates learning and reproducible evaluation at seven epochs, but its low held-out recall and rare-class results require honest disclosure. The accident analysis establishes descriptive historical patterns in reported fatal cases. It cannot determine causal Autopilot effects or relative road safety without verified driving-mode exposure, nonfatal incidents and comparable manual-driving data.')
    report.heading('Sources and reproducibility')
    report.paragraph('Simplilearn AIML Capstone 1 problem statement, supplied by the learner. Source datasets: Images.zip, labels.csv, Tesla - Deaths.csv. Torchvision documented detector architectures (docs.pytorch.org/vision/stable/models.html). NHTSA Level 2 ADAS crash-reporting summary, June 2022 (nhtsa.gov/sites/nhtsa.gov/files/2022-06/ADAS-L2-SGO-Report-June-2022.pdf).',size=9.1)
    report.paragraph('Repository: https://github.com/tyrrellkyle29/autonomous-driving-capstone<br/>Final integrity evidence: reports/stage-08-verification.json. The source code, aggregate evidence, and reproducibility instructions are versioned; original course data, checkpoints and course-image review sheets remain local.',size=9.1,color=GRAY)
    report.finish()
    report.c.save()
    print(f'Final submission PDF: {OUTPUT}')


if __name__ == '__main__':
    main()
