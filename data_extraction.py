import cv2
import json
from ultralytics import YOLO
from paddleocr import PaddleOCR
import numpy as np

YOLO_MODEL_PATH = "model.pt"  # Path to your trained YOLO model
IMAGE_PATH = "test1.jpg"   # Input image path
NORMALIZE_COORDS = True      # Whether to include normalized coordinates
CONF_THRESHOLD = 0.25        # YOLO confidence threshold

# Initialize YOLO and PaddleOCR
model = YOLO(YOLO_MODEL_PATH)
ocr = PaddleOCR(use_textline_orientation=True, lang='en')  # English OCR, word-level

# -----------------------------
# HELPER FUNCTIONS
# -----------------------------
def normalize_bbox(bbox, width, height):
    x1, y1, x2, y2 = bbox
    return [x1/width, y1/height, x2/width, y2/height]

def detect_region_type(word_boxes):
    """
    Decide if region is a table or key-value based on OCR layout.
    Simple heuristic:
      - table: more than 1 line and lines have same number of words
      - key-value: otherwise
    """
    lines = {}
    for word in word_boxes:
        x1, y1, x2, y2 = word['bbox']
        mid_y = int((y1 + y2)/2)
        lines.setdefault(mid_y, []).append(word)
    line_lengths = [len(words) for words in lines.values()]
    if len(line_lengths) > 1 and len(set(line_lengths)) == 1:
        return "table"
    return "key_value"

def extract_key_value(text_lines):
    """
    Convert OCR lines to key-value pairs if possible
    """
    data = {}
    for line in text_lines:
        if ":" in line:
            key, value = line.split(":", 1)
            data[key.strip()] = value.strip()
    return data

def extract_table(word_boxes):
    """
    Very basic table extraction:
      - columns inferred from x-center clustering
      - rows inferred from y-center clustering
    """
    # Compute centers
    centers = [( (b[0]+b[2])/2, (b[1]+b[3])/2, w['text']) for w,b in zip(word_boxes,[w['bbox'] for w in word_boxes])]
    centers = sorted(centers, key=lambda x: (x[1], x[0]))  # sort by y then x
    rows = []
    row_thresh = 10  # pixels tolerance to group in row
    current_row = []
    last_y = None
    for cx, cy, text in centers:
        if last_y is None or abs(cy - last_y) <= row_thresh:
            current_row.append((cx, text))
        else:
            rows.append(current_row)
            current_row = [(cx, text)]
        last_y = cy
    if current_row:
        rows.append(current_row)
    # Sort each row by x
    table = []
    for row in rows:
        row_sorted = [text for _, text in sorted(row, key=lambda x: x[0])]
        table.append(row_sorted)
    return table


img = cv2.imread(IMAGE_PATH)
height, width = img.shape[:2]

results = model(IMAGE_PATH, conf=CONF_THRESHOLD)[0]

output_json = {"regions": []}

for box in results.boxes:
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    conf = float(box.conf)

    crop = img[y1:y2, x1:x2]

    # OCR
    ocr_result = ocr.ocr(crop, cls=True)
    word_boxes = []
    text_lines = []
    for line in ocr_result:
        for word_info in line:
            bbox = word_info[0]
            text = word_info[1][0]
            word_boxes.append({"bbox": [int(bbox[0][0])+x1, int(bbox[0][1])+y1,
                                        int(bbox[2][0])+x1, int(bbox[2][1])+y1],
                               "text": text})
        # combine line texts
        line_text = " ".join([w[1][0] for w in line])
        text_lines.append(line_text)

    region_type = detect_region_type(word_boxes)

    region_entry = {
        "bbox": {
            "xyxy": [x1, y1, x2, y2]
        },
        "confidence": conf,
        "raw_text": "\n".join(text_lines),
        "region_type": region_type
    }

    if NORMALIZE_COORDS:
        region_entry["bbox"]["normalized"] = normalize_bbox([x1, y1, x2, y2], width, height)

    # Extract structured info
    if region_type == "key_value":
        region_entry["extracted_fields"] = extract_key_value(text_lines)
    elif region_type == "table":
        region_entry["table"] = extract_table(word_boxes)

    output_json["regions"].append(region_entry)

# Save JSON
with open("output.json", "w", encoding="utf-8") as f:
    json.dump(output_json, f, indent=2)

print("Inference + JSON extraction complete. Saved as output.json")