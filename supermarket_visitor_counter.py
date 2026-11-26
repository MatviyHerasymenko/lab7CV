import argparse
import os
import time
import cv2
import numpy as np
import onnxruntime as ort
import matplotlib.pyplot as plt


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_VIDEO = os.path.join(BASE_DIR, "videos", "supermarket.mp4")
MODEL_PATH = os.path.join(BASE_DIR, "models", "yolov5s.onnx")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

INPUT_SIZE = 640
PERSON_CLASS_ID = 0


def letterbox(image, new_shape=(640, 640)):
    """Масштабує кадр зі збереженням пропорцій та додає відступи."""
    h, w = image.shape[:2]
    scale = min(new_shape[0] / h, new_shape[1] / w)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)

    dw = (new_shape[1] - nw) / 2.0
    dh = (new_shape[0] - nh) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))

    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, scale, left, top


def detect_people_yolov5(session, input_name, frame, conf_thr=0.45, iou_thr=0.45):
    """Детекція людей у кадрі за допомогою YOLOv5 ONNX."""
    img, scale, pad_x, pad_y = letterbox(frame, (INPUT_SIZE, INPUT_SIZE))
    blob = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float16) / 255.0
    blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...]

    preds = session.run(None, {input_name: blob})[0][0].astype(np.float32)

    # Відбираємо лише передбачення з достатньою впевненістю для класу person (id = 0)
    obj_conf = preds[:, 4]
    person_scores = obj_conf * preds[:, 5 + PERSON_CLASS_ID]
    mask = person_scores >= conf_thr
    filtered = preds[mask]
    scores = person_scores[mask]

    if len(filtered) == 0:
        return []

    # Перетворення (cx, cy, w, h) у (x, y, w, h) у координатах початкового кадру
    cx, cy, bw, bh = filtered[:, 0], filtered[:, 1], filtered[:, 2], filtered[:, 3]
    x1 = (cx - bw / 2 - pad_x) / scale
    y1 = (cy - bh / 2 - pad_y) / scale
    w = bw / scale
    h = bh / scale

    boxes = np.stack([x1, y1, w, h], axis=1).astype(int).tolist()
    indices = cv2.dnn.NMSBoxes(boxes, scores.tolist(), conf_thr, iou_thr)

    results = []
    if len(indices) > 0:
        for idx in np.array(indices).flatten():
            bx, by, bw_i, bh_i = boxes[idx]
            bx = max(0, bx)
            by = max(0, by)
            results.append((bx, by, bw_i, bh_i, float(scores[idx])))
    return results


class CentroidTracker:
    """Простий трекер об'єктів за центроїдами для підрахунку унікальних відвідувачів."""

    def __init__(self, max_disappeared=15, max_distance=85, min_hits=4):
        self.next_id = 1
        self.objects = {}       # id -> (cx, cy)
        self.disappeared = {}   # id -> кількість пропущених кадрів
        self.hits = {}          # id -> кількість кадрів, де об'єкт підтверджено
        self.counted_ids = set()
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.min_hits = min_hits

    def update(self, detections):
        centroids = [(x + w // 2, y + h // 2) for (x, y, w, h, _) in detections]

        if len(centroids) == 0:
            for obj_id in list(self.disappeared.keys()):
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    del self.objects[obj_id]
                    del self.disappeared[obj_id]
            return []

        if len(self.objects) == 0:
            assigned = []
            for c, det in zip(centroids, detections):
                oid = self._register(c)
                assigned.append((oid, det))
            return assigned

        obj_ids = list(self.objects.keys())
        obj_centers = np.array([self.objects[oid] for oid in obj_ids])
        new_centers = np.array(centroids)

        # Матриця евклідових відстаней між наявними треками і новими центроїдами
        dists = np.linalg.norm(obj_centers[:, None, :] - new_centers[None, :, :], axis=2)

        used_rows, used_cols = set(), set()
        assigned = []

        # Жадібне зіставлення найближчих пар
        pairs = np.dstack(np.unravel_index(np.argsort(dists.ravel()), dists.shape))[0]
        for r, c_idx in pairs:
            if r in used_rows or c_idx in used_cols:
                continue
            if dists[r, c_idx] > self.max_distance:
                continue

            oid = obj_ids[r]
            self.objects[oid] = centroids[c_idx]
            self.disappeared[oid] = 0
            self.hits[oid] += 1
            if self.hits[oid] >= self.min_hits:
                self.counted_ids.add(oid)

            used_rows.add(r)
            used_cols.add(c_idx)
            assigned.append((oid, detections[c_idx]))

        for r in set(range(len(obj_ids))) - used_rows:
            oid = obj_ids[r]
            self.disappeared[oid] += 1
            if self.disappeared[oid] > self.max_disappeared:
                del self.objects[oid]
                del self.disappeared[oid]

        for c_idx in set(range(len(centroids))) - used_cols:
            oid = self._register(centroids[c_idx])
            assigned.append((oid, detections[c_idx]))

        return assigned

    def _register(self, centroid):
        oid = self.next_id
        self.next_id += 1
        self.objects[oid] = centroid
        self.disappeared[oid] = 0
        self.hits[oid] = 1
        return oid


def save_stats_plot(frame_nums, in_frame_counts, total_counts, out_path):
    """Зберігає графік відвідуваності супермаркету по кадрах."""
    plt.figure(figsize=(10, 4.5))
    plt.plot(frame_nums, in_frame_counts, label="Людей у кадрі", color="#1f77b4")
    plt.plot(frame_nums, total_counts, label="Унікальних відвідувачів (накопичувально)", color="#2ca02c", linewidth=2)
    plt.title("Динаміка відвідуваності супермаркету (YOLOv5)")
    plt.xlabel("Номер кадру")
    plt.ylabel("Кількість людей")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Підрахунок відвідувачів супермаркету (YOLOv5)")
    parser.add_argument("--video", default=DEFAULT_VIDEO, help="Шлях до відео")
    parser.add_argument("--conf", type=float, default=0.45, help="Поріг впевненості YOLOv5")
    parser.add_argument("--step", type=int, default=3, help="Обробляти кожен N-й кадр")
    parser.add_argument("--no-show", action="store_true", help="Запуск без вікна перегляду")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise IOError(f"Не вдалося відкрити відео: {args.video}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_video = os.path.join(OUTPUT_DIR, "supermarket_counted.mp4")
    writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps_in / args.step, (width, height))

    tracker = CentroidTracker(max_disappeared=15, max_distance=90, min_hits=4)

    frame_idx = 0
    processed_idx = 0
    frame_nums, in_frame_hist, total_hist = [], [], []
    saved_shots = 0
    start_time = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_idx += 1
        if frame_idx % args.step != 0:
            continue

        processed_idx += 1
        detections = detect_people_yolov5(session, input_name, frame, conf_thr=args.conf)
        tracked = tracker.update(detections)

        for oid, (x, y, w, h, conf) in tracked:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 220, 0), 2)
            label = f"Visitor #{oid} ({conf * 100:.0f}%)"
            cv2.putText(frame, label, (x, max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 220, 0), 2)

        in_frame = len(tracked)
        total_visitors = len(tracker.counted_ids)

        cv2.rectangle(frame, (10, 10), (315, 72), (0, 0, 0), -1)
        cv2.putText(frame, f"In frame: {in_frame}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Total visitors: {total_visitors}", (20, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 180), 2)

        frame_nums.append(frame_idx)
        in_frame_hist.append(in_frame)
        total_hist.append(total_visitors)

        if in_frame >= 2 and saved_shots < 3 and processed_idx % 120 == 0:
            cv2.imwrite(os.path.join(OUTPUT_DIR, f"supermarket_frame_{frame_idx}.jpg"), frame)
            saved_shots += 1

        writer.write(frame)

        if not args.no_show:
            cv2.imshow("Supermarket Visitor Counter (YOLOv5)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                break

    elapsed = time.time() - start_time
    cap.release()
    writer.release()
    if not args.no_show:
        cv2.destroyAllWindows()

    save_stats_plot(frame_nums, in_frame_hist, total_hist, os.path.join(OUTPUT_DIR, "visitors_stats.png"))

    print(f"Оброблено кадрів: {processed_idx} (із {frame_idx}) | Унікальних відвідувачів: {len(tracker.counted_ids)} | Швидкість: {processed_idx / elapsed:.2f} FPS ({elapsed:.1f} с)")


if __name__ == "__main__":
    main()
