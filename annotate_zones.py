import argparse
import sys
import cv2
import numpy as np


ZONES = [
    {
        "name":  "lane_polygon",
        "label": "Lane Polygon",
        "desc":  "Legal driving area  (WrongLaneDetector)",
        "type":  "polygon",
        "color": (52, 235, 82),   
    },
    {
        "name":  "allowed_vector",
        "label": "Allowed Vector",
        "desc":  "Legal travel direction — click start then end  (WrongLaneDetector)",
        "type":  "vector",         
        "color": (52, 152, 235),   
    },
    {
        "name":  "uturn_zone",
        "label": "U-Turn Zone",
        "desc":  "No-U-turn area  (UTurnDetector)",
        "type":  "polygon",
        "color": (235, 64, 52),   
    },
]

FILL_ALPHA = 0.20
FONT       = cv2.FONT_HERSHEY_SIMPLEX
WINDOW     = "RoadShield  Zone Annotator"

def draw_zones(base, states):
    canvas = base.copy()

    for i, zone in enumerate(ZONES):
        pts       = states[i]["points"]
        completed = states[i]["completed"]
        color     = zone["color"]

        if not pts:
            continue

        if zone["type"] == "vector":
            if len(pts) >= 1:
                cv2.circle(canvas, pts[0], 5, color, -1)
                cv2.circle(canvas, pts[0], 6, (255, 255, 255), 1)
            if len(pts) == 2:
                cv2.arrowedLine(canvas, pts[0], pts[1], color, 2, tipLength=0.3)
                cv2.circle(canvas, pts[1], 5, color, -1)
                cv2.circle(canvas, pts[1], 6, (255, 255, 255), 1)
            continue

        if completed and len(pts) >= 3:
            overlay = canvas.copy()
            cv2.fillPoly(overlay, [np.array(pts, np.int32)], color)
            cv2.addWeighted(overlay, FILL_ALPHA, canvas, 1 - FILL_ALPHA, 0, canvas)

        edge_pts = pts + ([pts[0]] if completed else [])
        for a, b in zip(edge_pts, edge_pts[1:]):
            cv2.line(canvas, a, b, color, 2)

        for pt in pts:
            cv2.circle(canvas, pt, 5, color, -1)
            cv2.circle(canvas, pt, 6, (255, 255, 255), 1)

    return canvas


def draw_hud(canvas, active_idx, states, frame_idx, total):
    h, w = canvas.shape[:2]
    x = 10
    for i, zone in enumerate(ZONES):
        n         = len(states[i]["points"])
        completed = states[i]["completed"]
        is_active = i == active_idx

        status = "done" if completed else (f"{n}pt" if n else "--")
        text   = f"[{i+1}] {zone['label']}  {status}"

        (tw, th), _ = cv2.getTextSize(text, FONT, 0.5, 1)
        bg = zone["color"] if is_active else (45, 45, 45)
        cv2.rectangle(canvas, (x - 4, 5), (x + tw + 6, 5 + th + 10), bg, -1)
        cv2.putText(canvas, text, (x, 5 + th + 4), FONT, 0.5,
                    (255, 255, 255) if is_active else (160, 160, 160), 1, cv2.LINE_AA)
        x += tw + 22

    bar_y = h - 58
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, bar_y), (w, h), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)

    zone = ZONES[active_idx]
    cv2.putText(canvas, f"Active: {zone['label']}  |  {zone['desc']}",
                (10, bar_y + 18), FONT, 0.48, zone["color"], 1, cv2.LINE_AA)
    cv2.putText(canvas,
                "LClick=add pt   RClick=undo   c/Enter=close   r=reset   "
                "Tab=next zone   s=print   q=quit"
                f"      frame {frame_idx} / {total - 1}",
                (10, bar_y + 42), FONT, 0.40, (190, 190, 190), 1, cv2.LINE_AA)

    return canvas


def print_results(states):
    print()
    print("=" * 64)
    print("  Annotated zones — paste into config/settings.py")
    print("=" * 64)
    for i, zone in enumerate(ZONES):
        pts       = states[i]["points"]
        completed = states[i]["completed"]

        if zone["type"] == "vector":
            if len(pts) == 2:
                dx  = pts[1][0] - pts[0][0]
                dy  = pts[1][1] - pts[0][1]
                mag = (dx**2 + dy**2) ** 0.5 or 1.0
                vx, vy = round(dx / mag, 4), round(dy / mag, 4)
                print(f"    allowed_vector = ({vx}, {vy})")
            else:
                print(f"    # allowed_vector — not completed ({len(pts)} / 2 points)")
        elif completed and len(pts) >= 3:
            coords = ", ".join(f"[{x}, {y}]" for x, y in pts)
            print(f"    {zone['name']} = [{coords}]")
        else:
            print(f"    # {zone['name']} — not completed ({len(pts)} points, need >= 3)")
    print("=" * 64)
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="videos/demo.mp4")
    ap.add_argument("--frame", type=int, default=0,
                    help="Frame index to start on")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"[ERROR] cannot open: {args.video}")

    total     = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_idx = max(0, min(args.frame, total - 1))

    def read_frame(idx):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, f = cap.read()
        return f if ok else None

    base = read_frame(frame_idx)
    if base is None:
        sys.exit("[ERROR] could not read frame from video")

    states     = [{"points": [], "completed": False} for _ in ZONES]
    active_idx = 0

    def on_mouse(event, x, y, _flags, _param):
        nonlocal active_idx
        state     = states[active_idx]
        zone_type = ZONES[active_idx]["type"]
        max_pts   = 2 if zone_type == "vector" else 9_999

        if event == cv2.EVENT_LBUTTONDOWN and not state["completed"]:
            if len(state["points"]) < max_pts:
                state["points"].append((x, y))
            if zone_type == "vector" and len(state["points"]) == 2:
                state["completed"] = True

        elif event == cv2.EVENT_RBUTTONDOWN and state["points"]:
            state["points"].pop()
            state["completed"] = False

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW, on_mouse)

    while True:
        canvas = draw_zones(base, states)
        canvas = draw_hud(canvas, active_idx, states, frame_idx, total)
        cv2.imshow(WINDOW, canvas)

        key = cv2.waitKey(20) & 0xFF

        if key == ord('q'):
            print_results(states)
            break

        elif key == ord('s'):
            print_results(states)

        elif key in (ord('c'), 13):  # c or Enter — close polygon
            state = states[active_idx]
            if ZONES[active_idx]["type"] == "polygon" and len(state["points"]) >= 3:
                state["completed"] = True

        elif key == ord('r'):
            states[active_idx] = {"points": [], "completed": False}

        elif key == 9:  # Tab
            active_idx = (active_idx + 1) % len(ZONES)

        elif key in (ord('1'), ord('2'), ord('3')):
            idx = key - ord('1')
            if idx < len(ZONES):
                active_idx = idx

        elif key in (83, ord('n'), ord('.')):
            frame_idx = min(frame_idx + 1, total - 1)
            base = read_frame(frame_idx)

        elif key in (81, ord('b'), ord(',')):
            frame_idx = max(frame_idx - 1, 0)
            base = read_frame(frame_idx)

        elif key == ord('>'):
            frame_idx = min(frame_idx + 50, total - 1)
            base = read_frame(frame_idx)

        elif key == ord('<'):
            frame_idx = max(frame_idx - 50, 0)
            base = read_frame(frame_idx)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
