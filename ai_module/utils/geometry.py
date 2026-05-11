import math
import cv2
import numpy as np

def bbox_center(bbox):
    x1, y1, x2, y2 = bbox
    return ((x1+x2)/2, (y1+y2)/2)

def top_region(bbox, ratio=0.4):
    x1, y1, x2, y2 = bbox
    height = y2-y1
    return (x1, y1, x2, int(y1+height*ratio))

def point_inside_bbox(point, bbox):
    x1, y1, x2, y2 = bbox
    x, y = point
    return x1 <= x <=x2 and y1 <= y <= y2

def point_inside_polygon(point, polygon):
    poly = np.array(polygon, dtype=np.int32)
    return cv2.pointPolygonTest(poly, point, False) >= 0

def cosine_similarity(a, b):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)

    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0

    return float(np.dot(a, b)/ denom)

def angle_between(a, b):
    score = cosine_similarity(a, b)
    score = max(-1.0, min(1.0, score))
    return math.degrees(math.acos(score))