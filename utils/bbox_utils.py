import numpy as np

def xywh_to_xyxy(box):
    """
    Convert bounding box from [x, y, width, height] to [x1, y1, x2, y2] format.
    
    Args:
        box: Array with [x, y, width, height] coordinates.
        
    Returns:
        Array with [x1, y1, x2, y2] coordinates.
    """
    x, y, w, h = box
    return np.array([x, y, x + w, y + h])
    
def xyxy_to_xywh(box):
    """
    Convert bounding box from [x1, y1, x2, y2] to [x, y, width, height] format.
    
    Args:
        box: Array with [x1, y1, x2, y2] coordinates.
        
    Returns:
        Array with [x, y, width, height] coordinates.
    """
    x1, y1, x2, y2 = box
    return np.array([x1, y1, x2 - x1, y2 - y1])
    
def get_center_bbox(box):
    """
    Get the center coordinates of a bounding box.
    
    Args:
        box: Array with [x1, y1, x2, y2] coordinates.
        
    Returns:
        Tuple (center_x, center_y).
    """
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2])
    
def get_width_bbox(box):
    """
    Get the width of a bounding box.
    
    Args:
        box: Array with [x1, y1, x2, y2] coordinates.
        
    Returns:
        Width of the bounding box.
    """
    x1, y1, x2, y2 = box
    return x2 - x1
    
def get_height_bbox(box):
    """
    Get the height of a bounding box.
    
    Args:
        box: Array with [x1, y1, x2, y2] coordinates.
        
    Returns:
        Height of the bounding box.
    """
    x1, y1, x2, y2 = box
    return y2 - y1
    
def get_box_area(box):
    """
    Calculate the area of a bounding box.
    
    Args:
        box: Array with [x1, y1, x2, y2] coordinates.
        
    Returns:
        Area of the bounding box.
    """
    x1, y1, x2, y2 = box
    return (x2 - x1) * (y2 - y1)
    
def iou(boxA, boxB):
    """
    Calculate the Intersection over Union (IoU) of two bounding boxes.
    
    Args:
        boxA: First bounding box in [x1, y1, x2, y2] format.
        boxB: Second bounding box in [x1, y1, x2, y2] format.
        
    Returns:
        IoU value between 0 and 1.
    """
    # Determine the coordinates of the intersection rectangle
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    
    # Compute area of intersection
    inter_area = max(0, xB - xA) * max(0, yB - yA)
    
    # Compute area of both bounding boxes
    boxA_area = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxB_area = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    
    # Compute IoU
    iou = inter_area / float(boxA_area + boxB_area - inter_area)
    
    return iou
    
def measure_distance(pointA, pointB):
    """
    Calculate Euclidean distance between two points.
    
    Args:
        pointA: First point coordinates (x, y).
        pointB: Second point coordinates (x, y).
        
    Returns:
        Euclidean distance between the points.
    """
    return np.sqrt(np.sum((np.array(pointA) - np.array(pointB)) ** 2))
    
def get_center_of_bbox(bbox):
    """
    Get the center point of a bounding box.
    
    Args:
        bbox: Bounding box in [x1, y1, x2, y2] format.
        
    Returns:
        Center point coordinates (x, y).
    """
    x1, y1, x2, y2 = bbox
    return [(x1 + x2) / 2, (y1 + y2) / 2]