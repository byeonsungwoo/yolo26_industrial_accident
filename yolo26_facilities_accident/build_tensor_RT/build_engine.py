from ultralytics import YOLO

m = YOLO("yolo26m-pose.pt")
engine_path = m.export(format="engine", imgsz=640, half=True, dynamic=False, device=0)
