from ultralytics import YOLO 

model = YOLO('yolov8n.pt')  # load a pretrained model (recommended for training)

results = model.predict('C:/Users/preet/PROJECTS/football_analysis/input_videos', save=True)
print(results[0])
print('=====================================')
for box in results[0].boxes:
    print(box)