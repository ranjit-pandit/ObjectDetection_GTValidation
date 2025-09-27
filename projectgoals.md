create a object detection project with gt (ground truth) validation

Object Detection

Object classes: 
1. Person
2. Car
3. Bike
4. Bus
5. Truck
6. Motorcycle
7. Bicycle

Object Detection Alogorithm: YOLOv8

Dataset: 

Validation: 
1. IoU (Intersection over Union) -> 0.5, 0.7, 0.9
2. mAP (mean Average Precision) -> 0.5, 0.7, 0.9
3. mIoU (mean Intersection over Union) -> 0.5, 0.7, 0.9

Inputs: mp4,avi,wmv,jpg,png,img
output: 
1. mp4,avi,wmv,jpg,png,img - with bounding boxes
2. mp4,avi,wmv,jpg,png,img - validated bounding boxes
3. json file with bounding boxes
4. json file with validated bounding boxes

development environment: 
1. windows 10
2. python 3.12
3. opencv

Keep the detection and Validation logic seperate and modular.