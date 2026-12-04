#pragma once
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <vector>
#include <string>

// Simple struct to hold a single object detection result
struct Detection {
    int class_id;     // ID of the COCO object class
    float confidence; // confiedence level about object detection
    cv::Rect box;     // Bounding box rectangle on the image
};

class YOLOv5Detector {
public:
    // Constructor: sets up the model path and confidence/NMS thresholds
    YOLOv5Detector(const std::string& model_path, float conf_thresh = 0.4f, float nms_thresh = 0.45f);
    
    // Core detection method: takes an image frame and returns all filtered object detections
    std::vector<Detection> detect(const cv::Mat& frame);

private:
    cv::dnn::Net net;             // OpenCV deep learning network container
    float conf_threshold;         // Minimum confidence needed to keep a detection
    float nms_threshold;          // Threshold used to filter out overlapping boxes
    const int input_width = 640;  // Standard YOLOv5 input width
    const int input_height = 640; // Standard YOLOv5 input height
    
    // Standard COCO 80 classes reference list for labeling objects
    const std::vector<std::string> coco_labels = {
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
        "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
        "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
        "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
        "hair drier", "toothbrush"
    };
};