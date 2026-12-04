/** This file implements the YOLOv5Detector class, acting as a modular 
 * black-box detector for NeuroLens. It loads a YOLOv5s 
 * ONNX model, handles image preprocessing, runs the forward 
 * inference pass via OpenCV DNN, parses raw anchor tensor outputs, applies confidence 
 * filtering and Non-Maximum Suppression.
 * Returns a clean vector of bounding box detections for downstream ROS nodes.
 */
#include "detector.h"

// Constructor: grabs the model path and thresholds, loads the ONNX file into OpenCV DNN
YOLOv5Detector::YOLOv5Detector(const std::string& model_path, float conf_thresh, float nms_thresh)
    : conf_threshold(conf_thresh), nms_threshold(nms_thresh) {
    net = cv::dnn::readNetFromONNX(model_path);
    
    // Default to CPU execution for inference backend
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
}

// detection method, runs input frame through the network and returns bounding boxes
std::vector<Detection> YOLOv5Detector::detect(const cv::Mat& frame) {
    int original_w = frame.cols;
    int original_h = frame.rows;

    // Preprocessing: convert the raw image frame into a standardized 640x640 blob tensor
    cv::Mat blob;
    cv::dnn::blobFromImage(frame, blob, 1.0 / 255.0, cv::Size(input_width, input_height), cv::Scalar(0, 0, 0), true, false);
    net.setInput(blob);

    //Forward Pass: push the blob through the network to generate raw prediction layers
    std::vector<cv::Mat> outputs;
    std::vector<cv::String> outNames = net.getUnconnectedOutLayersNames();
    net.forward(outputs, outNames);

    // YOLOv5 output shape: [1, 25200, 85] for 640x640 input
    // Layout: [x_center, y_center, width, height, object_confidence, 80 class scores...]
    cv::Mat output = outputs[0];
    int dimensions = output.size[2];
    int rows = output.size[1];

    // Get raw data pointer to step through each anchor prediction 
    float* data = (float*)output.data;

    std::vector<int> class_ids;
    std::vector<float> confidences;
    std::vector<cv::Rect> boxes;

    // Scaling factors to map 640x640 model outputs back up to original image dimensions
    float x_factor = (float)original_w / input_width;
    float y_factor = (float)original_h / input_height;

    // Loop through all predicted anchor boxes
    for (int i = 0; i < rows; ++i) {
        float confidence = data[4]; // Check if an object is actually there
        
        // Quick check against base objectness threshold
        if (confidence >= conf_threshold) {
            float* classes_scores = data + 5;
            cv::Mat scores(1, coco_labels.size(), CV_32FC1, classes_scores);
            cv::Point class_id_point;
            double max_class_score;
            
            // Find which COCO class scored the highest probability
            cv::minMaxLoc(scores, 0, &max_class_score, 0, &class_id_point);

            // Filter out low-confidence objects
            if (max_class_score * confidence >= conf_threshold) {
                float cx = data[0];
                float cy = data[1];
                float w = data[2];
                float h = data[3];

                // Convert center coordinates and dimensions into bounding box top-left corners
                int left = int((cx - 0.5 * w) * x_factor);
                int top = int((cy - 0.5 * h) * y_factor);
                int width = int(w * x_factor);
                int height = int(h * y_factor);

                class_ids.push_back(class_id_point.x);
                confidences.push_back((float)(max_class_score * confidence));
                boxes.push_back(cv::Rect(left, top, width, height));
            }
        }
        data += dimensions; //skips to next detection row
    }

    // 3. Non-Maximum Suppression: weeds out messy overlapping boxes for the same object
    std::vector<int> nms_results;
    cv::dnn::NMSBoxes(boxes, confidences, conf_threshold, nms_threshold, nms_results);

    // Packages the final clean detections
    std::vector<Detection> final_detections;
    for (int idx : nms_results) {
        final_detections.push_back({class_ids[idx], confidences[idx], boxes[idx]});
    }

    return final_detections;
}