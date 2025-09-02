#include <vector>
// #include <queue>
#include <deque>
#include "opencv2/video/tracking.hpp"
// #include "mobile360/HailoLaneDetector/AdasPINet.hpp"

// namespace mobile360 {
// namespace sensing {

// #ifndef TRACKER_H
// #define TRACKER_H

#define DET_DIM 2

class Detection
{
private:
public:
    double points[DET_DIM];
    // float scores[4];
    double absolute_points[DET_DIM];
    int label;
    int age;
    Detection(double points[DET_DIM], int label);
    // Detection(double points[DET_DIM], int data[2]);
};

class _TrackedObjectFactory;
class TrackedObject
{
private:
    _TrackedObjectFactory *_obj_factory;
    uint8_t dim_points;
    int num_points;
    // const int hit_counter_max;
    uint8_t hit_counter_max;
    // int pointwise_hit_counter_max;
    int initialization_delay;
    float detection_threshold;
    uint initial_period;
    int reid_hit_counter_max;
    int reid_hit_counter;
    Detection last_detection;
    int initializing_id;
    uint8_t past_detections_length;
    cv::KalmanFilter filter;

    void _acquire_ids();

public:
    int id;
    int global_id;
    uint age;
    int hit_counter;
    float current_min_distance;
    float last_distance;
    bool is_initializing;
    int label;
    // std::queue<Detection> past_detections;
    std::deque<Detection> past_detections;

    cv::Vec<double, DET_DIM * 2> predict_points;
    cv::Vec<double, DET_DIM * 2> estimate_points;


    TrackedObject(_TrackedObjectFactory *obj_factory,
                Detection initial_detection,
                uint8_t hit_counter_max,
                uint8_t initialization_delay,
                // int pointwise_hit_counter_max,
                // float detection_threshold,
                uint period,
                uint8_t past_detections_length
                // int reid_hit_counter_max
                );
    bool hit_counter_is_positive();
    void tracker_step();

    // Update tracked object with a new detection
    void hit(Detection detection, const uint &period = 1);

    // Adds detections into (and pops detections away) from `past_detections`
    void _conditionally_add_to_past_detections(Detection detection);

    void merge(TrackedObject tracked_object);
};

class _TrackedObjectFactory
{
private:
    int count;
    int initializing_count;
public:
    static int global_count;
    _TrackedObjectFactory();
    int get_initializing_id();
    void get_ids(int &id, int &global_id);
    TrackedObject create(Detection initial_detection,
                        int hit_counter_max,
                        int initialization_delay,
                        // float detection_threshold,
                        uint period,
                        int past_detections_length);
};

class Tracker
{
private:
    using DistanceFunctionPointer = float(*)(Detection, TrackedObject);
    DistanceFunctionPointer distance_function;
    float distance_threshold;
    int hit_counter_max;
    int initialization_delay;
    // int pointwise_hit_counter_max;
    int past_detections_length;
    // float reid_distance_threshold;
    // int reid_hit_counter_max;
    _TrackedObjectFactory _obj_factory;

    std::vector<TrackedObject> tracked_objects;

    //TODO: implement distance function
    // float distance_func(DetectionLanes_2 l1, DetectionLanes_2 l2);
public:
    Tracker(DistanceFunctionPointer distance_function,
            float distance_threshold,
            int hit_counter_max = 15,
            int initialization_delay = -1,
            // float detection_threshold = 0,
            int past_detections_length = 1
            // float reid_distance_threshold = 0,
            // int reid_hit_counter_max = -1
            );
    std::vector<TrackedObject> update(std::vector<Detection> detections, uint period = 1);

    // TODO: currently, only use Detection as Tcandidate.
    // might use TrackedObject as Tcandidate to match unmatched initialized tracked objects with not yet initialized tracked objects
    template<typename Tcandidate, typename Tmatched_objects, typename Tunmatched_objects>
    void _update_objects_in_place(DistanceFunctionPointer distance_function,
                                    const float &distance_threshold,
                                    std::vector<TrackedObject*> &objects,
                                    std::vector<Tcandidate> candidates,
                                    const uint &period,
                                    std::vector<Tcandidate> &unmatched_candidates,
                                    Tmatched_objects &&unmatched_objects,
                                    Tunmatched_objects &&matched_objects);

    void match_dets_and_objs(std::vector<std::vector<float>> distance_matrix, float distance_threshold,
                            std::vector<uint8_t> &det_idxs, std::vector<uint8_t> &obj_idxs);

    std::vector<TrackedObject> get_active_objects();

};


// #endif //TRACKER_H

// }   // namespace sensing
// }   // namespace mobile360