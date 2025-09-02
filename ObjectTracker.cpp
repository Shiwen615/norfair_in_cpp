#include "ObjectTracker.hpp"

#include <algorithm>
#include <iostream>
#include <stdexcept>
// #include <cmath>
#define THROW(msg) throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) + ": " + msg)
using std::cout;
using std::endl;


Detection::Detection(double points[DET_DIM], int label)
: label(label)
{
    std::copy(points, points+DET_DIM, this->points);
    std::copy(points, points+DET_DIM, this->absolute_points);
}

// Detection::Detection(double points[DET_DIM], int data[2])
// {
//     std::copy(points, points+DET_DIM, this->points);
//     std::copy(points, points+DET_DIM, this->absolute_points);
//     std::copy(data, data+2, this->data);
// }
////////////////////

void TrackedObject::_acquire_ids()
{
    this->_obj_factory->get_ids(this->id, this->global_id);
}

bool TrackedObject::hit_counter_is_positive(){
    return hit_counter >= 0;
}

void TrackedObject::tracker_step()
{
    // if (this->reid_hit_counter == -1)
    // {
    //     if (this->hit_counter <= 0)
    //     {
    //         this->reid_hit_counter = this->reid_hit_counter_max;
    //     }
    // }
    // else
    // {
    //     this->reid_hit_counter -= 1;
    // }
    this->hit_counter -= 1;
    this->age += 1;

    this->predict_points = this->filter.predict();
    // if (this->predict_points != this->predict_points)
    // {
    //     cout << this->predict_points << endl;
    //     cout << this->estimate_points << endl;
    // }
    this->estimate_points = this->predict_points;


}

TrackedObject::TrackedObject(_TrackedObjectFactory *obj_factory,
                                                Detection initial_detection,
                                                uint8_t hit_counter_max,
                                                uint8_t initialization_delay,
                                                // int pointwise_hit_counter_max,
                                                // float detection_threshold,
                                                uint period,
                                                uint8_t past_detections_length
                                                // int reid_hit_counter_max
                                                )
:_obj_factory(obj_factory),
dim_points(DET_DIM),
num_points(1),
hit_counter_max(hit_counter_max),
initialization_delay(initialization_delay),
// detection_threshold(detection_threshold),
initial_period(period),
hit_counter(period),
// reid_hit_counter_max(reid_hit_counter_max),
// reid_hit_counter(-1),
last_distance(-1),
current_min_distance(-1),
last_detection(initial_detection),
age(0),
id(-1),
global_id(-1),
past_detections_length(past_detections_length),
label(initial_detection.label)
{
    // this->pointwise_hit_counter_max = pointwise_hit_counter_max > period ? pointwise_hit_counter_max : period;
    this->is_initializing = this->hit_counter <= this->initialization_delay;
    this->initializing_id = this->_obj_factory->get_initializing_id();

    if (!this->is_initializing){
        this->_acquire_ids();
    }

    // TODO: if initial_detection.scores is None?

    initial_detection.age = this->age;

    if (past_detections_length > 0)
    {
        this->past_detections.push_back(initial_detection);
    }

    // Create Kalman Filter
    uint8_t dim_points_2 = dim_points * 2;

    this->filter = cv::KalmanFilter(dim_points_2, dim_points, 0, CV_32F);

    this->filter.transitionMatrix = cv::Mat::eye(dim_points_2, dim_points_2, CV_32FC1);
    for (uint8_t i = 0; i < dim_points; i++)
    {
        this->filter.transitionMatrix.at<float>(i, i+dim_points) = 1;
    }

    this->filter.measurementMatrix = cv::Mat::eye(dim_points, dim_points_2, CV_32FC1);

    // Q
    this->filter.processNoiseCov = cv::Mat::eye(dim_points_2, dim_points_2, CV_32FC1) * 100;
    // this->filter.processNoiseCov = (cv::Mat_<float>(dim_points_2, dim_points_2) << 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    //                                                                                 0, 1, 0, 0, 0, 0, 0, 0, 0, 0,
    //                                                                                 0, 0, 1, 0, 0, 0, 0, 0, 0, 0,
    //                                                                                 0, 0, 0, 1, 0, 0, 0, 0, 0, 0,
    //                                                                                 0, 0, 0, 0, 1, 0, 0, 0, 0, 0,
    //                                                                                 0, 0, 0, 0, 0, 1, 0, 0, 0, 0,
    //                                                                                 0, 0, 0, 0, 0, 0, 1, 0, 0, 0,
    //                                                                                 0, 0, 0, 0, 0, 0, 0, 1, 0, 0,
    //                                                                                 0, 0, 0, 0, 0, 0, 0, 0, 1, 0,
    //                                                                                 0, 0, 0, 0, 0, 0, 0, 0, 0, 1) * 1;

    // R
    this->filter.measurementNoiseCov = cv::Mat::eye(dim_points, dim_points, CV_32FC1) * 10000;
    // this->filter.measurementNoiseCov = (cv::Mat_<float>(dim_points, dim_points) << 1, 0, 0, 0, 0, 0, 0,
    //                                                                                 0, 1, 0, 0, 0, 0, 0,
    //                                                                                 0, 0, 1, 0, 0, 0, 0,
    //                                                                                 0, 0, 0, 1, 0, 0, 0,
    //                                                                                 0, 0, 0, 0, 1, 0, 0,
    //                                                                                 0, 0, 0, 0, 0, 1, 0,
    //                                                                                 0, 0, 0, 0, 0, 0, 1) * 10000;




    // this->filter.statePost = (cv::Mat_<float>(dim_points_2, 1) << initial_detection.points[0],
    //                                                             initial_detection.points[1],
    //                                                             initial_detection.points[2],
    //                                                             initial_detection.points[3],
    //                                                             initial_detection.points[4],
    //                                                             0,
    //                                                             0,
    //                                                             0,
    //                                                             0,
    //                                                             0);
    std::copy(initial_detection.points, initial_detection.points+dim_points, this->filter.statePost.ptr<float>());

    //TODO: need to init estimate_points ?
    this->estimate_points = this->filter.statePost;



}

void TrackedObject::hit(Detection detection, const uint &period)
{
    // cout << endl;
    // cout << "hit:" << endl;
    this->_conditionally_add_to_past_detections(detection);

    this->last_detection = detection;
    this->hit_counter += (2 * period);
    this->hit_counter = this->hit_counter > this->hit_counter_max ?
                        this->hit_counter_max : this->hit_counter;

    // cout << " this->is_initializing: " << this->is_initializing << endl;
    // cout << " this->hit_counter: " << this->hit_counter << endl;
    if (this->is_initializing && (this->hit_counter > this->initialization_delay))
    {
        this->is_initializing = false;
        this->_acquire_ids();
    }

    // if we could measure velocity, use cv::Mat_<float>(this->dim_points * 2, 1)
    // cv::Mat measurement = (cv::Mat_<float>(this->dim_points, 1) << detection.absolute_points[0],
    //                                                                 detection.absolute_points[1],
    //                                                                 detection.absolute_points[2],
    //                                                                 detection.absolute_points[3],
    //                                                                 detection.absolute_points[4]);
    cv::Mat measurement = cv::Mat::zeros(this->dim_points, 1, CV_32F);
    // float *measurement_ptr = measurement.ptr<float>();
    std::copy(detection.absolute_points, detection.absolute_points+this->dim_points, measurement.ptr<float>());
    this->estimate_points = this->filter.correct(measurement);
}

void TrackedObject::_conditionally_add_to_past_detections(Detection detection)
{
    // if(0.7 * std::abs(this->past_detections.front().points[0] - detection.points[0]) + 0.3 * std::abs(this->past_detections.front().points[1] - detection.points[1]) > 150){
    //     cout << this->past_detections.front().points[0] << ", " << this->past_detections.front().points[1]
    //          << "---" << detection.points[0] << ", " << detection.points[1] << endl;
    //     // THROW("mismatch");
    // }
    if (this->past_detections_length == 0)
    {
        return;
    }
    if (this->past_detections.size() < this->past_detections_length)
    {
        detection.age = this->age;
        this->past_detections.push_back(detection);
    }
    //TODO: check the logic of this condition
    else if (this->age >= this->past_detections.front().age * this->past_detections_length)
    {
        this->past_detections.pop_front();
        detection.age = this->age;
        this->past_detections.push_back(detection);
    }
}

void TrackedObject::merge(TrackedObject tracked_object)
{
    this->reid_hit_counter = -1;
    this->hit_counter = this->initial_period * 2;
    this->last_distance = tracked_object.last_distance;
    this->current_min_distance = tracked_object.current_min_distance;
    this->last_detection = tracked_object.last_detection;

    this->filter = tracked_object.filter;

    while (!tracked_object.past_detections.empty())
    {
        this->_conditionally_add_to_past_detections(tracked_object.past_detections.front());
        tracked_object.past_detections.pop_front();
    }
}

////////////////////

int _TrackedObjectFactory::global_count = 0;

_TrackedObjectFactory::_TrackedObjectFactory(){
    this->count = 0;
    this->initializing_count = 0;
}

int _TrackedObjectFactory::get_initializing_id()
{
    this->initializing_count += 1;
    return this->initializing_count;
}

void _TrackedObjectFactory::get_ids(int & id, int & global_id)
{
    this->count += 1;
    _TrackedObjectFactory::global_count += 1;

    id = this->count;
    global_id = _TrackedObjectFactory::global_count;
}

TrackedObject _TrackedObjectFactory::create(Detection initial_detection,
                                                                int hit_counter_max,
                                                                int initialization_delay,
                                                                // float detection_threshold,
                                                                uint period,
                                                                int past_detections_length)
{
    TrackedObject obj(this,
                    initial_detection,
                    hit_counter_max,
                    initialization_delay,
                    // detection_threshold,
                    period,
                    past_detections_length);

    return std::move(obj);
}

////////////////////

Tracker::Tracker(DistanceFunctionPointer distance_function,
                                    float distance_threshold,
                                    int hit_counter_max,
                                    int initialization_delay,
                                    // float detection_threshold,
                                    int past_detections_length
                                    // float reid_distance_threshold,
                                    // int reid_hit_counter_max
                                    ):distance_function(distance_function),
                                    hit_counter_max(hit_counter_max),
                                    distance_threshold(distance_threshold)
                                    // reid_hit_counter_max(reid_hit_counter_max),
                                    // reid_distance_threshold(reid_distance_threshold)
{

    // tracked_objects.clear();

    if (past_detections_length >= 0)
    {
        this->past_detections_length = past_detections_length;
    }
    else
    {
        THROW("Argument `past_detections_length` is" + std::to_string(past_detections_length) + "and should be larger than 0.");
    }

    if (initialization_delay == -1)
    {
        this->initialization_delay = this->hit_counter_max / 2;
    }
    else if (initialization_delay < 0 || initialization_delay >= this->hit_counter_max)
    {
        THROW("Argument 'initialization_delay' for 'Tracker' class should be an int between 0 and (hit_counter_max = " + std::to_string(hit_counter_max) + " ). The selected value is " + std::to_string(initialization_delay) + ".\n");
    }
    else
    {
        this->initialization_delay = initialization_delay;
    }


    this->_obj_factory = _TrackedObjectFactory();
}

std::vector<TrackedObject> Tracker::update(std::vector<Detection> detections, uint period){
        // for (auto &&i : this->tracked_objects)
        // {
        //     if ((i.estimate_points[0] != i.estimate_points[0]) || i.predict_points[0] != i.predict_points[0])
        //     {
        //         cout << i.estimate_points << endl;
        //         cout << i.predict_points << endl;
        //     }

        // }

        // Remove stale trackers and make candidate object real if the hit counter is positive
        std::vector<TrackedObject*> alive_objects = {};
        // std::vector<TrackedObject> dead_objects;

        std::vector<TrackedObject> temp_tracked_objects = {};


        //TODO: if (this->reid_hit_counter_max == -1)
        if (true)
        {
            for (auto &i : this->tracked_objects)
            {
                if (i.hit_counter_is_positive())
                {
                    temp_tracked_objects.push_back(i);
                }
            }
            // this->tracked_objects.clear(); // no need
            this->tracked_objects = temp_tracked_objects;

            // this->tracked_objects = alive_objects;
            for (auto &i : this->tracked_objects)
            {
                alive_objects.push_back(&i);
            }

        }
        // else

        for (auto &obj : this->tracked_objects)
        {
            obj.tracker_step();
        }
        // update initialized tracked objects with detections
        std::vector<Detection> unmatched_detections = {};
        std::vector<TrackedObject*> unmatched_init_trackers = {};
        std::vector<TrackedObject*> is_initializing_alive_objects = {};
        std::vector<TrackedObject*> not_initializing_alive_objects = {};

        //TODO: use std::move to push_back? or vector.emplace_back for less construction count
        for (auto &&o : alive_objects)
        {
            if (o->is_initializing)
            {
                is_initializing_alive_objects.push_back(o);
            }
            else
            {
                not_initializing_alive_objects.push_back(o);
            }
        }
        // cout << "is_initializing_alive_objects: " << is_initializing_alive_objects.size() << endl;
        // cout << "not_initializing_alive_objects: " << not_initializing_alive_objects.size() << endl;

        // cout << "update detections: " << endl;
        // for (auto &&i : detections)
        // {
        //     for (size_t j = 0; j < 7; j++)
        //     {
        //         cout << i.points[j] << " ";
        //         // cout << i.absolute_points[j] << " ";
        //     }
        //     cout << endl;
        // }
        this->_update_objects_in_place(this->distance_function,
                                        this->distance_threshold,
                                        not_initializing_alive_objects,
                                        detections,
                                        period,
                                        unmatched_detections,
                                        std::vector<TrackedObject>(),
                                        unmatched_init_trackers);
        // cout << "unmatched_detections: " << endl;
        // for (auto &&i : unmatched_detections)
        // {
        //     for (size_t j = 0; j < 7; j++)
        //     {
        //         cout << i.points[j] << " ";
        //         // cout << i.absolute_points[j] << " ";
        //     }
        //     cout << endl;
        // }
        // Update not yet initialized tracked objects with yet unmatched detections
        std::vector<TrackedObject> matched_not_init_trackers;
        this->_update_objects_in_place(this->distance_function,
                                        this->distance_threshold,
                                        is_initializing_alive_objects,
                                        unmatched_detections,
                                        period,
                                        unmatched_detections,
                                        matched_not_init_trackers,
                                        std::vector<TrackedObject*>());
        // cout << endl;
        // cout << "unmatched_detections: " << unmatched_detections.size() << endl;
        // cout << "matched_not_init_trackers: " << matched_not_init_trackers.size() << endl;
        // cout << "unmatched_init_trackers: " << unmatched_init_trackers.size() << endl;
        // Match unmatched initialized tracked objects with not yet initialized tracked objects
        // if self.reid_distance_function is not None:
        //     _, _, _ = self._update_objects_in_place(
        //         self.reid_distance_function,
        //         self.reid_distance_threshold,
        //         unmatched_init_trackers + dead_objects,
        //         matched_not_init_trackers,
        //         period,
        //     )

        for (auto &&detection : unmatched_detections)
        {
            this->tracked_objects.push_back(
                this->_obj_factory.create(
                    detection,
                    this->hit_counter_max,
                    this->initialization_delay,
                    period,
                    this->past_detections_length
                )
            );
        }

        return this->get_active_objects();
}

template<typename Tcandidate, typename Tmatched_objects, typename Tunmatched_objects>
void Tracker::_update_objects_in_place(DistanceFunctionPointer distance_function,
                                                            const float &distance_threshold,
                                                            std::vector<TrackedObject*> &objects,
                                                            std::vector<Tcandidate> candidates,
                                                            const uint &period,
                                                            std::vector<Tcandidate> &unmatched_candidates,
                                                            Tmatched_objects &&matched_objects,
                                                            Tunmatched_objects &&unmatched_objects)
{
    // cout << endl;
    // cout << "_update_objects_in_place start" << endl;

    unmatched_candidates.clear();
    matched_objects.clear();
    unmatched_objects.clear();

    if (!candidates.empty()) // && candidates.size() > 0
    {
        std::vector<std::vector<float>> distance_matrix(candidates.size(), std::vector<float>(objects.size(), FLT_MAX));
        if (!objects.empty())
        {
            for (uint8_t c = 0; c < candidates.size(); c++)
            {
                for (uint8_t o = 0; o < objects.size(); o++)
                {
                    if (candidates[c].label == objects[o]->label)
                    {
                        float distance = this->distance_function(candidates[c], *objects[o]);
                        if(distance == 0){
                            cout << "distance = 0: " << endl;
                            cout << candidates[c].points[0] << ", " << candidates[c].points[1] << endl;
                            cout << objects[o]->predict_points[0] << ", " << objects[o]->predict_points[1] << endl;
                        }

                        // distance_matrix[c][o] = std::move(distance);
                        distance_matrix[c][o] = distance;

                        if(distance_matrix[c][o] == 0){
                            cout << "distance = 0: " << endl;
                            cout << candidates[c].points[0] << ", " << candidates[c].points[1] << endl;
                            cout << objects[o]->predict_points[0] << ", " << objects[o]->predict_points[1] << endl;
                        }
                    }
                }
            }
            cout << " distance_matrix: " << candidates.size() << ", " << objects.size() << endl;
            for (auto &&r : distance_matrix)
            {
                for (auto &&c : r)
                {
                    cout << " " << c << ", ";
                }
                cout << endl;
            }
        }

        //Used just for debugging distance function
        for (uint8_t o = 0; o < objects.size(); o++)
        {
            objects[o]->current_min_distance = distance_matrix[0][o];
        }
        for (uint8_t c = 1; c < candidates.size(); c++)
        {
            for (uint8_t o = 0; o < objects.size(); o++)
            {
                objects[o]->current_min_distance = distance_matrix[c][o] < objects[o]->current_min_distance ?
                                                    distance_matrix[c][o] : objects[o]->current_min_distance;
            }
        }

        std::vector<uint8_t> matched_cand_indices, matched_obj_indices;
        if (!objects.empty())
        {
            // cout << " objects not empty" << endl;
            this->match_dets_and_objs(distance_matrix, distance_threshold, matched_cand_indices, matched_obj_indices);
        }

        if (!matched_cand_indices.empty())
        {
            auto check_if_match = [](const uint8_t &i, const std::vector<uint8_t> &matched_indices)->bool{
                for (const int &j : matched_indices)
                {
                    if (i == j)
                    {
                        return true;
                    }
                }
                return false;
            };
            for (uint8_t i = 0; i < candidates.size(); i++)
            {
                if (!check_if_match(i, matched_cand_indices))
                {
                    unmatched_candidates.push_back(candidates[i]);
                }
            }
            for (uint8_t i = 0; i < objects.size(); i++)
            {
                if (!check_if_match(i, matched_obj_indices))
                {
                    unmatched_objects.push_back(objects[i]);
                }
            }

            // handle matched detections
            // cout << "matched_cand_indices.size() " << matched_cand_indices.size() << endl;
            for (uint8_t idx = 0; idx < matched_cand_indices.size(); idx++)
            {
                const uint8_t &match_cand_idx = matched_cand_indices[idx];
                const uint8_t &match_obj_idx = matched_obj_indices[idx];

                const float &match_distance = distance_matrix[match_cand_idx][match_obj_idx];
                // cout << "match_distance " << match_distance << endl;
                const Tcandidate &matched_candidate = candidates[match_cand_idx];
                TrackedObject *matched_object = objects[match_obj_idx];
                // cout << "slope: " << std::abs(matched_candidate.points[1] - matched_object->predict_points[1]) * 100 << endl;
                // cout << "position: " << std::abs(matched_candidate.points[3] - matched_object->predict_points[3])
                //                     + std::abs(matched_candidate.points[4] - matched_object->predict_points[4])
                //                     + std::abs(matched_candidate.points[5] - matched_object->predict_points[5])
                //                     + std::abs(matched_candidate.points[6] - matched_object->predict_points[6]) << endl;

                if (match_distance < distance_threshold)
                {
                    // if (true)
                    if (typeid(Tcandidate) == typeid(Detection))
                    {
                        // cout << "hit " << endl;
                        matched_object->hit(matched_candidate, period);
                        float distance = this->distance_function(matched_candidate, *matched_object);

                        if (distance > distance_threshold)
                        {
                            cout << "distance: " << distance << endl;
                            cout << "match distance: " << match_distance << endl;
                            cout << "c: " << static_cast<int>(match_cand_idx) << endl;
                            cout << "o: " << static_cast<int>(match_obj_idx) << endl;
                            // cout << this->past_detections.front().points[0] << ", " << this->past_detections.front().points[1]
                            //      << "---" << detection.points[0] << ", " << detection.points[1] << endl;
                            THROW("distance > distance_threshold");
                        }

                        matched_object->last_distance = match_distance;
                        matched_objects.push_back(*matched_object);
                        // cout << "matched_objects: " << matched_objects.size() << endl;
                    }
                    //TODO: merge new TrackedObject with the old one
                    // else if (typeid(Tcandidate) == typeid(TrackedObject))
                    // {
                    //     matched_object.merge(matched_candidate);
                    //     // If we are matching TrackedObject instances we want to get rid of the
                    //     // already matched candidate to avoid matching it again in future frames
                    //     this->tracked_objects.erase(std::find(this->tracked_objects.begin(), this->tracked_objects.edn(), matched_candidate));
                    // }
                }
                else
                {
                    unmatched_candidates.push_back(matched_candidate);
                    //TODO: change datatype to pointer
                    unmatched_objects.push_back(matched_object);
                }


            }

        }
        else
        {
            // cout << " matched_cand_indices empty" << endl;
            unmatched_candidates = candidates;
            unmatched_objects = objects;
        }
    }
    else
    {
        unmatched_objects = objects;
    }

}


void Tracker::match_dets_and_objs(std::vector<std::vector<float>> distance_matrix, float distance_threshold,
                                                    std::vector<uint8_t> &det_idxs, std::vector<uint8_t> &obj_idxs)
{
    uint8_t det_idx;
    uint8_t obj_idx;

    auto distance_matrix_min = [&distance_matrix, &det_idx, &obj_idx]() -> float*{
        // float min = distance_matrix[0][0];
        float *min = distance_matrix.data()->data();
        det_idx = 0;
        obj_idx = 0;
        for (uint8_t c = 0; c < distance_matrix.size(); c++)
        {
            for (uint8_t o = 0; o < distance_matrix[0].size(); o++)
            {
                if (distance_matrix[c][o] < *min)
                {
                    min = &distance_matrix[c][o];
                    det_idx = c;
                    obj_idx = o;
                }
            }
        }
        return std::move(min);
    };

    float *current_min = distance_matrix_min();
    // cout << "current_min: " << *current_min << endl;
    // cout << "distance_threshold: " << distance_threshold << endl;
    while (*current_min < distance_threshold)
    {
        det_idxs.push_back(det_idx);
        obj_idxs.push_back(obj_idx);

        for (auto &o : distance_matrix[det_idx]){
            o = distance_threshold;
        }
        for (auto &d : distance_matrix){
            d[obj_idx] = distance_threshold;
        }

        current_min = distance_matrix_min();
    }
    // cout << det_idxs.size() << obj_idxs.size() << endl;

}

std::vector<TrackedObject> Tracker::get_active_objects()
{
    // cout << endl;
    // cout << " tracked_objects: " << this->tracked_objects.size() << endl;

    std::vector<TrackedObject> ret;
    // cout << "hit_counter:";
    for (auto &&o : this->tracked_objects)
    {
        // cout << endl << "global id: " << o.global_id << endl;
        // cout << "id: " << o.id << endl;
        // cout << "estimate_points: " << o.estimate_points << endl;
        // cout << "hit_counter: " << o.hit_counter << " " << endl;
        if (!o.is_initializing && o.hit_counter_is_positive())
        {
            ret.push_back(o);
        }
    }
    // cout << endl;

    return std::move(ret);
}

///////////////////////////////////////////////////////////////
#if 0
// for testing
using namespace mobile360::sensing;

float distance_callback(Detection detection, TrackedObject object){
    cout << "detection.points[3] " << detection.points[3] << endl;
    cout << "object.predict_points[3] " << object.predict_points[3] << endl;
    cout << "detection.points[4] " << detection.points[4] << endl;
    cout << "object.predict_points[4] " << object.predict_points[4] << endl;
    // return std::sqrt(std::pow(detection.points[3] - object.estimate_points[3], 2) + std::pow(detection.points[4] - object.estimate_points[4], 2));
    return std::abs(detection.points[3] - object.predict_points[3]) + std::abs(detection.points[4] - object.predict_points[4]);
}

int main(int argc, char const *argv[])
{
    // std::vector<int> v = {1,2,3,4,5};
    // std::vector<int> v2 = {2,4,6};
    // std::remove(v.begin(), v.end(), 2);
    // auto it = std::find(v.begin(), v.end(), 2);
    // v.erase(it);


    // cv::Mat mat = (cv::Mat_<float>(5, 1) << 1,2,3,4,5);
    // cv::Vec<float, 5> v;
    // v = mat;
    // cout << v[3] << endl;
    // cout << mat << endl;

    Tracker tracker(distance_callback, 10, 5, 1);

    std::vector<Detection> detections = {Detection(new double[5]{1,1,1,1,1}),
                                        Detection(new double[5]{10,10,10,10,10})};
    std::vector<TrackedObject> objs = tracker.update(detections);

    detections = {Detection(new double[5]{2,2,2,2,2}),
                    Detection(new double[5]{12,12,12,12,12})};
    objs = tracker.update(detections);
    // objs = tracker.update(detections);
    // objs = tracker.update(detections);
    // objs = tracker.update(detections);
    // objs = tracker.update(std::vector<Detection>());
    // objs = tracker.update(std::vector<Detection>());
    cout << "output size: " << objs.size() << endl;


    for (auto &&o : objs)
    {
        cout << o.predict_points << endl;
    }
    // for (auto &&o : objs)
    // {
    //     cout << o.estimate_points << endl;
    // }


    return 0;
}
#endif