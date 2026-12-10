/* Demo application for Computer Vision Library.
 * @file
 * @date 2018-09-05
 * @author Anonymous
 */

#include <algorithm>
#include <array>
#include <cvlib.hpp>
#include <iostream>
#include <opencv2/opencv.hpp>

#include "utils.hpp"

namespace
{
const int bins = 50;

std::array<double, bins> make_histogram(const cv::Mat& descriptors)
{
    std::array<double, bins> counts{};
    double pairs = 0;
    for (int i = 0; i < descriptors.rows; ++i)
        for (int j = i + 1; j < descriptors.rows; ++j)
        {
            const double distance = cv::norm(descriptors.row(i), descriptors.row(j), cv::NORM_HAMMING) / (8.0 * descriptors.cols);
            ++counts[std::min(bins - 1, static_cast<int>(distance * bins))];
            ++pairs;
        }
    if (pairs > 0)
        for (double& count : counts)
            count /= pairs;
    return counts;
}

void draw_histogram(const std::array<double, bins>& fractions, const cv::String& name, double y_max)
{
    cv::Mat plot(340, 560, CV_8UC3, cv::Scalar(255, 255, 255));
    for (int bin = 0; bin < bins; ++bin)
    {
        const int height = cvRound(250 * fractions[bin] / y_max);
        if (height == 0)
            continue;
        cv::rectangle(plot, cv::Point(30 + 10 * bin, 300 - height), cv::Point(39 + 10 * bin, 300), cv::Scalar(200, 100, 0), cv::FILLED);
    }
    cv::line(plot, cv::Point(30, 50), cv::Point(30, 300), cv::Scalar(0, 0, 0));
    cv::line(plot, cv::Point(30, 300), cv::Point(530, 300), cv::Scalar(0, 0, 0));
    cv::putText(plot, name + cv::format(": fraction of pairs (Y: 0..%.4f)", y_max), cv::Point(30, 25), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0));
    cv::putText(plot, "0        normalized Hamming distance        1", cv::Point(30, 325), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0));
    cv::imshow(name + " histogram", plot);
}
} // namespace

int demo_feature_descriptor(int argc, char* argv[])
{
    cv::VideoCapture cap(0);
    if (!cap.isOpened())
        return -1;

    const auto main_wnd = "orig";
    const auto demo_wnd = "demo";

    cv::namedWindow(main_wnd);
    cv::namedWindow(demo_wnd);

    cv::Mat frame;
    auto detector_a = cvlib::corner_detector_fast::create();
    auto detector_b = cv::ORB::create();
    std::vector<cv::KeyPoint> corners;

    utils::fps_counter fps;
    int pressed_key = 0;
    while (pressed_key != 27) // ESC
    {
        cap >> frame;
        if (frame.empty())
            break;
        cv::imshow(main_wnd, frame);

        detector_a->detect(frame, corners);
        cv::Mat display;
        cv::drawKeypoints(frame, corners, display, cv::Scalar(0, 0, 255));

        utils::put_fps_text(display, fps);
        cv::putText(display, "Corners: " + std::to_string(corners.size()), cv::Point(10, 50), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 2);
        cv::imshow(demo_wnd, display);

        pressed_key = cv::waitKey(30);
        if (pressed_key == ' ') 
        {
            auto sample = corners;
            cv::KeyPointsFilter::runByImageBorder(sample, frame.size(), detector_b->getEdgeThreshold());

            const size_t max_points = 500;
            if (sample.size() > max_points)
            {
                std::vector<cv::KeyPoint> reduced;
                for (size_t i = 0; i < max_points; ++i)
                    reduced.push_back(sample[i * sample.size() / max_points]);
                sample.swap(reduced);
            }

            for (auto& point : sample)
            {
                point.octave = 0;
                point.size = 31.f;
                point.angle = 0.f;
            }
            cv::Mat own_descriptors, orb_descriptors;
            detector_b->compute(frame, sample, orb_descriptors);
            auto own_points = sample;
            detector_a->compute(frame, own_points, own_descriptors);
            CV_Assert(own_points.size() == sample.size());
            if (sample.size() < 2)
            {
                std::cout << "Need at least two interior corners.\n";
                continue;
            }
            cv::FileStorage file("descriptor.json", cv::FileStorage::WRITE | cv::FileStorage::FORMAT_JSON);
            if (!file.isOpened())
            {
                std::cerr << "Cannot write descriptor.json\n";
                continue;
            }
            file << detector_a->getDefaultName() << own_descriptors;
            file << "ORB" << orb_descriptors;
            file.release();
            const auto own_histogram = make_histogram(own_descriptors);
            const auto orb_histogram = make_histogram(orb_descriptors);
            const double peak = std::max(*std::max_element(own_histogram.begin(), own_histogram.end()), *std::max_element(orb_histogram.begin(), orb_histogram.end()));
            const double y_max = peak > 0 ? peak / 0.9 : 1.0;
            draw_histogram(own_histogram, detector_a->getDefaultName(), y_max);
            draw_histogram(orb_histogram, "ORB", y_max);
            std::cout << "Dump descriptors complete! Points: " << sample.size() << '\n';
        }

        std::cout << "Feature points: " << corners.size() << "\r";
    }

    cv::destroyAllWindows();
    return 0;
}
