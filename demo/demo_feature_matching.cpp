/* Demo application for Computer Vision Library.
 * @file
 * @date 2018-11-25
 * @author Anonymous
 */

#include <cvlib.hpp>
#include <opencv2/opencv.hpp>

#include "utils.hpp"

int demo_feature_matching(int argc, char* argv[])
{
    cv::VideoCapture cap(0);
    if (!cap.isOpened())
        return -1;

    const auto main_wnd = "orig";
    const auto demo_wnd = "demo";

    cv::namedWindow(main_wnd);
    cv::namedWindow(demo_wnd);

    auto detector = cvlib::corner_detector_fast::create();
    cvlib::descriptor_matcher matcher;

    cv::createTrackbar("RSSD 1 + %", demo_wnd, nullptr, 200);
    cv::setTrackbarPos("RSSD 1 + %", demo_wnd, 20);
    cv::createTrackbar("SSD", demo_wnd, nullptr, 256);
    cv::setTrackbarPos("SSD", demo_wnd, 100);

    /// \brief helper struct for tidy code
    struct img_features
    {
        cv::Mat img;
        std::vector<cv::KeyPoint> corners;
        cv::Mat descriptors;
    };

    img_features ref;
    img_features test;
    std::vector<std::vector<cv::DMatch>> pairs;

    cv::Mat main_frame;
    cv::Mat demo_frame;
    utils::fps_counter fps;
    int pressed_key = 0;
    while (pressed_key != 27) // ESC
    {
        if (!cap.read(test.img))
            break;

        detector->detect(test.img, test.corners);
        cv::drawKeypoints(test.img, test.corners, main_frame);
        cv::imshow(main_wnd, main_frame);

        pressed_key = cv::waitKey(30);
        if (pressed_key == ' ') // space
        {
            ref.img = test.img.clone();
            detector->detectAndCompute(ref.img, cv::Mat(), ref.corners, ref.descriptors);
        }

        if (ref.img.empty())
            continue;

        detector->compute(test.img, test.corners, test.descriptors);
        const float ratio = 1.f + cv::getTrackbarPos("RSSD 1 + %", demo_wnd) / 100.f;
        const int threshold = cv::getTrackbarPos("SSD", demo_wnd);
        matcher.set_ratio(ratio);

        pairs.clear();
        if (!test.descriptors.empty() && !ref.descriptors.empty())
        {
            // OpenCV requires a positive radius. Distances are integers here.
            const float radius = threshold == 0 ? 0.5f : static_cast<float>(threshold);
            matcher.radiusMatch(test.descriptors, ref.descriptors, pairs, radius);
        }
        cv::drawMatches(test.img, test.corners, ref.img, ref.corners, pairs, demo_frame,
                        cv::Scalar::all(-1), cv::Scalar::all(-1), std::vector<std::vector<char>>(),
                        cv::DrawMatchesFlags::NOT_DRAW_SINGLE_POINTS);

        utils::put_fps_text(demo_frame, fps);
        cv::imshow(demo_wnd, demo_frame);
    }

    cv::destroyWindow(main_wnd);
    cv::destroyWindow(demo_wnd);

    return 0;
}
