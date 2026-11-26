/* Demo application for Computer Vision Library.
 * @file
 * @date 2018-09-05
 * @author Anonymous
 */

#include <cvlib.hpp>
#include <opencv2/opencv.hpp>

namespace
{
void on_threshold(int value, void* userdata)
{
    auto* mseg = static_cast<cvlib::motion_segmentation*>(userdata);
    mseg->setThreshold(value);
}

void on_learning_rate(int value, void* userdata)
{
    auto* learningRate = static_cast<double*>(userdata);
    *learningRate = value / 100.0;
}
} // namespace

int demo_motion_segmentation(int argc, char* argv[])
{
    cv::VideoCapture cap(0);
    if (!cap.isOpened())
        return -1;

    auto mseg = cv::makePtr<cvlib::motion_segmentation>();
    const auto main_wnd = "orig";
    const auto demo_wnd = "demo";

    int threshold = 50;
    double learningRate = 0.05;
    cv::namedWindow(main_wnd);
    cv::namedWindow(demo_wnd);
    cv::createTrackbar("th", demo_wnd, nullptr, 255, on_threshold, mseg.get());
    cv::setTrackbarPos("th", demo_wnd, threshold);
    on_threshold(threshold, mseg.get());
    cv::createTrackbar("learningRate (%)", demo_wnd, nullptr, 50, on_learning_rate, &learningRate);
    cv::setTrackbarPos("learningRate (%)", demo_wnd, 1);
    on_learning_rate(1, &learningRate);

    cv::Mat frame;
    cv::Mat frame_mseg;
    while (cv::waitKey(30) != 27) // ESC
    {
        cap >> frame;
        cv::imshow(main_wnd, frame);

        mseg->apply(frame, frame_mseg, learningRate);
        if (!frame_mseg.empty())
            cv::imshow(demo_wnd, frame_mseg);
    }

    cv::destroyWindow(main_wnd);
    cv::destroyWindow(demo_wnd);

    return 0;
}
