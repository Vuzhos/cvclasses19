/* FAST corner detector algorithm implementation.
 * @file
 * @date 2018-10-16
 * @author Anonymous
 */

#include "cvlib.hpp"

#include <ctime>

namespace cvlib
{

const cv::Point circle[] = {{0, -3}, {1, -3}, {2, -2}, {3, -1}, {3, 0},  {3, 1},   {2, 2},   {1, 3},
                            {0, 3},  {-1, 3}, {-2, 2}, {-3, 1}, {-3, 0}, {-3, -1}, {-2, -2}, {-1, -3}};

// static
cv::Ptr<corner_detector_fast> corner_detector_fast::create()
{
    return cv::makePtr<corner_detector_fast>();
}

void corner_detector_fast::detect(cv::InputArray image, CV_OUT std::vector<cv::KeyPoint>& keypoints, cv::InputArray mask)
{
    keypoints.clear();
    cv::Mat gray = image.getMat();
    cv::cvtColor(gray, gray, cv::COLOR_BGR2GRAY);

    const int threshold = 20, arc_length = 9;
    for (int y = 3; y < gray.rows - 3; ++y)
    {
        const uchar* row = gray.ptr<uchar>(y);
        for (int x = 3; x < gray.cols - 3; ++x)
        {
            const int low = row[x] - threshold, high = row[x] + threshold;
            int bright = 0, dark = 0;
            for (int i = 0; i < 16; i += 4)
            {
                const int value = gray.ptr<uchar>(y + circle[i].y)[x + circle[i].x];
                bright += value > high;
                dark += value < low;
            }
            if (bright < 2 && dark < 2)
                continue;
            bright = dark = 0;
            for (int i = 0; i < 16 + arc_length - 1; ++i)
            {
                const cv::Point& offset = circle[i % 16];
                const int value = gray.ptr<uchar>(y + offset.y)[x + offset.x];
                bright = value > high ? bright + 1 : 0;
                dark = value < low ? dark + 1 : 0;
                if (bright >= arc_length || dark >= arc_length)
                {
                    keypoints.emplace_back(cv::Point2f(static_cast<float>(x), static_cast<float>(y)), 7.f);
                    break;
                }
            }
        }
    }
}

void corner_detector_fast::compute(cv::InputArray image, std::vector<cv::KeyPoint>& keypoints, cv::OutputArray descriptors)
{
    std::srand(unsigned(std::time(0))); // \todo remove me
    // \todo implement any binary descriptor
    const int desc_length = 2;
    descriptors.create(static_cast<int>(keypoints.size()), desc_length, CV_32S);
    auto desc_mat = descriptors.getMat();
    desc_mat.setTo(0);

    int* ptr = reinterpret_cast<int*>(desc_mat.ptr());
    for (const auto& pt : keypoints)
    {
        for (int i = 0; i < desc_length; ++i)
        {
            *ptr = std::rand();
            ++ptr;
        }
    }
}

void corner_detector_fast::detectAndCompute(cv::InputArray image, cv::InputArray mask, std::vector<cv::KeyPoint>& keypoints,
                                            cv::OutputArray descriptors, bool useProvidedKeypoints)
{
    // \todo implement me
}
} // namespace cvlib
