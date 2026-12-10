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
    cv::Mat gray = image.getMat();
    cv::cvtColor(gray, gray, cv::COLOR_BGR2GRAY);

    const int radius = 15, desc_length = 32;
    cv::KeyPointsFilter::runByImageBorder(keypoints, gray.size(), radius);
    cv::Mat smoothed;
    cv::GaussianBlur(gray, smoothed, cv::Size(5, 5), 1.0);
    gray = smoothed;

    std::array<cv::Point, 512> pattern;
    cv::RNG rng(1);

    for (int bit = 0; bit < 256; ++bit)
    {
        cv::Point& a = pattern[2 * bit];
        cv::Point& b = pattern[2 * bit + 1];

        a.x = rng.uniform(-radius, radius+1);
        a.y = rng.uniform(-radius, radius+1);

        do
        {
            b.x = rng.uniform(-radius, radius+1);
            b.y = rng.uniform(-radius, radius+1);
        } while (a == b);
    }

    descriptors.create(static_cast<int>(keypoints.size()), desc_length, CV_8U);
    auto desc_mat = descriptors.getMat();
    desc_mat.setTo(0);

    for (size_t i = 0; i < keypoints.size(); ++i)
    {
        const int x = cvRound(keypoints[i].pt.x), y = cvRound(keypoints[i].pt.y);
        uchar* ptr = desc_mat.ptr<uchar>(static_cast<int>(i));
        for (int bit = 0; bit < 256; ++bit)
        {
            const cv::Point& a = pattern[2 * bit];
            const cv::Point& b = pattern[2 * bit + 1];
            if (gray.ptr<uchar>(y + a.y)[x + a.x] < gray.ptr<uchar>(y + b.y)[x + b.x])
                ptr[bit / 8] |= static_cast<uchar>(1u << (bit % 8));
        }
    }
}

void corner_detector_fast::detectAndCompute(cv::InputArray image, cv::InputArray mask, std::vector<cv::KeyPoint>& keypoints,
                                            cv::OutputArray descriptors, bool useProvidedKeypoints)
{
    detect(image, keypoints, mask);
    compute(image, keypoints, descriptors);
}
} // namespace cvlib
